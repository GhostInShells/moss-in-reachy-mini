import asyncio
import io
import os
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

from reachy_node.audio.body_mic_capture import BodyMicCapture
from reachy_node.audio.file_player import ReachyMiniAudioFilePlayer
from reachy_node.audio.mixer import AudioMixer
from reachy_node.audio.player import ReachyMiniStreamPlayer
from reachy_node.camera.frame_source import ReachyFrameSource
from reachy_node.components.antennas import Antennas
from reachy_node.components.body import Body
from reachy_node.components.head import Head, IdleMode
from reachy_node.components.head_tracker import HeadTracker, NullHeadTracker
from reachy_node.components.music import Music
from reachy_node.components.sound import Sound
from reachy_node.components.vision import Vision
from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.contracts.audio import AudioChunk
from ghoshell_moss.contracts.configs import YamlConfigStore
from ghoshell_moss.contracts.speech import TTS, Speech, StreamAudioPlayer
from ghoshell_moss.core.blueprint.channel_builder import new_channel
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.speech import BaseTTSSpeech, SpeechChannelModule
from ghoshell_moss.types.topics import ClauseTopic
from reachy_node.moss import MossInReachyMini
from PIL import Image
from reachy_node.sound_onset import SoundOnset
from reachy_node.state.asleep import AsleepState
from reachy_node.state.waken import WakenState
from reachy_node.video.recorder_channel import VideoRecorder
from reachy_node.video.recorder_worker import VideoRecorderWorker
from reachy_node.video.settings import VideoRecordSettings
from reachy_node.components.camera_mode import align_client_camera, dark_mode_warning
from reachy_node.components.daemon_api import DaemonApi
from reachy_node.vision.health import vision_infer_reachable
from reachy_node.vision.null import NullPerceiver
from reachy_node.vision.perceiver import Perceiver
from reachy_node.vision.settings import VisionSettings
from reachy_node.voice_pose import IDLE, LISTENING, SPEAKING, THINKING, VoicePoseEvaluator

from reachy_node.music_visual.server import start_groove_server
from reachy_node.music_visual.settings import MusicVisualSettings
from reachy_node.music_visual.spectrum import SpectrumTap
from reachy_node.integration.audio_wire import PcmFormat, pack_chunk_v2
from reachy_node.integration.node_presence import NodePresence
from reachy_node.integration.video_stream import VideoStreamInfo, VideoStreamStorage, streams_root
from reachy_node.integration.thinking import ThinkingTopic
from reachy_node.entrypoint import make_root
from reachy_node.emotions import fetch_emotions, load_emotions
from reachy_mini import ReachyMini


def _load_emotions(configs_storage) -> dict:
    """Keep third-party motions outside the source repository."""
    custom = os.getenv("REACHY_NODE_EMOTIONS_DIR")
    if custom:
        directory = Path(custom).expanduser()
        if not directory.is_dir():
            raise ValueError("REACHY_NODE_EMOTIONS_DIR is not an existing directory")
    else:
        directory = fetch_emotions(Path(configs_storage.abspath()) / 'emotions.lock.json')
    return load_emotions(directory)


_VISION_THRESHOLDS_BY_MODE: dict[str, float] = {
    "home": 2.0,
    "show": 0.8,
    "live_stream": 1.5,
    "default": 1.5,
}


def _vision_thresholds(mode_name: str) -> float:
    return _VISION_THRESHOLDS_BY_MODE.get(
        mode_name, _VISION_THRESHOLDS_BY_MODE["default"]
    )


def _resolve_head_tracking(vision_settings: VisionSettings, log: LoggerItf) -> str:
    """Choose a node-owned tracker by default, without a second motor writer.

    auto prefers the configured external detector when reachable, otherwise uses
    the SDK YuNet detector locally. Explicit external never silently changes
    detection backends. The daemon's independent motor tracker is not used.
    """
    wanted = vision_settings.head_tracking
    if wanted == "auto":
        if vision_infer_reachable(vision_settings.endpoint):
            return "external"
        log.info("Idle tracking: external detector unavailable; using local face boxes")
        return "local"
    if wanted == "external" and not vision_infer_reachable(vision_settings.endpoint):
        log.warning("Face tracking: external detector %s unavailable; camera continues", vision_settings.endpoint)
    return wanted


#: Knobs for the sound-pressure path (onset/hold) — the criteria live in `src/sound_onset.py`:
#: how many dB above the **adaptive noise floor** counts as "someone speaking" / onset debounce /
#: release hysteresis / frame clock. It only drives the head's idle animation (body presentation)
#: and takes no part in dialogue turn-taking — that belongs to the listener app.
_VOICE_MARGIN_DB = 12.0
_VOICE_ONSET_MS = 80.0
_VOICE_HOLD_S = 1.0
_VOICE_POLL_S = 0.2


async def _wire_voice_pose(
    matrix: Matrix, head: Head, speech: Speech | None, mic: BodyMicCapture, log: LoggerItf
) -> Callable[[], Awaitable[None]]:
    """clause + thinking topics + local sound pressure → head idle pose (listening feedback).

    Same skeleton as the core's `_wire_mood` in bodies/avatar: window + watermark +
    expiry self-wakeup, only the sink differs — there the mood is pushed to the orb
    on screen, here it switches the idle mode.

    **Two layers of input** (see the header of src/voice_pose.py, added after measuring
    on hardware on 2026-09-28):
    - onset and hold consume the **sound pressure of local mic frames** (adaptive noise
      floor, criteria in src/sound_onset.py) — a clause is a finalized event, so using it
      as the onset criterion lags by several seconds, and the gaps between two finalized
      clauses let the pose fall back to breathing mid-sentence (measured five rounds on
      the real robot);
    - who is speaking consumes clauses (the speaking-side watermark outranks the
      listening side, so my own voice never drags me into listening while I am silent).

    **Never steals two states**: `head_tracking` (the automatic or explicitly pinned face-tracking policy)
    and `hold` (wake animation / motor commands in flight / explicit hold). Those belong
    to someone else, not to this pose.

    The speaking side does not use ClauseTopic(role=ghost): that path bridges the Speech
    in the **host container**, while this mode's mouth lives in this process — see the
    header of src/voice_pose.py.
    """
    # The speaking side has no dedicated pose: breathing continues as usual (the body-layer
    # idle is not interrupted by root's say), but it must **never** flip to listening — this
    # is how "speaking > listening" lands on the body.
    pose_modes = {
        SPEAKING: IdleMode.breathing.value,
        LISTENING: IdleMode.listening.value,
        THINKING: IdleMode.thinking.value,
        IDLE: IdleMode.breathing.value,
    }
    clause_window = matrix.session.topics.create_window_for(ClauseTopic, max_size=10)
    thinking_window = matrix.session.topics.create_window_for(ThinkingTopic, max_size=5)
    await clause_window.wait_started()
    await thinking_window.wait_started()

    evaluator = VoicePoseEvaluator(clause_window, thinking_window)
    loop = asyncio.get_running_loop()
    wake: list[asyncio.Task | None] = [None]
    closed = False

    async def _wake_after(delay: float) -> None:
        await asyncio.sleep(delay)
        _apply()

    def _reschedule(expiry: float | None) -> None:
        """Reschedule the self-wakeup on the event loop (cancelling the old one first). expiry=None = will not change on its own."""
        task = wake[0]
        if task is not None and task is not asyncio.current_task() and not task.done():
            task.cancel()
        wake[0] = None
        if expiry is None:
            return
        wake[0] = loop.create_task(_wake_after(max(0.0, expiry - time.monotonic())))

    def _apply() -> None:
        """Compute the pose once and apply it to the head — **runs only on the event loop**."""
        if closed:
            return
        now = time.monotonic()
        pose = evaluator.eval(sound_active=onset.active(now))
        # When the listening window closes, log a measurement: how high the sound pressure peaked
        # in this segment, and what the noise level and threshold were.
        # It is the sole evidence for tuning `_VOICE_MARGIN_DB` (see sound_onset.reset_peak).
        if last_pose[0] == LISTENING and pose != LISTENING:
            log.info(
                "voice sound window closed: peak=%.1f floor=%.1f thr=%.1f",
                onset.reset_peak(), onset.floor_db, onset.threshold_db,
            )
        last_pose[0] = pose
        # Schedule the next self-wakeup first: even if the pose is unchanged but the watermark was extended, it must be rescheduled.
        _reschedule(evaluator.pending_expiry())
        mode = head.idle_mode()
        if mode in (IdleMode.head_tracking.value, IdleMode.hold.value):
            return
        wanted = pose_modes[pose]
        if mode == wanted:
            return
        head.switch_idle_mode(wanted)
        log.info(
            "voice pose -> %s (%s) [rms=%.1f floor=%.1f thr=%.1f]",
            pose, wanted, onset.level_db, onset.floor_db, onset.threshold_db,
        )

    def _on_topic(_window) -> None:
        # Window callbacks run on the subscription thread; state switching always goes back to the event loop.
        loop.call_soon_threadsafe(_apply)

    def _on_ghost_clause(clause) -> None:
        # Audio worker thread: only enqueue (thread-safe); recompute on the event loop.
        evaluator.note_ghost_clause(clause.text)
        loop.call_soon_threadsafe(_apply)

    # ── onset/hold: sound pressure of local mic frames (adaptive noise floor, see src/sound_onset.py) ──
    # Deliberately not the capture layer's `meta.is_silent` (fixed -50 dBFS): on the real robot the
    # room noise floor sits above it, and the pose would stay stuck in listening. Only the level is
    # fed in here; all criteria live in SoundOnset.
    onset = SoundOnset(
        margin_db=_VOICE_MARGIN_DB,
        onset_ms=_VOICE_ONSET_MS,
        hold_s=_VOICE_HOLD_S,
    )

    def _on_mic_chunk(chunk: AudioChunk) -> None:
        onset.feed(chunk.meta.rms_db, time.monotonic())

    unsubs = [mic.on_audio_chunk(_on_mic_chunk)]

    last_pose: list[str | None] = [None]   # pose computed in the previous tick (used only for log transitions)

    async def _watch_sound() -> None:
        """Sound pressure is a continuous quantity with no events to await — recompute every 0.2s (state switching is idempotent, unchanged means untouched)."""
        while True:
            await asyncio.sleep(_VOICE_POLL_S)
            _apply()

    sound_task = asyncio.create_task(_watch_sound())

    unsubs.extend((clause_window.on_change(_on_topic), thinking_window.on_change(_on_topic)))
    if speech is not None:
        unsubs.append(speech.on_clause(_on_ghost_clause))
    log.info("voice pose wiring ready (clause + thinking + sound + local speech)")

    async def close() -> None:
        nonlocal closed
        closed = True
        for unsub in unsubs:
            unsub()
        tasks = [task for task in (sound_task, wake[0]) if task is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    return close


async def _serve(matrix: Matrix, root, speech: Speech | None) -> None:
    value = NodePresence(started=True, alias=matrix.this.name)
    offline = NodePresence(started=False, alias=matrix.this.name)
    presence = await matrix.session.parameters.declare(offline)

    async def online() -> None:
        if speech is not None:
            await speech.start()
        # b2 starts the remote command connection after channel startup.
        # This flag reports local readiness only; hosts probe status themselves.
        presence.set(value)

    root.build.startup(online)
    try:
        await matrix.provide_channel(root)
    finally:
        try:
            presence.set(offline)
        except Exception:
            matrix.logger.warning("NodePresence offline publish failed", exc_info=True)


async def main(matrix: Matrix) -> None:
    container = matrix.container
    ws = matrix.workspace       # host workspace for shared resources (identity, models)
    cell_ws = matrix.cell_workspace  # app workspace for app-specific configs/assets/runtime
    log = container.force_fetch(LoggerItf)
    mode_name = matrix.env.mode_name   # Note: mode_name is not on Matrix, it is on Environment

    tts = None if os.getenv("REACHY_NODE_DISABLE_TTS") == "1" else container.force_fetch(TTS)
    hostname = os.getenv("REACHY_NODE_HOST")

    # -- Align camera mode before connecting: whatever the daemon reports, the client receives --
    # When the two sides disagree on resolution, IPC pipeline negotiation fails (no picture at all),
    # and this SDK's default happens to be the 1080p60 mode at which this camera's exposure breaks.
    # Both issues are handled once at startup, and both only degrade, never block — the node should
    # still do what it can when the daemon is absent.
    daemon_api = DaemonApi(hostname, logger=log)
    daemon_camera_specs = daemon_api.camera_specs()
    if (camera_mode_note := align_client_camera(daemon_camera_specs, log)) is not None:
        log.info(camera_mode_note)
    dark_mode_warning(daemon_camera_specs, log)

    mini = ReachyMini(
        log_level="WARNING",
        **({"host": hostname, "connection_mode": "network"} if hostname else {}),
    )
    mic = spectrum = mixer = close_pose = recorder_worker = sound = None
    vision_server = groove_server = perceiver = stream_index = None

    try:
        mixer = AudioMixer(mini, logger=log)
        speech = None
        if tts is not None:
            player = ReachyMiniStreamPlayer(mini, mixer, logger=log)
            container.set(StreamAudioPlayer, player)
            speech = BaseTTSSpeech(player=player, tts=tts, logger=log)
            container.set(Speech, speech)

        # -- Ears: capture and stream only. ASR / turn-taking / etiquette / signal belong to the listener app --
        # capture is owned by the node (the recorder worker uses it too); echo cancellation is handled
        # by ReachyMini hardware, so this node installs no software AEC.
        mic = BodyMicCapture(mini=mini, logger=log)
        # Onboard mic: 16k mono int16; the wire format is the same as the Mac capture node's.
        # The host's ReachyStreamCapture unpacks by audio/pcm/reachy_mini,
        # then feeds the official HostListener; standalone hosts may also subscribe to this stream.
        pcm_format = PcmFormat(rate=mic.sample_rate, channels=mic.channels)
        mic.on_audio_chunk(
            lambda chunk: matrix.session.pub_stream_delta(
                "audio/pcm/reachy_mini", pack_chunk_v2(chunk, pcm_format)
            )
        )
        await mic.start()

        # -- vision pipeline --
        frame_source = ReachyFrameSource(mini, logger=log)

        vision_settings = YamlConfigStore(cell_ws.configs()).get_or_create(VisionSettings())

        tracking_backend = "off"
        if vision_settings.enabled:
            tracking_backend = _resolve_head_tracking(vision_settings, log)
            log.info("Face tracking backend: %s (node owns the motor loop)", tracking_backend)

        async def _init_vision():
            """One decision point: vision fully on or fully off. No middle ground."""
            nonlocal vision_server, perceiver, stream_index
            if not vision_settings.enabled:
                log.info("ReachyMini vision disabled (vision.yml enabled=false)")
                return NullPerceiver(), NullHeadTracker(), None

            try:
                face_lost_timeout = _vision_thresholds(mode_name)
                detector = None
                if tracking_backend == "local":
                    from reachy_node.vision.local_detector import LocalFaceDetector
                    try:
                        detector = LocalFaceDetector()
                    except Exception:
                        log.warning("Local face detector unavailable; camera remains enabled", exc_info=True)
                face_perceiver = Perceiver(
                    source=frame_source,
                    detector=detector,
                    vision_endpoint=vision_settings.endpoint,
                    capture_fps=vision_settings.capture_fps,
                    detect_fps=vision_settings.detect_fps,
                    face_lost_timeout=face_lost_timeout,
                    logger=log,
                )
                face_perceiver.start()
                perceiver = face_perceiver
                # Detection never writes motors. Only this tracker owns idle motion,
                # and Head.idle_yielded cancels/awaits it before body actions.
                head_tracker = (
                    HeadTracker(mini, face_perceiver, logger=log)
                    if tracking_backend in ("external", "local")
                    else NullHeadTracker()
                )

                appearance_img = Image.open(
                    io.BytesIO(cell_ws.assets().get("appearance.png"))
                )
                vision = Vision(face_perceiver, appearance_img, logger=log)

                # -- Vision stream (always on, tied to the vision pipeline) — robot-view MJPEG + direct stream resource write.
                # Data plane: writes the shared index video-stream://webcam/reachymini, with zero runtime writes.
                try:
                    from reachy_node.vision.stream_server import start_vision_stream_server
                    vision_server = start_vision_stream_server(
                        face_perceiver, port=vision_settings.stream_port, logger=log,
                    )
                    stream_url = os.getenv("REACHY_NODE_STREAM_URL") or (
                        f"http://127.0.0.1:{vision_server.server_port}/stream"
                    )
                    index = VideoStreamStorage(
                        os.getenv("REACHY_NODE_STREAM_INDEX") or streams_root(ws), host="webcam"
                    )
                    index.upsert_stream(VideoStreamInfo(
                        host="webcam",
                        path="reachymini",
                        description="Reachy Mini camera view",
                        label="Reachy Mini camera view",
                        stream_url=stream_url,
                    ))
                    stream_index = index
                except Exception as e:
                    log.warning("ReachyMini vision stream server unavailable: %s", e)

                return face_perceiver, head_tracker, vision
            except Exception as e:
                if perceiver is not None:
                    perceiver.stop()
                    perceiver = None
                log.warning("ReachyMini vision pipeline unavailable: %s", e)
                return NullPerceiver(), NullHeadTracker(), None

        face_perceiver, head_tracker, vision = await _init_vision()

        # -- emotions --
        try:
            emotions = await asyncio.to_thread(_load_emotions, cell_ws.configs())
        except Exception:
            log.warning(
                "Emotion assets unavailable; expression commands disabled. "
                "Preload with: uv run --locked --no-sync python -m reachy_node.emotions",
                exc_info=True,
            )
            emotions = {}

        # -- components --
        # head is built first: body/antennas motions all need it to yield the idle animation (see Head.idle_yielded).
        head = Head(mini, head_tracker, face_perceiver, logger=log)
        body = Body(mini, head, emotions)
        antennas = Antennas(mini, head)

        # -- Listening feedback: onset consumes local sound pressure, who-speaks consumes clauses → head idle pose --
        # Wiring shares its origin with the core (see the header of src/voice_pose.py): listening = sound pressure ∪ ClauseTopic,
        # speaking = this process's Speech.on_clause, thinking = the host's ThinkingTopic.
        # It only drives the head's idle animation — it takes no part in turn-taking and emits no bus messages.
        close_pose = await _wire_voice_pose(matrix, head, speech, mic, log)

        # -- faces publishing has been retired (2026-09-08, vision-wall-locator) --
        # Presence frames are no longer published; the stream resource (video-stream://webcam/reachymini) carries frames only.

        # -- audio file player --
        file_player = ReachyMiniAudioFilePlayer(mini, mixer=mixer, logger=log)

        # -- sound --
        sound_storage = cell_ws.assets().sub_storage("audio")
        sound = Sound(mini, file_player, mixer, sound_storage)

        # -- music --
        music_cache_dir = cell_ws.runtime().sub_storage("music_cache").abspath()
        # Choreography .ctml landing directory: owned by the node; ghost only copies the absolute path from the choreograph receipt.
        dances_dir = cell_ws.runtime().sub_storage("dances").abspath()
        music = Music(sound, mini, music_cache_dir, dances_dir=dances_dir, logger=log)

        # -- music groove screen (passive display surface) --
        # The webview opens this page and pulses along with the playback state on its own; body motions
        # go through save_ctml choreography and are unrelated to this service. If ui_theme fails to load,
        # it only degrades to the page's fallback style — it must never keep the body node from starting.
        music_visual_settings = YamlConfigStore(cell_ws.configs()).get_or_create(
            MusicVisualSettings()
        )
        if music_visual_settings.enabled:
            # Spectrum taps the real PCM of the mixed output (bounded queue + drop_oldest, so it never slows playback).
            spectrum = SpectrumTap(mixer, logger=log)

            def _groove_state() -> dict:
                """One state snapshot for the groove page: playback progress (music) + band energies (spectrum)."""
                state = music.groove_state()
                state["bands"] = spectrum.bands()
                return state

            try:
                groove_server = start_groove_server(
                    state_provider=_groove_state,
                    theme_provider=None,
                    host=music_visual_settings.host,
                    port=music_visual_settings.port,
                    logger=log,
                )
            except Exception:
                log.warning("Music visualizer unavailable; display keeps its previous state", exc_info=True)
        else:
            log.info("music groove disabled (music_visual.yml enabled=false)")

        # -- states --
        waken = WakenState(
            mini, head_tracker, face_perceiver, body, head, antennas,
            music=music, logger=log,
            named_tracking=(tracking_backend in ("external", "local")),
        )
        asleep = AsleepState(mini, face_perceiver, logger=log)

        # -- video recorder --
        video_recorder = None
        try:
            _vr_config_store = YamlConfigStore(cell_ws.configs())
            _vr_cfg = _vr_config_store.get_or_create(VideoRecordSettings())
            _vr_storage = cell_ws.runtime().sub_storage("video_records")
            _vr_output_sub = mixer.subscribe_output("video_recorder")

            recorder_worker = VideoRecorderWorker(
                mini=mini,
                frame_source=frame_source,
                storage=_vr_storage,
                fps=_vr_cfg.video_record_fps,
                mic_enabled=_vr_cfg.video_record_mic_enabled,
                mic_rate=_vr_cfg.video_record_mic_rate,
                mic_channels=_vr_cfg.video_record_mic_channels,
                mic_delay_ms=_vr_cfg.video_record_mic_delay_ms,
                x264_crf=_vr_cfg.video_record_x264_crf,
                x264_preset=_vr_cfg.video_record_x264_preset,
                audio_bitrate_kbps=_vr_cfg.video_record_audio_bitrate_kbps,
                scale=_vr_cfg.video_record_scale,
                max_width=_vr_cfg.video_record_max_width,
                max_height=_vr_cfg.video_record_max_height,
                keep_tmp=_vr_cfg.video_record_keep_tmp,
                output_audio_sub=_vr_output_sub,
                mic_capture=mic,
                container=container,
            )
            video_recorder = VideoRecorder(recorder_worker)
        except Exception as e:
            log.warning("ReachyMini video recorder unavailable: %s", e)

        # -- assemble reachy_mini channel --
        moss = MossInReachyMini(
            mini,
            head,
            waken,
            asleep,
            sound=sound,
            vision=vision,
            music=music,
            video_recorder=video_recorder,
            face_perceiver=face_perceiver,
            logger=log,
        )
        # A single mesh root carries three sibling capability channels. Vision
        # reads and sound playback do not occupy the body motor queue.
        root_channel = make_root(simulated=False, daemon_api=daemon_api)

        # -- Mouth mounted on root: with_module attaches say (and mute) to the root channel --
        # register_content_command=False: no __content__ registration — bare text is never spoken;
        # <say> is the only speech path (same semantics as install_silent_content on the lynn side).
        if speech is not None:
            root_channel.with_module(
                SpeechChannelModule(speech=speech, register_content_command=False)
            )
            root_channel.build.close(speech.close)

        moss.attach_to(root_channel)

        await _serve(matrix, root_channel, speech)

    finally:
        for close in (close_pose, getattr(sound, "stop_sound", None), getattr(mic, "close", None)):
            if close is None:
                continue
            try:
                await close()
            except Exception:
                log.warning("Resource cleanup failed: %s", close, exc_info=True)
        callbacks = [
            *(cb for server in (groove_server, vision_server) if server is not None
              for cb in (server.shutdown, server.server_close)),
            getattr(recorder_worker, "stop_recording", None),
            getattr(recorder_worker, "stop", None),
            getattr(perceiver, "stop", None),
            getattr(spectrum, "close", None),
            getattr(mixer, "stop", None),
        ]
        if stream_index is not None:
            callbacks.append(lambda: stream_index.remove_stream("video-stream://webcam/reachymini"))
        for close in callbacks:
            if close is not None:
                try:
                    await asyncio.to_thread(close)
                except Exception:
                    log.warning("Resource cleanup failed: %s", close, exc_info=True)
        mini.__exit__(None, None, None)
