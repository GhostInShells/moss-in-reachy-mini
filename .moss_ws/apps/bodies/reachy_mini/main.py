"""Reachy Mini body app — standalone process for ReachyMini hardware control.

Provides a single root channel (reachy_mini) that combines:
- Body control commands (MossInReachyMini state machine)
- say command: TTS speech output via ReachyMini speaker (PatchedTTSSpeech)
"""

import asyncio
import io
import json
from pathlib import Path

import numpy as np

from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.contracts.configs import YamlConfigStore
from ghoshell_moss.contracts.speech import Speech, StreamAudioPlayer, TTS
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.host.speech.capture.matrix_audio_transport import MatrixAudioTransport
from PIL import Image
from reachy_mini import ReachyMini

from framework.audio.patched_tts_speech import PatchedTTSSpeech
from framework.topics.hearing import HearingTopic
from framework.topics.thinking import ThinkingTopic

from audio.body_mic_capture import BodyMicCapture
from audio.file_player import ReachyMiniAudioFilePlayer
from audio.mixer import AudioMixer
from audio.player import ReachyMiniStreamPlayer
from camera.frame_source import ReachyFrameSource
from components.antennas import Antennas
from components.body import Body
from components.head import Head
from components.head_tracker import HeadTracker, NullHeadTracker
from components.music import Music
from components.sound import Sound
from components.vision import Vision
from moss import MossInReachyMini
from state.asleep import AsleepState
from state.boring import BoringState
from state.waken import WakenState
from video.recorder_channel import VideoRecorder
from video.recorder_worker import VideoRecorderWorker
from video.settings import VideoRecordSettings
from vision.null import NullPerceiver
from vision.perceiver import Perceiver
from vision.person_binder_client import PersonBinderClient
from vision.settings import VisionSettings


def _load_emotions(configs_storage) -> dict:
    """Load emotion parameters from app configs/reachy_mini_emotions/."""
    storage = configs_storage.sub_storage("reachy_mini_emotions")
    emotions = {}
    root = Path(storage.abspath())
    if root.is_dir():
        for path in root.iterdir():
            name = path.name
            if name.endswith(".json"):
                emotion = name.rstrip(".json")
                params = json.loads(storage.get(name))
                emotions[emotion] = params
    return emotions


_VISION_THRESHOLDS_BY_MODE: dict[str, tuple[float, float]] = {
    "home": (2.0, 8.0),
    "show": (0.8, 3.0),
    "live_stream": (1.5, 5.0),
    "default": (1.5, 5.0),
}


def _vision_thresholds(mode_name: str) -> tuple[float, float]:
    return _VISION_THRESHOLDS_BY_MODE.get(
        mode_name, _VISION_THRESHOLDS_BY_MODE["default"]
    )


async def main(matrix: Matrix) -> None:
    container = matrix.container
    ws = matrix.workspace       # host workspace for shared resources (identity, models)
    cell_ws = matrix.cell_workspace  # app workspace for app-specific configs/assets/runtime
    log = container.force_fetch(LoggerItf)
    tts = container.force_fetch(TTS)
    mode_name = matrix.mode_name

    mini = ReachyMini(log_level="WARNING")

    try:
        # -- audio pipeline --
        mixer = AudioMixer(mini, logger=log)
        transport = MatrixAudioTransport(matrix=matrix)
        player = ReachyMiniStreamPlayer(mini, mixer, logger=log, transport=transport)
        container.set(StreamAudioPlayer, player)

        speech = PatchedTTSSpeech(logger=log, player=player, tts=tts)
        container.set(Speech, speech)  # 显式注入本地 speech，覆盖 mode 的 RemoteSpeechProvider

        # -- vision pipeline --
        frame_source = ReachyFrameSource(mini, logger=log)

        vision_settings = YamlConfigStore(cell_ws.configs()).get_or_create(VisionSettings())

        async def _init_vision():
            """One decision point: vision fully on or fully off. No middle ground."""
            if not vision_settings.enabled:
                log.info("ReachyMini vision disabled (vision.yml enabled=false)")
                return NullPerceiver(), NullHeadTracker(), None

            try:
                binder = PersonBinderClient(cache=matrix.session.cache)
                await binder.load_all()
                face_lost_timeout, disappear_threshold = _vision_thresholds(mode_name)
                face_perceiver = Perceiver(
                    source=frame_source,
                    binder=binder,
                    vision_endpoint=vision_settings.endpoint,
                    capture_fps=vision_settings.capture_fps,
                    detect_fps=vision_settings.detect_fps,
                    face_lost_timeout=face_lost_timeout,
                    disappear_threshold=disappear_threshold,
                    logger=log,
                )
                face_perceiver.start()
                head_tracker = HeadTracker(mini, face_perceiver, logger=log)

                appearance_img = Image.open(
                    io.BytesIO(cell_ws.assets().get("appearance.png"))
                )
                vision = Vision(face_perceiver, binder, appearance_img, logger=log)

                if vision_settings.debug_ui:
                    try:
                        from debug.vision_debug_server import start_vision_debug_server
                        start_vision_debug_server(
                            face_perceiver, port=vision_settings.debug_port, logger=log,
                        )
                    except Exception as e:
                        log.warning("ReachyMini vision debug UI unavailable: %s", e)

                return face_perceiver, head_tracker, vision
            except Exception as e:
                log.warning("ReachyMini vision pipeline unavailable: %s", e)
                return NullPerceiver(), NullHeadTracker(), None

        face_perceiver, head_tracker, vision = await _init_vision()

        # -- emotions --
        emotions = _load_emotions(cell_ws.configs())

        # -- components --
        body = Body(mini, emotions)
        head = Head(mini, head_tracker, face_perceiver, logger=log)
        antennas = Antennas(mini)

        # -- hearing subscription: deliberate speech → listening pose --
        async def _watch_hearing():
            subscriber = matrix.session.topics.subscribe_model(HearingTopic)
            async with subscriber:
                while True:
                    topic = await subscriber.poll_model()
                    if topic is None:
                        continue
                    if not topic.deliberate:
                        continue
                    if topic.kind == "started":
                        head.switch_idle_mode("listening")
                    elif topic.kind in ("final", "aborted"):
                        head.switch_idle_mode("breathing")

        hearing_task = asyncio.create_task(_watch_hearing())

        # -- thinking subscription: ghost thinking → thinking pose --
        async def _watch_thinking():
            subscriber = matrix.session.topics.subscribe_model(ThinkingTopic)
            async with subscriber:
                while True:
                    topic = await subscriber.poll_model()
                    if topic is None:
                        continue
                    if topic.kind == "started":
                        head.switch_idle_mode("thinking")
                    elif topic.kind == "ended":
                        head.switch_idle_mode("breathing")

        thinking_task = asyncio.create_task(_watch_thinking())

        # -- audio file player --
        file_player = ReachyMiniAudioFilePlayer(mini, mixer=mixer, logger=log)

        # -- sound --
        sound_storage = cell_ws.assets().sub_storage("audio")
        sound = Sound(mini, file_player, mixer, sound_storage)

        # -- music --
        music_cache_dir = cell_ws.runtime().sub_storage("music_cache").abspath()
        music = Music(sound, mini, music_cache_dir, logger=log)

        # -- body mic capture --
        body_mic = BodyMicCapture(mini=mini, matrix=matrix, logger=log)

        # -- states --
        waken = WakenState(
            mini, head_tracker, face_perceiver, body, head, antennas,
            music=music, logger=log,
        )
        boring = BoringState(mini, face_perceiver, logger=log)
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
                container=container,
                matrix=matrix,
            )
            video_recorder = VideoRecorder(recorder_worker)
        except Exception as e:
            log.warning("ReachyMini video recorder unavailable: %s", e)

        # -- assemble reachy_mini channel --
        moss = MossInReachyMini(
            mini,
            head,
            waken,
            boring,
            asleep,
            sound=sound,
            vision=vision,
            music=music,
            video_recorder=video_recorder,
            body_mic=body_mic,
            face_perceiver=face_perceiver,
            logger=log,
            cache=matrix.session.cache,
        )
        reachy_channel = moss.as_channel()

        # -- speech: host synthesizes TTS, publishes PCM via Zenoh "audio/pcm" --
        # No more proxy RPC for speech.  The host cell's RemotePlayer publishes
        # raw PCM to the Zenoh stream; we subscribe and push directly to the mixer.
        # Wire format per chunk:
        #   [4 bytes rate (uint32 BE)] [1 byte channels] [PCM int16 LE ...]
        # rate=0 means "clear tts buffer".

        def _on_host_pcm(data: bytes) -> None:
            if len(data) < 5:
                return
            import struct

            rate, channels = struct.unpack(">IB", data[:5])
            pcm = data[5:]

            if rate == 0:
                mixer.clear("tts")
                return
            if len(pcm) == 0:
                return

            arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
            samples_per_channel = len(arr) // channels if channels > 0 else len(arr)
            arr = arr.reshape(samples_per_channel, channels)
            mixer.push("tts", arr, rate=int(rate), channels=int(channels))

        transport.sub_pcm_callback(_on_host_pcm)

        reachy_channel.build.startup(speech.start)
        reachy_channel.build.close(speech.close)

        await matrix.provide_channel(reachy_channel)

    finally:
        mini.__exit__(None, None, None)


if __name__ == "__main__":
    Matrix.discover().run(main)
