"""Reachy Mini channel — provided by the host cell rather than a separate app.

Uses ``PrimeChannel.on_bootstrap`` to delay all IoC-dependent initialisation
until the channel is materialised at runtime.  This lets ``modes/*/channels.py``
import the module-level ``reachy_mini_chan`` object without needing a
container reference at import time.
"""

import io
import json
import os
from pathlib import Path

from ghoshell_common.contracts import LoggerItf
from ghoshell_container import IoCContainer
from ghoshell_moss import PyChannel
from ghoshell_moss.contracts.speech import StreamAudioPlayer
from ghoshell_moss.contracts.workspace import Workspace
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.host.speech.capture.matrix_audio_transport import MatrixAudioTransport
from PIL import Image
from reachy_mini import ReachyMini

from framework.identity import IdentityService

from moss_in_reachy_mini.audio.body_mic_capture import BodyMicCapture
from moss_in_reachy_mini.audio.file_player import ReachyMiniAudioFilePlayer
from moss_in_reachy_mini.audio.mixer import AudioMixer
from moss_in_reachy_mini.audio.player import ReachyMiniStreamPlayer
from moss_in_reachy_mini.camera.frame_source import ReachyFrameSource
from moss_in_reachy_mini.components.antennas import Antennas
from moss_in_reachy_mini.components.body import Body
from moss_in_reachy_mini.components.head import Head
from moss_in_reachy_mini.components.head_tracker import HeadTracker
from moss_in_reachy_mini.components.music import Music
from moss_in_reachy_mini.components.sound import Sound
from moss_in_reachy_mini.components.vision import Vision
from moss_in_reachy_mini.moss import MossInReachyMini
from moss_in_reachy_mini.state.asleep import AsleepState
from moss_in_reachy_mini.state.boring import BoringState
from moss_in_reachy_mini.state.waken import WakenState
from moss_in_reachy_mini.video.recorder_channel import VideoRecorder


def _load_emotions(ws: Workspace) -> dict:
    storage = ws.configs().sub_storage("reachy_mini_emotions")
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


# per-mode 视觉追踪阈值（visual-track-foundation Key Decision #7）。
# (face_lost_timeout, disappear_threshold)。具体数值实机调节。
_VISION_THRESHOLDS_BY_MODE: dict[str, tuple[float, float]] = {
    "home": (2.0, 8.0),       # 人少停留久，宽容遮挡
    "show": (0.8, 3.0),       # 人多流动快，避免长 ID 拖尾
    "live_stream": (1.5, 5.0),
    "default": (1.5, 5.0),
}


def _vision_thresholds(mode_name: str) -> tuple[float, float]:
    return _VISION_THRESHOLDS_BY_MODE.get(mode_name, _VISION_THRESHOLDS_BY_MODE["default"])


def _vision_models_enabled() -> bool:
    """视觉模型开关。控制是否加载人脸识别(insightface)与手势识别(mediapipe)两个模型。
    原始摄像头图像(FrameSource)不受此开关影响,始终可获取。
    默认开启(开发机/笔记本不受影响);板子上设 MOSS_VISION_MODELS_ENABLED=0 关闭,
    以避免加载 insightface/onnxruntime/mediapipe 等缺少 ARM wheel 的重依赖。"""
    return os.environ.get("MOSS_VISION_MODELS_ENABLED", "1").strip().lower() not in ("0", "false", "no", "")


def _vision_debug_ui_enabled() -> bool:
    """调试用 MJPEG 视频流开关。默认关闭;设 MOSS_VISION_DEBUG_UI=1 时,在守护线程
    启动一个 HTTP server,浏览器打开即可看到带 bbox 标注的加工后视觉画面。"""
    return os.environ.get("MOSS_VISION_DEBUG_UI", "0").strip().lower() in ("1", "true", "yes")


def _vision_debug_port() -> int:
    try:
        return int(os.environ.get("MOSS_VISION_DEBUG_PORT", "8088"))
    except ValueError:
        return 8088


def _bootstrap_reachy_mini(channel: PyChannel, container: IoCContainer) -> None:
    """Initialise all ReachyMini components and wire them into *channel*."""
    ws = container.force_fetch(Workspace)
    log = container.force_fetch(LoggerItf)
    mini = ReachyMini(log_level="WARNING")
    matrix = container.force_fetch(Matrix)
    mode_name = matrix.mode_name

    # -- hardware objects (direct construction, no IoC providers) --
    frame_source = ReachyFrameSource(mini, logger=log)
    mixer = AudioMixer(mini, logger=log)

    # Register StreamAudioPlayer for downstream IoC consumers (PatchedTTSSpeechProvider).
    transport = MatrixAudioTransport(matrix=matrix)
    player = ReachyMiniStreamPlayer(mini, mixer, logger=log, transport=transport)
    container.set(StreamAudioPlayer, player)

    # -- 统一身份栈(unified-identity):从 IoC 拿共享单例,不在此新建 --
    # IdentityService 由 IdentityServiceProvider 造成单例(body-agnostic 认知底座,自带
    # registry + profile_store + pin 池)。identity channel 与视觉 perceiver force_fetch 到
    # 的是**同一个**实例 —— pin 池是二者的交汇点(视觉认出往里 pin,channel 读同一池)。
    identity = container.force_fetch(IdentityService)
    identity_storage = ws.runtime().sub_storage("identity")

    # -- vision pipeline (optional) --
    face_perceiver = None
    head_tracker = None
    face_recognizer = None
    if _vision_models_enabled():
        try:
            from framework.vision.backends.face import create_face_backend
            from framework.vision.backends.gesture import create_gesture_backend
            from framework.vision.perceiver import Perceiver
            from framework.vision.recognizer import FaceRecognizer

            # -- face backend selection (env: MOSS_FACE_BACKEND) --
            # 判断逻辑收敛在工厂里;这里只拿结果,backend 与对应 embeddings 文件配套返回。
            face_backend, known_faces_filename = create_face_backend(
                model_dir=ws.runtime().sub_storage("models").sub_storage("vision").abspath(),
                logger=log,
            )
            face_recognizer = FaceRecognizer(
                identity_storage=identity_storage,
                registry=identity.registry,
                backend_filename=known_faces_filename,
            )
            identity.face_recognizer = face_recognizer
            gesture_backend = create_gesture_backend(
                model_dir=ws.runtime().sub_storage("models").sub_storage("vision").abspath(),
                logger=log,
            )
            # Trigger synchronous model loading now. This mirrors the old
            # FaceAnalysis.prepare() call that used to live in Perceiver.__init__
            # and provides the ~10s window for ReachyMini WiFi to stabilise
            # before WakenState calls enable_motors() / wake_up().
            face_backend.prepare_async()
            face_lost_timeout, disappear_threshold = _vision_thresholds(mode_name)
            face_perceiver = Perceiver(
                source=frame_source,
                recognizer=face_recognizer,
                identity=identity,
                face_backend=face_backend,
                gesture_backend=gesture_backend,
                face_lost_timeout=face_lost_timeout,
                disappear_threshold=disappear_threshold,
                logger=log,
            )
            face_perceiver.start()
            head_tracker = HeadTracker(mini, face_perceiver, logger=log)

            # 调试用 MJPEG 视频流(MOSS_VISION_DEBUG_UI=1)。独立 try,失败不影响视觉管线。
            if _vision_debug_ui_enabled():
                try:
                    from moss_in_reachy_mini.debug.vision_debug_server import (
                        start_vision_debug_server,
                    )
                    start_vision_debug_server(
                        face_perceiver, port=_vision_debug_port(), logger=log
                    )
                except Exception as e:
                    log.warning("ReachyMini vision debug UI unavailable: %s", e)
        except Exception as e:
            log.warning("ReachyMini vision pipeline unavailable: %s", e)
    else:
        log.info("ReachyMini vision models disabled (MOSS_VISION_MODELS_ENABLED=0)")

    # 视觉关闭(或 pipeline 构造失败)时注入空对象,让 state/component 无需 None 判断即可降级。
    # face_recognizer 仍保持 None,使下方人脸录入(需真实模型)继续禁用。
    if face_perceiver is None:
        from framework.vision.null import NullPerceiver
        from moss_in_reachy_mini.components.head_tracker import NullHeadTracker

        face_perceiver = NullPerceiver()
        head_tracker = NullHeadTracker()

    # -- emotions --
    emotions = _load_emotions(ws)

    # -- components --
    body = Body(mini, emotions)
    head = Head(mini, head_tracker, face_perceiver, logger=log)
    antennas = Antennas(mini)

    # -- audio pipeline --
    player = ReachyMiniAudioFilePlayer(mini, mixer=mixer, logger=log)

    # -- sound --
    sound_storage = ws.assets().sub_storage("audio")
    sound = Sound(mini, player, mixer, sound_storage)

    # -- music --
    music_cache_dir = ws.runtime().sub_storage("music_cache").abspath()
    music = Music(sound, mini, music_cache_dir, logger=log)

    # -- body mic capture (Reachy onboard mic → audio/pcm/reachy_mini stream) --
    body_mic = BodyMicCapture(mini=mini, matrix=matrix, logger=log)

    # -- states --
    waken = WakenState(mini, head_tracker, face_perceiver, body, head, antennas, music=music, logger=log)
    boring = BoringState(mini, face_perceiver, logger=log)
    asleep = AsleepState(mini, face_perceiver, logger=log)

    # -- vision --
    vision = None
    if face_recognizer is not None:
        try:
            appearance_img = Image.open(io.BytesIO(ws.assets().get("appearance.png")))
            vision = Vision(face_perceiver, identity, appearance_img, logger=log)
        except Exception as e:
            log.warning("ReachyMini vision component unavailable: %s", e)

    # -- video recorder (optional, disabled in live_stream to avoid ffmpeg/douyin conflict) --
    # Constructed directly like vision backends — no IoC provider needed.
    video_recorder = None
    if mode_name != "live_stream":
        try:
            from moss_in_reachy_mini.video.recorder_worker import VideoRecorderWorker
            from moss_in_reachy_mini.video.settings import VideoRecordSettings
            from ghoshell_moss.contracts.configs import ConfigStore

            _vr_config_store = container.force_fetch(ConfigStore)
            _vr_cfg = _vr_config_store.get_or_create(VideoRecordSettings())

            # FrameSource is constructed above unconditionally — reuse it.
            _vr_storage = ws.runtime().sub_storage("video_records")
            _vr_matrix = container.force_fetch(Matrix)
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
                matrix=_vr_matrix,
            )
            video_recorder = VideoRecorder(recorder_worker)
        except Exception as e:
            log.warning("ReachyMini video recorder unavailable: %s", e)

    # -- assemble --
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
    )
    moss.as_channel(channel)
    log.info("ReachyMini channel bootstrapped in host cell")


# Module-level channel object — safe to import from mode channels.py
# because all IoC-dependent work is deferred to the on_bootstrap callback.
reachy_mini_chan = PyChannel(
    name="reachy_mini",
    description="reachy mini root channel",
    blocking=True,
)
reachy_mini_chan.on_bootstrap(_bootstrap_reachy_mini)
