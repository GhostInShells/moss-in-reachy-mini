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
from ghoshell_moss.contracts.workspace import Workspace
from ghoshell_moss.core.blueprint.matrix import Matrix
from PIL import Image
from reachy_mini import ReachyMini

from moss_in_reachy_mini.audio.file_player import ReachyMiniAudioFilePlayer
from moss_in_reachy_mini.audio.mixer import AudioMixer
from moss_in_reachy_mini.components.antennas import Antennas
from moss_in_reachy_mini.components.body import Body
from moss_in_reachy_mini.components.head import Head
from moss_in_reachy_mini.components.head_tracker import HeadTracker
from moss_in_reachy_mini.components.music import Music
from moss_in_reachy_mini.components.sound import Sound
from moss_in_reachy_mini.components.vision import Vision
from moss_in_reachy_mini.face_enrollment import FaceEnrollmentService
from moss_in_reachy_mini.moss import MossInReachyMini
from moss_in_reachy_mini.state.asleep import AsleepState
from moss_in_reachy_mini.state.boring import BoringState
from moss_in_reachy_mini.state.face_enrollment import FaceEnrollmentState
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
    mini = container.force_fetch(ReachyMini)
    mode_name = container.force_fetch(Matrix).mode_name

    # -- vision pipeline (optional) --
    face_perceiver = None
    head_tracker = None
    face_recognizer = None
    if _vision_models_enabled():
        try:
            from framework.vision.backends.face import create_face_backend
            from framework.vision.backends.gesture import create_gesture_backend
            from framework.vision.frame_source import FrameSource
            from framework.vision.perceiver import Perceiver
            from framework.vision.recognizer import FaceRecognizer

            frame_source = container.force_fetch(FrameSource)

            # -- face backend selection (env: MOSS_FACE_BACKEND) --
            # 判断逻辑收敛在工厂里;这里只拿结果,backend 与对应 known_faces 文件配套返回。
            face_backend, known_faces_filename = create_face_backend(
                model_dir=ws.assets().sub_storage("vision_models").abspath(),
                logger=log,
            )
            face_recognizer = FaceRecognizer(
                known_faces_storage=ws.configs().sub_storage("face_recognizer"),
                known_faces_filename=known_faces_filename,
            )
            gesture_backend = create_gesture_backend(
                model_dir=ws.assets().sub_storage("vision_models").abspath(),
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
    mixer = container.force_fetch(AudioMixer)
    player = ReachyMiniAudioFilePlayer(mini, mixer=mixer, logger=log)

    # -- sound --
    sound_storage = ws.assets().sub_storage("audio")
    sound = Sound(mini, player, mixer, sound_storage)

    # -- music --
    music_cache_dir = ws.runtime().sub_storage("music_cache").abspath()
    try:
        from framework.macro.repository import MacroRepository
        macro_repo = container.force_fetch(MacroRepository)
    except Exception:
        macro_repo = None
        log.warning("ReachyMini music: MacroRepository unavailable, CTML preview disabled")
    music = Music(sound, mini, music_cache_dir, logger=log, macro_repo=macro_repo)

    # -- states --
    waken = WakenState(mini, head_tracker, face_perceiver, body, head, antennas, music=music, logger=log)
    boring = BoringState(mini, face_perceiver, logger=log)
    asleep = AsleepState(mini, face_perceiver, logger=log)

    # -- face enrollment --
    face_enrollment_state = None
    if face_perceiver is not None and face_recognizer is not None:
        face_storage = ws.runtime().sub_storage("vision").sub_storage("faces")
        face_enrollment_service = FaceEnrollmentService(
            perceiver=face_perceiver,
            face_recognizer=face_recognizer,
            storage=face_storage,
            logger=log,
        )
        container.bind(FaceEnrollmentService, face_enrollment_service)
        face_enrollment_state = FaceEnrollmentState(face_enrollment_service, logger=log)

    # -- vision --
    vision = None
    try:
        appearance_img = Image.open(io.BytesIO(ws.assets().get("appearance.png")))
        vision_storage = ws.runtime().sub_storage("vision")
        vision = Vision(face_perceiver, vision_storage, appearance_img, logger=log)
    except Exception as e:
        log.warning("ReachyMini vision component unavailable: %s", e)

    # -- video recorder (optional, disabled in live_stream to avoid ffmpeg/douyin conflict) --
    video_recorder = None
    if mode_name != "live_stream":
        try:
            from moss_in_reachy_mini.video.recorder_worker import VideoRecorderWorker

            recorder_worker = container.force_fetch(VideoRecorderWorker)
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
        face_enrollment=face_enrollment_state,
        sound=sound,
        vision=vision,
        music=music,
        video_recorder=video_recorder,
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
