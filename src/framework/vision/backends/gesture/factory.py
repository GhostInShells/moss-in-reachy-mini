"""手势 backend 工厂:把「选哪个 backend」的判断从 channel.py 收敛到一处。

通过环境变量 ``MOSS_GESTURE_BACKEND`` 选择实现:
- 默认 ``mediapipe``:MediaPipe Gesture Recognizer(Mac 阶段,7 静态手型,零训练)。
- ``yolo``:HaGRIDv2 YOLOv10n 检测(纯 onnxruntime,ARM/BPU 友好,开发板用)。

新增 backend 只需在 ``_GESTURE_BACKEND_BUILDERS`` 注册一个 builder,无需改 channel.py。
"""

import logging
import os
from collections.abc import Callable

from framework.vision.backends.gesture.mediapipe_gesture_backend import MediaPipeGestureBackend
from framework.vision.backends.gesture.yolo_gesture_backend import YoloGestureBackend
from framework.vision.gesture_backend import GestureBackend

_ENV_VAR = "MOSS_GESTURE_BACKEND"
_DEFAULT_KIND = "mediapipe"

# builder 签名:(model_dir, logger) -> backend 实例
_Builder = Callable[[str, logging.Logger], GestureBackend]


def _build_mediapipe(model_dir: str, logger: logging.Logger) -> GestureBackend:
    return MediaPipeGestureBackend(logger=logger)


def _build_yolo(model_dir: str, logger: logging.Logger) -> GestureBackend:
    return YoloGestureBackend(model_dir=model_dir, logger=logger)


_GESTURE_BACKEND_BUILDERS: dict[str, _Builder] = {
    "mediapipe": _build_mediapipe,
    "yolo": _build_yolo,
}


def resolve_gesture_backend_kind() -> str:
    """读取 ``MOSS_GESTURE_BACKEND``(小写、去空白),缺省返回 ``mediapipe``。"""
    return os.environ.get(_ENV_VAR, _DEFAULT_KIND).strip().lower() or _DEFAULT_KIND


def create_gesture_backend(
    *,
    model_dir: str,
    kind: str | None = None,
    logger: logging.Logger | None = None,
) -> GestureBackend:
    """构造手势 backend。

    ``kind`` 为 None 时读环境变量;未知 kind 记 warning 并回退到默认 ``mediapipe``。
    """
    logger = logger or logging.getLogger("gesture_backend_factory")
    kind = kind or resolve_gesture_backend_kind()

    builder = _GESTURE_BACKEND_BUILDERS.get(kind)
    if builder is None:
        logger.warning(
            "Unknown %s=%r — falling back to %s", _ENV_VAR, kind, _DEFAULT_KIND
        )
        kind = _DEFAULT_KIND
        builder = _GESTURE_BACKEND_BUILDERS[_DEFAULT_KIND]

    backend = builder(model_dir, logger)
    logger.info("Gesture backend: %s", kind)
    return backend
