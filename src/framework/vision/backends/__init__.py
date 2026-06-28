"""视觉 backend 包。按 face / gesture 两类分子包组织。

- ``backends.face``:人脸检测+识别 backend(InsightFace / YOLOv5-face+MobileFaceNet)
  与工厂 ``create_face_backend``。
- ``backends.gesture``:手势 backend(MediaPipe)。

本模块保留扁平再导出,兼容历史 ``from framework.vision.backends import XxxBackend`` 写法
(train_face.py / gesture_cli.py / compare_face_backends.py 等无需改动)。
"""

from framework.vision.backends.face import (
    InsightFaceBackend,
    YoloMobileFaceBackend,
    create_face_backend,
    resolve_face_backend_kind,
)
from framework.vision.backends.gesture import MediaPipeGestureBackend, YoloGestureBackend

__all__ = [
    "InsightFaceBackend",
    "YoloMobileFaceBackend",
    "MediaPipeGestureBackend",
    "YoloGestureBackend",
    "create_face_backend",
    "resolve_face_backend_kind",
]
