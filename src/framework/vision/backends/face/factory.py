"""人脸 backend 工厂:把「选哪个 backend」的判断从 channel.py 收敛到一处。

通过环境变量 ``MOSS_FACE_BACKEND`` 选择实现(默认 ``yolo_mobileface``:YOLOv5-face +
MobileFaceNet 链路,纯 onnxruntime,为板上 BPU 部署铺路;设 ``insightface`` 走
SCRFD + ArcFace)。

每个 backend 绑定**独立的 known_faces 文件**:不同维度(512d / 128d)互不污染,
切 backend 即切库。新增 backend 只需在 ``_FACE_BACKEND_BUILDERS`` 注册一个 builder,
无需改 channel.py 或在任何地方写 if/else。
"""

import logging
import os
from typing import Callable, Dict, Tuple

from framework.vision.backends.face.insightface_backend import InsightFaceBackend
from framework.vision.backends.face.yolo_mobileface_backend import YoloMobileFaceBackend
from framework.vision.face_backend import FaceBackend

_ENV_VAR = "MOSS_FACE_BACKEND"
_DEFAULT_KIND = "yolo_mobileface"

# builder 签名:(model_dir, logger) -> (backend 实例, known_faces 文件名)
_Builder = Callable[[str, logging.Logger], Tuple[FaceBackend, str]]


def _build_insightface(model_dir: str, logger: logging.Logger) -> Tuple[FaceBackend, str]:
    backend = InsightFaceBackend(
        model_name="buffalo_m",
        det_thresh=0.5,
        det_size=(480, 480),
        model_root=model_dir,
        logger=logger,
    )
    return backend, "known_faces.json"


def _build_yolo_mobileface(model_dir: str, logger: logging.Logger) -> Tuple[FaceBackend, str]:
    backend = YoloMobileFaceBackend(model_dir=model_dir, logger=logger)
    return backend, "known_faces_yolo_mobileface.json"


_FACE_BACKEND_BUILDERS: Dict[str, _Builder] = {
    "insightface": _build_insightface,
    "yolo_mobileface": _build_yolo_mobileface,
}


def resolve_face_backend_kind() -> str:
    """读取 ``MOSS_FACE_BACKEND``(小写、去空白),缺省返回 ``yolo_mobileface``。"""
    return os.environ.get(_ENV_VAR, _DEFAULT_KIND).strip().lower() or _DEFAULT_KIND


def create_face_backend(
    *,
    model_dir: str,
    kind: str | None = None,
    logger: logging.Logger | None = None,
) -> Tuple[FaceBackend, str]:
    """构造人脸 backend。

    返回 ``(backend, known_faces_filename)``。``kind`` 为 None 时读环境变量;
    未知 kind 记 warning 并回退到默认 ``yolo_mobileface``(行为可预期、不抛异常)。
    """
    logger = logger or logging.getLogger("face_backend_factory")
    kind = kind or resolve_face_backend_kind()

    builder = _FACE_BACKEND_BUILDERS.get(kind)
    if builder is None:
        logger.warning(
            "Unknown %s=%r — falling back to %s", _ENV_VAR, kind, _DEFAULT_KIND
        )
        kind = _DEFAULT_KIND
        builder = _FACE_BACKEND_BUILDERS[_DEFAULT_KIND]

    backend, known_faces_filename = builder(model_dir, logger)
    logger.info("Face backend: %s (known_faces=%s)", kind, known_faces_filename)
    return backend, known_faces_filename
