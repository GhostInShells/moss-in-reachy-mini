"""VisionEngine：加载 ONNX 模型 + 人脸检测/embedding + 手势识别 + gallery 匹配。

所有 ML 模型在本进程内全局加载一次，通过 HTTP 对外提供推理服务。
"""

import json
import logging
from typing import Optional

import cv2
import numpy as np
from numpy.typing import NDArray

from ghoshell_moss.contracts.cache import Cache

from backends.face.factory import create_face_backend
from backends.gesture.factory import create_gesture_backend
from face_backend import FaceBackend
from gallery.anonymous_face_matcher import AnonymousFaceMatcher
from gesture_backend import GestureBackend

_BINDINGS_CACHE_KEY = "identity/face_bindings"


class VisionEngine:
    """视觉推理引擎。封装 backends + gallery，对外提供 detect()。"""

    def __init__(
        self,
        *,
        model_dir: str,
        storage_dir: str,
        logger: logging.Logger,
        face_backend_kind: Optional[str] = None,
        gesture_backend_kind: Optional[str] = None,
        cache: Optional[Cache] = None,
    ):
        self._logger = logger
        self._face_backend: FaceBackend
        self._gesture_backend: GestureBackend
        self._gallery: AnonymousFaceMatcher
        self._cache = cache
        self._bound_bindings: set[str] = set()  # 已同步到 gallery 的 face_id 集合

        fb, known_faces_filename = create_face_backend(
            model_dir=model_dir, kind=face_backend_kind, logger=logger,
        )
        self._face_backend = fb
        self._gesture_backend = create_gesture_backend(
            model_dir=model_dir, kind=gesture_backend_kind, logger=logger,
        )
        self._gallery = AnonymousFaceMatcher(
            storage_dir=storage_dir,
            backend_filename=known_faces_filename,
            logger=logger,
        )

    async def prepare(self) -> None:
        """异步初始化模型（下载权重 + 加载 ONNX）。"""
        self._face_backend.prepare_async()
        self._gesture_backend.prepare_async()
        self._logger.info("VisionEngine ready")

    def _sync_bindings(self) -> None:
        """从 Cache 同步 Ghost 侧的 face binding 到本地 gallery 的 bound 池。"""
        if self._cache is None:
            return
        try:
            raw = self._cache.get(_BINDINGS_CACHE_KEY)
            if raw is None:
                return
            data = json.loads(raw)
            for face_id in data:
                if face_id not in self._bound_bindings:
                    self._gallery.bind(face_id)
                    self._bound_bindings.add(face_id)
        except Exception:
            self._logger.debug("Failed to sync bindings from cache")

    async def detect(
        self, jpeg_bytes: bytes, *, detect_face: bool = True, detect_gesture: bool = True,
    ) -> dict:
        """处理一帧 JPEG，返回 JSON-serializable 结果。

        返回格式:
          {
            "faces": [{"face_id": str, "bound": bool, "bbox": [x1,y1,x2,y2]}, ...],
            "gesture": [{"name": str, "bbox": [x1,y1,x2,y2], "score": float}],
            "ts": float
          }
        """
        import time
        ts = time.time()

        # 解码 JPEG → BGR
        frame_bgr = cv2.imdecode(
            np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR
        )
        if frame_bgr is None:
            self._logger.warning("Failed to decode JPEG frame")
            return {"faces": [], "gesture": [], "ts": ts}

        # 同步 Ghost 绑定到本进程 gallery
        self._sync_bindings()

        # 人脸检测 + gallery 匹配
        faces: list[dict] = []
        if detect_face:
            try:
                frame_h, frame_w = frame_bgr.shape[:2]
                detections = self._face_backend.detect_faces(frame_bgr)
                for det in detections:
                    x1, y1, x2, y2 = det.bbox.astype(float).tolist()
                    face_w = x2 - x1
                    face_id = self._gallery.match(
                        det.embedding, face_w=face_w, frame_w=float(frame_w),
                    )
                    faces.append({
                        "face_id": face_id,
                        "bound": face_id in self._gallery._bound,
                        "bbox": [x1, y1, x2, y2],
                    })
            except Exception:
                self._logger.exception("Face detection failed")

        # 手势识别
        gesture: list[dict] = []
        if detect_gesture:
            try:
                gestures = self._gesture_backend.detect(frame_bgr)
                for g in gestures:
                    gesture.append({
                        "name": g.name,
                        "bbox": g.bbox.astype(float).tolist(),
                        "score": g.score,
                    })
            except Exception:
                self._logger.exception("Gesture detection failed")

        return {"faces": faces, "gesture": gesture, "ts": ts}

    def close(self) -> None:
        self._gallery.flush()
        self._face_backend.close()
        self._gesture_backend.close()
