import logging
from typing import List, Tuple

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from insightface.data import image as insight_image
from numpy.typing import NDArray

from framework.vision.face_backend import FaceBackend, FaceDetectionResult


class InsightFaceBackend(FaceBackend):
    """InsightFace-based face detection and embedding extraction."""

    def __init__(
        self,
        *,
        model_name: str = "buffalo_m",
        det_thresh: float = 0.5,
        det_size: Tuple[int, int] = (480, 480),
        providers: List[str] | None = None,
        model_root: str | None = None,
        logger: logging.Logger | None = None,
    ):
        self._logger = logger or logging.getLogger("InsightFaceBackend")
        self._model_name = model_name
        self._det_thresh = det_thresh
        self._det_size = det_size
        self._providers = providers or ['CoreMLExecutionProvider', 'CPUExecutionProvider']
        # InsightFace 在 {model_root}/models/{model_name} 下找权重。None 时回落到
        # 它自带的默认根(~/.insightface),保持向后兼容。
        self._model_root = model_root
        self._app: FaceAnalysis | None = None

    def _ensure_loaded(self) -> None:
        if self._app is not None:
            return
        kwargs = {"name": self._model_name, "providers": self._providers}
        if self._model_root is not None:
            kwargs["root"] = self._model_root
        self._app = FaceAnalysis(**kwargs)
        self._app.prepare(ctx_id=-1, det_thresh=self._det_thresh, det_size=self._det_size)
        self._logger.info("InsightFace model '%s' loaded", self._model_name)

    def detect_faces(self, frame_bgr: NDArray[np.uint8]) -> List[FaceDetectionResult]:
        self._ensure_loaded()
        faces = self._app.get(frame_bgr)
        insight_image.ImageCache.data.clear()

        h, w = frame_bgr.shape[:2]
        results: List[FaceDetectionResult] = []
        for face in faces:
            center_x = (face.bbox[0] + face.bbox[2]) / 2.0
            center_y = (face.bbox[1] + face.bbox[3]) / 2.0
            norm_x = (center_x / w) * 2.0 - 1.0
            norm_y = (center_y / h) * 2.0 - 1.0
            results.append(FaceDetectionResult(
                bbox=face.bbox.astype(np.float32),
                center_norm=np.array([norm_x, norm_y], dtype=np.float32),
                embedding=face.normed_embedding.astype(np.float32),
                confidence=face.det_confidence,
            ))
        return results

    def extract_embedding(self, face_img_rgb: NDArray[np.uint8]) -> NDArray[np.float32] | None:
        self._ensure_loaded()
        bgr_img = cv2.cvtColor(face_img_rgb, cv2.COLOR_RGB2BGR)
        faces = self._app.get(bgr_img)
        insight_image.ImageCache.data.clear()
        if len(faces) > 0:
            return faces[0].normed_embedding.astype(np.float32)
        return None

    def prepare_async(self) -> None:
        self._ensure_loaded()

    def close(self) -> None:
        self._app = None
