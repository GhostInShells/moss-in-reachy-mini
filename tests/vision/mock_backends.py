from typing import List

import numpy as np
from numpy.typing import NDArray

from framework.vision.face_backend import FaceDetectionResult


class MockFaceBackend:
    def __init__(
        self,
        detections: List[FaceDetectionResult] | None = None,
        *,
        embedding_dim: int = 512,
    ):
        self.detections = detections or []
        self.embedding_dim = embedding_dim
        self.prepare_async_called = False
        self.close_called = False
        self.extract_calls: List[NDArray[np.uint8]] = []

    def prepare_async(self) -> None:
        self.prepare_async_called = True

    def detect_faces(self, frame_bgr: NDArray[np.uint8]) -> List[FaceDetectionResult]:
        return list(self.detections)

    def extract_embedding(self, face_img_rgb: NDArray[np.uint8]) -> NDArray[np.float32] | None:
        self.extract_calls.append(face_img_rgb)
        return np.random.randn(self.embedding_dim).astype(np.float32)

    def close(self) -> None:
        self.close_called = True


class MockGestureBackend:
    def __init__(self, should_detect: bool = False):
        self.should_detect = should_detect
        self.prepare_async_called = False
        self.close_called = False
        self.detect_calls: List[NDArray[np.uint8]] = []

    def prepare_async(self) -> None:
        self.prepare_async_called = True

    def detect(self, frame_bgr: NDArray[np.uint8]) -> bool:
        self.detect_calls.append(frame_bgr)
        return self.should_detect

    def close(self) -> None:
        self.close_called = True
