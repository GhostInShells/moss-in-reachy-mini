from dataclasses import dataclass
from typing import List, Protocol

import numpy as np
from numpy.typing import NDArray


@dataclass
class FaceDetectionResult:
    bbox: NDArray[np.float32]
    center_norm: NDArray[np.float32]
    embedding: NDArray[np.float32]
    confidence: float


class FaceBackend(Protocol):
    def detect_faces(self, frame_bgr: NDArray[np.uint8]) -> List[FaceDetectionResult]: ...
    def extract_embedding(self, face_img_rgb: NDArray[np.uint8]) -> NDArray[np.float32] | None: ...
    def prepare_async(self) -> None: ...
    def close(self) -> None: ...
