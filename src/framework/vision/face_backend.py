from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List

import numpy as np
from numpy.typing import NDArray


@dataclass
class FaceDetectionResult:
    bbox: NDArray[np.float32]
    center_norm: NDArray[np.float32]
    embedding: NDArray[np.float32]
    confidence: float


class FaceBackend(ABC):
    """人脸检测+识别 backend 抽象基类。

    各实现(``InsightFaceBackend`` / ``YoloMobileFaceBackend``)继承本类,
    保证接口一致、可在 ``channel.py`` 通过 ``MOSS_FACE_BACKEND`` 互换。
    """

    @abstractmethod
    def detect_faces(self, frame_bgr: NDArray[np.uint8]) -> List[FaceDetectionResult]:
        ...

    @abstractmethod
    def extract_embedding(self, face_img_rgb: NDArray[np.uint8]) -> NDArray[np.float32] | None:
        ...

    @abstractmethod
    def prepare_async(self) -> None:
        ...

    @abstractmethod
    def close(self) -> None:
        ...

