"""Face enrollment 依赖契约。

定义 FaceEnrollmentService 所需的最小接口，而非依赖具体类。
高层模块定义契约，低层模块（FacePerceiver、FaceRecognizer）恰好实现。
"""

from typing import Optional, Protocol

import numpy as np
from numpy.typing import NDArray

from framework.vision.models import Perception


class FaceDetector(Protocol):
    """人脸检测能力——FaceEnrollmentService 所需的 FacePerceiver 子集。

    FacePerceiver 自动满足此协议，无需显式继承。
    """

    def get_latest(self) -> Perception | None:
        """获取最新感知快照（含图像和人脸位置）。"""
        ...

    def extract_embedding(self, face_img: NDArray[np.uint8]) -> Optional[NDArray[np.float32]]:
        """从裁剪后的人脸图像（RGB）提取特征向量。"""
        ...


class FaceStore(Protocol):
    """人脸库写入能力——FaceEnrollmentService 所需的 FaceRecognizer 子集。

    FaceRecognizer 自动满足此协议，无需显式继承。
    """

    def add(self, name: str, embedding: NDArray[np.float32], save: bool = True) -> None:
        """添加或更新一个人脸的特征向量。"""
        ...

    def save(self) -> None:
        """持久化人脸库到 storage。"""
        ...
