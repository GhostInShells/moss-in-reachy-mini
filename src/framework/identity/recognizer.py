"""识别手段统一协议。新增模态(人脸/声纹/…)只需实现它。"""

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
from numpy.typing import NDArray


class Recognizer(ABC):
    """把生物信号映射到 person_id 的识别器。

    ``sample`` 是该模态的特征向量(embedding)。所有 Recognizer 共享同一个
    person_id 命名空间——人脸认出 ``chen_a3f8``、声纹也认出 ``chen_a3f8``,
    指向同一个人。认知层不关心对方是靠脸还是靠声音认出的。
    """

    modality: str  # "face" | "voice" | ...

    @abstractmethod
    def enroll(self, person_id: str, sample: NDArray[np.float32]) -> None:
        """把一个样本录入到某 person_id(同人做增量平均,不存多条)。"""
        ...

    @abstractmethod
    def match(self, sample: NDArray[np.float32]) -> Optional[str]:
        """识别:命中返回 person_id,否则 None。"""
        ...

    def merge(self, loser_person_id: str, winner_person_id: str) -> None:
        """把 loser 的样本并入 winner(撞名合并用)。

        默认无操作:不存可合并样本的模态可以不实现。存样本的模态(人脸/声纹)
        应重写——把 loser 的特征折进 winner、并让 loser 不再被识别命中。
        """
        return None
