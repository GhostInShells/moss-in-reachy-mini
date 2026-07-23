from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class HandGesture:
    """一只手的手势检测结果。

    ``bbox`` 是原图像素坐标 ``[x1, y1, x2, y2]``——与 ``Position.bbox`` 同一坐标系，
    供上层把手归属到人脸 track。backend 只做「这一帧有哪些手、什么形状、在哪」的纯
    感知，不含防抖/身份/策略(那些在 Perceiver 及以上)。
    """

    name: str  # 对外统一手型名(小写，如 "open_palm")
    bbox: NDArray[np.float32]
    score: float


class GestureBackend(ABC):
    """静态手型识别 backend 抽象基类。

    各实现(``MediaPipeGestureBackend`` / ``YoloGestureBackend``)继承本类,
    保证接口一致、可在 ``channel.py`` 通过 ``MOSS_GESTURE_BACKEND`` 互换。
    """

    @abstractmethod
    def detect(self, frame_bgr: NDArray[np.uint8]) -> list[HandGesture]:
        """识别一帧里所有手型。返回每只手的 ``HandGesture`` 列表(可为空)。

        无状态、每帧独立:不做跨帧确认/冷却,也不关心是谁的手——防抖与身份关联
        由 Perceiver 承担。分数低于阈值/无已知手型的手不返回。
        """
        ...

    @abstractmethod
    def prepare_async(self) -> None:
        ...

    @abstractmethod
    def close(self) -> None:
        ...
