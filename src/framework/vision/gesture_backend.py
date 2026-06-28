from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray


class GestureBackend(ABC):
    """静态手型识别 backend 抽象基类。

    各实现(``MediaPipeGestureBackend`` / ``YoloGestureBackend``)继承本类,
    保证接口一致、可在 ``channel.py`` 通过 ``MOSS_GESTURE_BACKEND`` 互换。
    """

    @abstractmethod
    def detect(self, frame_bgr: NDArray[np.uint8]) -> str | None:
        """识别一帧手型。返回手型名(小写,如 "open_palm")或 None(无手型/未确认/冷却中)。"""
        ...

    @abstractmethod
    def prepare_async(self) -> None:
        ...

    @abstractmethod
    def close(self) -> None:
        ...
