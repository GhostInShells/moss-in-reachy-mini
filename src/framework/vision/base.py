"""视觉感知层的抽象接口。

``BasePerceiver`` 定义 state/component 依赖的契约,真实实现(``Perceiver``)与
视觉关闭时的空实现(``NullPerceiver``)都继承它,确保两者接口一致、可互换。
识别层契约统一为 ``framework.identity.Recognizer``。
"""

from abc import ABC, abstractmethod
from typing import List, Optional

import numpy as np
from numpy.typing import NDArray

from framework.identity import Recognizer
from framework.vision.models import Perception, VisualTrack, VisualTrackEvent
from framework.vision.presence_detector import PresenceEvent


class BasePerceiver(ABC):
    """视觉感知接口。``recognizer`` 由实现在 ``__init__`` 中赋值。"""

    recognizer: Recognizer

    @abstractmethod
    def start(self) -> None:
        ...

    @abstractmethod
    def stop(self) -> None:
        ...

    @abstractmethod
    def get_latest(self) -> Optional[Perception]:
        ...

    @abstractmethod
    def drain_events(self) -> List[PresenceEvent]:
        ...

    @abstractmethod
    def get_tracks(self) -> List[VisualTrack]:
        ...

    @abstractmethod
    def drain_track_events(self) -> List[VisualTrackEvent]:
        ...

    @abstractmethod
    def enter_motion(self) -> None:
        ...

    @abstractmethod
    def exit_motion(self) -> None:
        ...

    @abstractmethod
    def extract_embedding(self, face_img: NDArray[np.uint8]) -> Optional[NDArray[np.float32]]:
        ...
