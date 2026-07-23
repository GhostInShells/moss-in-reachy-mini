"""视觉感知层的抽象接口。

``BasePerceiver`` 定义 state/component 依赖的契约,真实实现(``Perceiver``)与
视觉关闭时的空实现(``NullPerceiver``)都继承它,确保两者接口一致、可互换。
"""

from abc import ABC, abstractmethod
from typing import List, Optional

from vision.models import Perception, VisualTrack, VisualTrackEvent
from vision.presence_detector import PresenceEvent


class BasePerceiver(ABC):
    """视觉感知接口。"""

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
