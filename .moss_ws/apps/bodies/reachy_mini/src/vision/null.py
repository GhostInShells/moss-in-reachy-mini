"""视觉关闭时的空实现(Null Object)。"""

from typing import List, Optional

from vision.base import BasePerceiver
from vision.models import Perception, VisualTrack, VisualTrackEvent
from vision.presence_detector import PresenceEvent


class NullPerceiver(BasePerceiver):
    """空视觉感知:不开线程、不取帧,永远没有感知结果与事件。"""

    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None

    def get_latest(self) -> Optional[Perception]:
        return None

    def drain_events(self) -> List[PresenceEvent]:
        return []

    def get_tracks(self) -> List[VisualTrack]:
        return []

    def drain_track_events(self) -> List[VisualTrackEvent]:
        return []

    def enter_motion(self) -> None:
        return None

    def exit_motion(self) -> None:
        return None
