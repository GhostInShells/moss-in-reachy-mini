"""Null implementation used when vision is disabled (Null Object)."""

from typing import List, Optional

from reachy_node.vision.base import BasePerceiver
from reachy_node.vision.models import Perception, VisualTrack, VisualTrackEvent


class NullPerceiver(BasePerceiver):
    """Null visual perception: no threads, no frame capture, never any perception result or event."""

    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None

    def get_latest(self) -> Optional[Perception]:
        return None

    def get_tracks(self) -> List[VisualTrack]:
        return []

    def drain_track_events(self) -> List[VisualTrackEvent]:
        return []
