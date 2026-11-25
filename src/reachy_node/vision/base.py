"""Abstract interface for the visual perception layer.

``BasePerceiver`` defines the contract that state/components depend on. Both the
real implementation (``Perceiver``) and the null implementation used when vision is
disabled (``NullPerceiver``) inherit from it, keeping the two interfaces identical
and interchangeable.
"""

from abc import ABC, abstractmethod
from typing import List, Optional

from reachy_node.vision.models import Perception, VisualTrack, VisualTrackEvent


class BasePerceiver(ABC):
    """Visual perception interface."""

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
    def get_tracks(self) -> List[VisualTrack]:
        ...

    @abstractmethod
    def drain_track_events(self) -> List[VisualTrackEvent]:
        ...
