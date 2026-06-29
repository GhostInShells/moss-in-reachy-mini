"""视觉感知层的抽象接口。

``BaseFaceRecognizer`` / ``BasePerceiver`` 定义 state/component 依赖的契约,
真实实现(``FaceRecognizer`` / ``Perceiver``)与视觉关闭时的空实现
(``NullFaceRecognizer`` / ``NullPerceiver``)都继承它,确保两者接口一致、可互换。
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from framework.vision.models import Perception, VisualTrack, VisualTrackEvent
from framework.vision.presence_detector import PresenceEvent


class BaseFaceRecognizer(ABC):
    """已知人脸库接口。"""

    @abstractmethod
    def match(self, embedding: NDArray[np.float32]) -> Tuple[Optional[str], float]:
        ...

    @abstractmethod
    def add(
        self,
        name: str,
        embedding: NDArray[np.float32],
        metadata: Optional[Dict[str, Any]] = None,
        save: bool = True,
    ) -> None:
        ...

    @abstractmethod
    def remove(self, name: str, save: bool = True) -> bool:
        ...

    @abstractmethod
    def rename(self, old_name: str, new_name: str, save: bool = True) -> bool:
        ...

    @abstractmethod
    def get_names(self) -> List[str]:
        ...


class BasePerceiver(ABC):
    """视觉感知接口。``recognizer`` 由实现在 ``__init__`` 中赋值。"""

    recognizer: BaseFaceRecognizer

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
