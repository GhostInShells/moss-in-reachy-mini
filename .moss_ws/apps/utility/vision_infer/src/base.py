from abc import ABC, abstractmethod
from typing import Optional

from numpy.typing import NDArray
import numpy as np


class FaceMatcher(ABC):
    """面孔匹配抽象：embedding → face_id。"""

    @abstractmethod
    def match(self, embedding: NDArray[np.float32]) -> Optional[str]:
        ...
