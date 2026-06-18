from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class GestureBackend(Protocol):
    def detect(self, frame_bgr: NDArray[np.uint8]) -> bool: ...
    def prepare_async(self) -> None: ...
    def close(self) -> None: ...
