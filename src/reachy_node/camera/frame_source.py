import logging

from ghoshell_common.contracts import LoggerItf
from numpy.typing import NDArray
from reachy_mini import ReachyMini

class ReachyFrameSource:
    """Adapter from the ReachyMini SDK to the FrameSource protocol.

    This is the only code that imports ReachyMini to capture frames.
    """

    def __init__(self, mini: ReachyMini, logger: LoggerItf | None = None):
        self._mini = mini
        self._logger = logger or logging.getLogger(__name__)

    def get_frame(self) -> NDArray:
        return self._mini.media.get_frame()

    def close(self) -> None:
        pass
