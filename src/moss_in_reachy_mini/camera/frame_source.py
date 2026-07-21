import logging

from ghoshell_common.contracts import LoggerItf
from numpy.typing import NDArray
from reachy_mini import ReachyMini

class ReachyFrameSource:
    """ReachyMini SDK → FrameSource 协议适配器。唯一 import ReachyMini 做帧采集的代码。"""

    def __init__(self, mini: ReachyMini, logger: LoggerItf | None = None):
        self._mini = mini
        self._logger = logger or logging.getLogger(__name__)

    def get_frame(self) -> NDArray:
        return self._mini.media.get_frame()

    def close(self) -> None:
        pass
