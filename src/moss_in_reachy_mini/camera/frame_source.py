from numpy.typing import NDArray

from framework.vision.frame_source import FrameSource  # noqa: F401 — re-export


class ReachyFrameSource:
    """ReachyMini SDK → FrameSource 协议适配器。唯一 import ReachyMini 做帧采集的代码。"""

    def __init__(self, mini):
        self._mini = mini

    def get_frame(self) -> NDArray:
        return self._mini.media.get_frame()

    def close(self) -> None:
        pass
