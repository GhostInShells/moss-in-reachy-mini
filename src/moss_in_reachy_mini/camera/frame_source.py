import logging

from ghoshell_common.contracts import LoggerItf
from ghoshell_container import IoCContainer, Provider
from numpy.typing import NDArray
from reachy_mini import ReachyMini

from framework.vision.frame_source import FrameSource  # noqa: F401 — re-export


class ReachyFrameSource:
    """ReachyMini SDK → FrameSource 协议适配器。唯一 import ReachyMini 做帧采集的代码。"""

    def __init__(self, mini: ReachyMini, logger: LoggerItf | None = None):
        self._mini = mini
        self._logger = logger or logging.getLogger(__name__)

    def get_frame(self) -> NDArray:
        # 只在 camera 已初始化时才调 SDK，避免无摄像头时反复 warning 刷屏
        if getattr(self._mini.media, "camera", None) is None:
            return None
        return self._mini.media.get_frame()

    def close(self) -> None:
        pass


class ReachyMiniFrameSourceProvider(Provider[FrameSource]):

    def singleton(self) -> bool:
        return True

    def factory(self, con: IoCContainer) -> FrameSource:
        mini = con.force_fetch(ReachyMini)
        logger = con.force_fetch(LoggerItf)
        return ReachyFrameSource(mini, logger=logger)
