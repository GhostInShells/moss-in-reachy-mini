import asyncio
import logging
import time

from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.core.concepts.channel import ChannelCtx
from reachy_mini import ReachyMini

from moss_in_reachy_mini.state.abcd import BaseReachyState


class BoringState(BaseReachyState):
    NAME = "boring"
    DESCRIPTION = "无聊状态：电机保持使能，等待用户交互，长时间无交互将自动进入休眠。"

    def __init__(self, mini: ReachyMini, logger: LoggerItf = None):
        self._mini = mini
        self.logger = logger or logging.getLogger("BoringState")

    async def on_startup(self):
        self._mini.enable_motors()

    async def on_close(self):
        pass

    async def on_idle(self):
        try:
            start = time.time()
            while time.time() - start < 30:
                await asyncio.sleep(0.1)
            runtime = ChannelCtx.runtime()
            if runtime is not None:
                await runtime.switch_state("asleep")
        except asyncio.CancelledError:
            pass
