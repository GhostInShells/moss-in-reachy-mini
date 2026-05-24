import asyncio
import logging
import time

from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.core.concepts.channel import ChannelCtx
from reachy_mini import ReachyMini

from moss_in_reachy_mini.state.abcd import BaseReachyState


class TeachingState(BaseReachyState):
    NAME = "teaching"
    DESCRIPTION = "示教状态：电机使能，头部复位，用于手动示教机器人动作。"

    def __init__(
        self,
        mini: ReachyMini,
        head_reset_fn=None,
        logger: LoggerItf = None,
    ):
        self._mini = mini
        self.logger = logger or logging.getLogger("TeachingState")
        self._head_reset = head_reset_fn

    async def on_startup(self):
        self._mini.enable_motors()
        if self._head_reset:
            await self._head_reset()

    async def on_close(self):
        if self._head_reset:
            await self._head_reset()

    async def on_idle(self):
        try:
            start = time.time()
            while time.time() - start < 300:
                await asyncio.sleep(0.1)
            runtime = ChannelCtx.runtime()
            if runtime is not None:
                await runtime.switch_state("boring")
        except asyncio.CancelledError:
            pass
