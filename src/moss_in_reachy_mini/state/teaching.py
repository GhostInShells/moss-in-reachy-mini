import logging

from ghoshell_common.contracts import LoggerItf
from reachy_mini import ReachyMini

from moss_in_reachy_mini.state.abcd import BaseAgentHook


class TeachingState(BaseAgentHook):

    NAME = "teaching"

    def __init__(
        self,
        mini: ReachyMini,
        head_reset_fn=None,
        logger: LoggerItf = None,
    ):
        super().__init__()
        self.mini = mini
        self.logger = logger or logging.getLogger("TeachingState")
        self._head_reset = head_reset_fn

        self._time_to_boring = 60 * 5  # 5分钟

    async def on_self_enter(self):
        self.mini.enable_motors()
        if self._head_reset:
            await self._head_reset()

    async def on_self_exit(self):
        if self._head_reset:
            await self._head_reset()

    async def _run_idle_move(self):
        pass

    async def start_idle_move(self):
        await super().start_idle_move()

    async def cancel_idle_move(self):
        await super().cancel_idle_move()
