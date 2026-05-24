import logging
from collections.abc import Callable
from typing import Awaitable

from ghoshell_common.contracts import LoggerItf
from reachy_mini import ReachyMini

from moss_in_reachy_mini.state.abcd import BaseAgentHook

# SwitchState callback type
SwitchStateFn = Callable[[str, bool], Awaitable[None]]
# Emotion callback type
EmotionFn = Callable[[str], Awaitable[None]]


class BoringState(BaseAgentHook):

    NAME = "boring"

    def __init__(
        self,
        mini: ReachyMini,
        switch_state: SwitchStateFn,
        emotion: EmotionFn,
        logger: LoggerItf = None,
    ):
        super().__init__()
        self.mini = mini
        self._switch_state = switch_state
        self._emotion = emotion
        self.logger = logger or logging.getLogger("BoringState")

        self._time_to_sleep = 30  # 30秒

    async def on_self_enter(self):
        self.mini.enable_motors()
        await self.start_idle_move()

    async def on_self_exit(self):
        pass

    async def _run_idle_move(self):
        if self._idle_move_duration >= self._time_to_sleep:
            await self._switch_state("asleep", False)
