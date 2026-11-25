import asyncio

from ghoshell_moss.core.concepts.channel import ChannelCtx
from reachy_mini import ReachyMini

from reachy_node.vision.perceiver import Perceiver
from reachy_node.state.abcd import BaseReachyState


class AsleepState(BaseReachyState):
    NAME = "asleep"
    DESCRIPTION = "Asleep: motors disabled; vision and sound remain independent. Switch to waken to move."

    def __init__(self, mini: ReachyMini, perceiver: Perceiver, logger = None):
        self._mini = mini
        self._perceiver = perceiver
        self.logger = logger

    async def on_startup(self):
        self._mini.set_target_body_yaw(0.0)
        await asyncio.to_thread(self._mini.goto_sleep)
        self._mini.disable_motors()

    async def on_close(self):
        pass

    async def on_idle(self):
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            pass
