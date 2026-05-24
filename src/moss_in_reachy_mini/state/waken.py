import logging
from collections.abc import Callable
from typing import Awaitable

from ghoshell_common.contracts import LoggerItf
from reachy_mini import ReachyMini

from moss_in_reachy_mini.camera.camera_worker import CameraWorker
from moss_in_reachy_mini.components.head_tracker import HeadTracker
from moss_in_reachy_mini.state.abcd import BaseAgentHook

# SwitchState callback type
SwitchStateFn = Callable[[str, bool], Awaitable[None]]


class WakenState(BaseAgentHook):
    NAME = "waken"

    def __init__(
        self,
        mini: ReachyMini,
        head_tracker: HeadTracker,
        camera_worker: CameraWorker,
        switch_state: SwitchStateFn,
        logger: LoggerItf = None,
    ):
        super().__init__()
        self.mini = mini
        self.head_tracker = head_tracker
        self.camera_worker = camera_worker
        self._switch_state = switch_state
        self.logger = logger or logging.getLogger("WakenState")

        self._time_to_boring = 60 * 5  # 5分钟

    async def on_self_enter(self):
        self.mini.enable_motors()
        self.mini.wake_up()
        await self.head_tracker.start()

    async def on_self_exit(self):
        self.head_tracker.set_target_track_name("")

    async def _run_idle_move(self):
        if self._idle_move_duration >= self._time_to_boring:
            await self._switch_state("boring", False)

    async def start_idle_move(self):
        self.head_tracker.resume_track_lost()
        await super().start_idle_move()

    async def cancel_idle_move(self):
        self.head_tracker.suppress_track_lost()
        await super().cancel_idle_move()


