from reachy_mini import ReachyMini

from moss_in_reachy_mini.state.abcd import BaseAgentHook


class AsleepState(BaseAgentHook):

    NAME = "asleep"

    def __init__(self, mini: ReachyMini):
        super().__init__()
        self.mini = mini

    async def on_self_enter(self):
        self.mini.set_target_body_yaw(0.0)
        self.mini.goto_sleep()
        self.mini.disable_motors()

    async def on_self_exit(self):
        pass

    async def _run_idle_move(self):
        pass
