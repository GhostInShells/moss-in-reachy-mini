import asyncio
import logging
import time

from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.core.concepts.channel import ChannelCtx
from ghoshell_moss.core.concepts.command import PyCommand
from reachy_mini import ReachyMini

from moss_in_reachy_mini.camera.camera_worker import CameraWorker
from moss_in_reachy_mini.components.antennas import Antennas
from moss_in_reachy_mini.components.body import Body
from moss_in_reachy_mini.components.head import Head
from moss_in_reachy_mini.components.head_tracker import HeadTracker
from moss_in_reachy_mini.state.abcd import BaseReachyState


class WakenState(BaseReachyState):
    NAME = "waken"
    DESCRIPTION = "唤醒状态：电机使能，头部追踪活跃，所有交互命令可用。"

    def __init__(
        self,
        mini: ReachyMini,
        head_tracker: HeadTracker,
        camera_worker: CameraWorker,
        body: Body,
        head: Head,
        antennas: Antennas,
        logger: LoggerItf = None,
    ):
        self._mini = mini
        self._head_tracker = head_tracker
        self._camera_worker = camera_worker
        self._body = body
        self._head = head
        self._antennas = antennas
        self.logger = logger or logging.getLogger("WakenState")

    async def on_startup(self):
        self._mini.enable_motors()
        self._mini.wake_up()
        await self._head_tracker.start()

    async def on_close(self):
        self._head_tracker.set_target_track_name("")

    async def on_idle(self):
        self._head_tracker.resume_track_lost()
        try:
            start = time.time()

            async def _timeout():
                while time.time() - start < 300:
                    await asyncio.sleep(0.1)
                runtime = ChannelCtx.runtime()
                if runtime is not None:
                    await runtime.switch_state("boring")

            done, pending = await asyncio.wait(
                [
                    asyncio.create_task(self._head.on_idle()),
                    asyncio.create_task(_timeout()),
                ],
                return_when=asyncio.FIRST_COMPLETED,
            )
            for t in pending:
                t.cancel()
        except asyncio.CancelledError:
            self._head_tracker.suppress_track_lost()
            raise

    def own_commands(self) -> dict[str, PyCommand]:
        return {
            "dance": PyCommand(
                self._body.dance,
                name="dance",
                doc=self._body.dance_docstring,
                blocking=True,
            ),
            "emotion": PyCommand(
                self._body.emotion,
                name="emotion",
                doc=self._body.emotion_docstring,
                blocking=True,
            ),
            "head_move": PyCommand(
                self._head.move,
                name="head_move",
                blocking=True,
            ),
            "head_reset": PyCommand(
                self._head.reset,
                name="head_reset",
                blocking=True,
            ),
            "start_tracking_face": PyCommand(
                self._head.start_tracking_face,
                blocking=True,
            ),
            "stop_tracking_face": PyCommand(
                self._head.stop_tracking_face,
                blocking=True,
            ),
            "antennas_move": PyCommand(
                self._antennas.move,
                name="antennas_move",
                blocking=True,
            ),
            "antennas_reset": PyCommand(
                self._antennas.reset,
                name="antennas_reset",
                blocking=True,
            ),
        }
