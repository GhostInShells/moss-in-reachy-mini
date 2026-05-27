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
from moss_in_reachy_mini.components.music import Music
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
        music: Music,
        logger: LoggerItf = None,
    ):
        self._mini = mini
        self._head_tracker = head_tracker
        self._camera_worker = camera_worker
        self._body = body
        self._head = head
        self._antennas = antennas
        self._music = music
        self.logger = logger or logging.getLogger("WakenState")

        self._own_commands = {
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

        self._own_commands.update({
            "play_music": PyCommand(
                self._music.play_music,
                name="play_music",
                blocking=False,
            ),
            "search_music": PyCommand(
                self._music.search_music,
                name="search_music",
                blocking=True,
            ),
            "pause_music": PyCommand(
                self._music.pause_music,
                name="pause_music",
                blocking=True,
            ),
            "resume_music": PyCommand(
                self._music.resume_music,
                name="resume_music",
                blocking=True,
            ),
            "stop_music": PyCommand(
                self._music.stop_music,
                name="stop_music",
                blocking=True,
            ),
        })

    async def on_startup(self):
        self._mini.enable_motors()
        self._mini.wake_up()
        self._head.switch_idle_mode("breathing")
        await self._head_tracker.start()

    async def on_close(self):
        self._head_tracker.set_target_track_name("")

    async def on_idle(self):
        self.logger.info("WakenState.on_idle Enter")
        self._head_tracker.resume_track_lost()
        idle_start = time.time()
        head_task = None
        try:
            head_task = asyncio.create_task(self._head.on_idle())
            # 每 1s 检查是否 300s 无交互
            while not head_task.done():
                await asyncio.wait([head_task], timeout=1.0)
                if time.time() - idle_start > 300:
                    self.logger.info("WakenState idle 300s, switching to boring")
                    head_task.cancel()
                    try:
                        await head_task
                    except asyncio.CancelledError:
                        pass
                    runtime = ChannelCtx.runtime()
                    if runtime is not None:
                        await runtime.execute_command("switch_state", kwargs={"name": "boring"})
                    return
        except asyncio.CancelledError:
            self._head_tracker.suppress_track_lost()
            raise
        finally:
            if head_task is not None and not head_task.done():
                head_task.cancel()
        self.logger.info("WakenState.on_idle Exit")

    def own_commands(self) -> dict[str, PyCommand]:
        return self._own_commands
