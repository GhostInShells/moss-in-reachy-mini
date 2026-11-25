import asyncio
import logging

from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.core.concepts.command import PyCommand
from reachy_mini import ReachyMini

from reachy_node.vision.perceiver import Perceiver
from reachy_node.components.antennas import Antennas
from reachy_node.components.body import Body
from reachy_node.components.head import Head
from reachy_node.components.head_tracker import HeadTracker
from reachy_node.components.music import Music
from reachy_node.state.abcd import BaseReachyState


class WakenState(BaseReachyState):
    NAME = "waken"
    DESCRIPTION = "Awake: motors enabled, head tracking active, interactive commands available."

    def __init__(
        self,
        mini: ReachyMini,
        head_tracker: HeadTracker,
        perceiver: Perceiver,
        body: Body,
        head: Head,
        antennas: Antennas,
        music: Music,
        logger: LoggerItf = None,
        named_tracking: bool = True,
    ):
        self._mini = mini
        self._head_tracker = head_tracker
        self._perceiver = perceiver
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
            "emoji": PyCommand(
                self._body.emotion,
                name="emoji",
                doc=self._body.emotion_docstring,
                blocking=True,
            ),
            "set_idle": PyCommand(
                self._head.set_idle,
                name="set_idle",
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
            "tracking_status": PyCommand(
                self._head.tracking_status,
                name="tracking_status",
                blocking=False,
            ),
            "can_see": PyCommand(
                self._head.can_see,
                name="can_see",
                blocking=False,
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

        if not getattr(body, 'emotions_available', True):
            self._own_commands.pop('emotion')
            self._own_commands.pop('emoji')

        # Only a node-owned visual servo exposes face tracking. Local detection supports
        # anonymous visible labels; identity names require the external detector.
        # When tracking or vision is off, do not advertise unavailable commands.
        if named_tracking:
            self._own_commands.update({
                "start_tracking_face": PyCommand(
                    self._head.start_tracking_face,
                    blocking=True,
                ),
                "stop_tracking_face": PyCommand(
                    self._head.stop_tracking_face,
                    blocking=True,
                ),
            })

        self._own_commands.update({
            "download_music": PyCommand(
                self._music.download_music,
                name="download_music",
                blocking=False,
            ),
            "play_music": PyCommand(
                self._music.play_music,
                name="play_music",
            ),
            "choreograph": PyCommand(
                self._music.choreograph,
                name="choreograph",
            ),
            "search_music": PyCommand(
                self._music.search_music,
                name="search_music",
            ),
            "pause_music": PyCommand(
                self._music.pause_music,
                name="pause_music",
            ),
            "resume_music": PyCommand(
                self._music.resume_music,
                name="resume_music",
            ),
            "stop_music": PyCommand(
                self._music.stop_music,
                name="stop_music",
            ),
        })

    async def on_startup(self):
        self._mini.enable_motors()
        # Lock idle during wake-up, otherwise the first breathing frame would interpolate from a not-yet-settled
        # tilted-head pose and fight the wake animation over the motors
        self._head.switch_idle_mode("hold")
        # wake_up is a synchronous blocking call (~2.5s); move it off the event loop and await it so the animation finishes first
        await asyncio.to_thread(self._mini.wake_up)
        self._perceiver.start()
        await self._head_tracker.start()
        if self._head_tracker.supports_named_tracking:
            await self._head.start_tracking_face()
        else:
            self._head.switch_idle_mode("breathing")

    async def on_close(self):
        self._head_tracker.set_target_face_id("")

    async def on_idle(self):
        self.logger.info("WakenState.on_idle Enter")
        self._head.restore_idle_tracking()
        self._head_tracker.resume_track_lost()
        # Await directly: cancellation must finish the head supervisor and its
        # motor-writing child before the runtime dispatches the next action.
        try:
            await self._head.on_idle()
        finally:
            self._head_tracker.suppress_track_lost()
            self.logger.info("WakenState.on_idle Exit")

    def own_commands(self) -> dict[str, PyCommand]:
        return self._own_commands
