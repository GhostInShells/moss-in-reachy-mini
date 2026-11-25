import asyncio
import contextlib
import enum
import logging

from ghoshell_common.contracts import LoggerItf
from ghoshell_moss import PyChannel, Message, Text
from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose

from reachy_node.vision.models import get_position_by_face_id, get_position_by_track_name
from reachy_node.vision.perceiver import Perceiver
from reachy_node.moves.head_move import HeadMove, BreathingMove, ThinkingMove, ListeningMove
from reachy_node.components.head_tracker import HeadTracker


class IdleMode(enum.Enum):
    hold = "hold"
    breathing = "breathing"
    head_tracking = "head_tracking"
    listening = "listening"
    thinking = "thinking"


class Head:
    def __init__(
        self,
        mini: ReachyMini,
        head_tracker: HeadTracker,
        perceiver: Perceiver,
        logger: LoggerItf = None,
    ):
        self.mini = mini
        self.logger = logger or logging.getLogger("Head")

        self._perceiver = perceiver
        self._head_tracker = head_tracker

        self._idle_mode: str = IdleMode.hold.value
        self._last_idle_mode: str = IdleMode.hold.value
        self._idle_mode_changed = asyncio.Event()
        self._mode_task: asyncio.Task | None = None
        try:
            self._loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = None

        self._current_body_yaw = 0.0
        self._motion_lock = asyncio.Lock()
        self._motion_active = False
        self._resume_mode = IdleMode.hold.value
        self._resume_last_mode = IdleMode.hold.value
        self._idle_tracking_enabled = False
        self._needs_neutral = False

    @contextlib.asynccontextmanager
    async def idle_yielded(self):
        """Give one action exclusive motor ownership, then resume the requested idle.

        Cancel and await tracking/animation before moving. An action entered from
        tracking first returns to neutral; read-only vision/sound commands do not
        acquire this guard. Idle-mode requests made during motion are deferred.
        """
        async with self._motion_lock:
            previous = self._idle_mode
            self._resume_mode, self._resume_last_mode = previous, self._last_idle_mode
            self._idle_mode = IdleMode.hold.value
            self._motion_active = True
            self._needs_neutral = True
            self._idle_mode_changed.set()
            try:
                mode_task = self._mode_task
                if mode_task is not None and not mode_task.done():
                    mode_task.cancel()
                    await asyncio.gather(mode_task, return_exceptions=True)
                if previous == IdleMode.head_tracking.value:
                    self.logger.info("Motion: tracking paused; returning head to neutral")
                    await self.mini.async_play_move(HeadMove(
                        self.mini.get_current_head_pose(), create_head_pose(),
                        self._current_body_yaw, 0.0, duration=0.5,
                    ))
                    self._current_body_yaw = 0.0
                yield
            finally:
                self._motion_active = False
                self._idle_mode = self._resume_mode
                self._last_idle_mode = self._resume_last_mode
                self._idle_mode_changed.set()
                self.logger.info("Motion: released motors; idle=%s", self._idle_mode)

    async def move(
        self,
        x: float = 0,
        y: float = 0,
        z: float = 0,
        roll: float = 0,
        pitch: float = 0,
        yaw: float = 0,
        body_yaw: float = 0,
        duration: float = 0.5,
    ):
        """Move to a pose in 6D space (position and orientation).

        Args:
            x (float): X coordinate of the position. range: [-1.5cm, +2.5cm]
            y (float): Y coordinate of the position. range: [-4cm, +4cm]
            z (float): Z coordinate of the position. range: [-4cm, +2.5cm]
            roll (float): Roll angle. range(degree): [-40, +40]
            pitch (float): Pitch angle. range(degree): [-40, +40]
            yaw (float): Yaw angle. range(degree), positive turns left, negative turns right: [-60, +60]
            body_yaw (float): Body yaw angle. range(degree): [-155, +155]
            duration (float): Duration in seconds.
        """
        async with self.idle_yielded():
            await self.mini.async_play_move(move=HeadMove(
                self.mini.get_current_head_pose(),
                create_head_pose(x, y, z, roll, pitch, yaw),
                self._current_body_yaw,
                body_yaw,
                duration=duration
            ))

            self._current_body_yaw = body_yaw

    def switch_idle_mode(self, mode: str):
        if getattr(self, "_motion_active", False):
            self._resume_last_mode, self._resume_mode = self._resume_mode, mode
            return
        self._last_idle_mode = self._idle_mode
        self._idle_mode = mode
        self._idle_mode_changed.set()

    def idle_mode(self) -> str:
        """Current idle mode."""
        return self._idle_mode

    async def set_idle(self, mode: str):
        """
        Set the pose for the current command sequence. On completion, default
        face tracking resumes. Use stop_tracking_face to disable it persistently.
        hold=freeze, breathing=breathing animation, head_tracking=face tracking.
        """
        if mode not in {item.value for item in IdleMode}:
            raise ValueError(f"Unknown idle mode: {mode}")
        if mode == IdleMode.head_tracking.value:
            await self.start_tracking_face()
            return
        self.switch_idle_mode(mode)

    def restore_idle_tracking(self):
        """Restore the tracking policy when the body's command queue is empty."""
        if self._idle_tracking_enabled and self._idle_mode != IdleMode.head_tracking.value:
            self._needs_neutral = True
            self.switch_idle_mode(IdleMode.head_tracking.value)

    async def _return_to_neutral(self):
        await self.mini.async_play_move(HeadMove(
            self.mini.get_current_head_pose(), create_head_pose(),
            self._current_body_yaw, 0.0, duration=0.5,
        ))
        self._current_body_yaw = 0.0
        self._needs_neutral = False

    async def reset(self, idle_mode: str | None = None, duration: float = 0.5):
        """
        Reset the head, watching forward

        :param idle_mode: optional pose for the remaining command sequence;
            omitted preserves the current idle policy.
        :param duration: reset duration in seconds
        """
        async with self.idle_yielded():
            await self.mini.async_play_move(move=HeadMove(
                self.mini.get_current_head_pose(),
                create_head_pose(),
                self._current_body_yaw,
                0.0,
                duration=duration,
            ))
        self._current_body_yaw = 0.0
        # Apply the caller's idle mode after the reset move finishes (idle_yielded
        # restores the previous mode on exit).
        if idle_mode is not None:
            await self.set_idle(idle_mode)

    async def tracking_status(self) -> dict:
        """Read idle tracking/motor ownership without interrupting a motion."""
        tracker = self._head_tracker
        return {
            "idle_mode": self._idle_mode,
            "motion_active": self._motion_active,
            "tracking_policy": ("auto" if getattr(tracker, "_auto_select", False)
                                else "named" if tracker and tracker.face_id else "off"),
            "target_acquired": bool(tracker and tracker.face_id),
        }

    async def can_see(self, name: str) -> bool:
        """
        Check whether the given person is visible in the current frame. Returns True/False and can be used as a branch condition.

        Args:
            name: label of the person to find — the name for registered users (e.g. Alice),
                or the label annotated on the frame (e.g. visitor_0) for an unregistered stranger.
        """
        perception = self._perceiver.get_latest()
        if perception is None:
            return False
        pos = get_position_by_track_name(perception.positions, name)
        return pos is not None and bool(pos.face_id)

    async def start_tracking_face(self, name: str = ""):
        """
        Enable automatic idle face tracking, or pin a visible named target.

        With no name, automatically select a visible face and reacquire when lost.
        Body motions pause tracking, return to neutral, then restore this policy.

        Args:
            name: label of that person in the frame — the name for registered users (e.g. Alice),
                or the label annotated on the frame (e.g. visitor_0) for an unregistered stranger.
                Must be someone you can currently see.
        """
        if not self._head_tracker.supports_named_tracking:
            raise ValueError(
                "The current tracking backend does not support named tracking; set "
                "head_tracking=external in configs/vision.yml and start vision_infer."
            )
        if not name:
            self._idle_tracking_enabled = True
            self._head_tracker.enable_auto_tracking()
            self.switch_idle_mode(IdleMode.head_tracking.value)
            return
        if name == "unknown":
            raise ValueError("unknown denotes an unidentified person and cannot be a tracking target")
        perception = self._perceiver.get_latest()
        pos = (
            get_position_by_track_name(perception.positions, name)
            if perception is not None else None
        )
        if pos is None or not pos.face_id:
            raise ValueError(f"Cannot track '{name}': the person is not visible in the current frame.")
        self._head_tracker.set_target_face_id(pos.face_id, pos.person_id)
        self._idle_tracking_enabled = True
        self.switch_idle_mode(IdleMode.head_tracking.value)

    async def stop_tracking_face(self):
        """
        Stop face tracking
        """
        if not self._head_tracker.supports_named_tracking:
            return
        self._idle_tracking_enabled = False
        self._head_tracker.set_target_face_id("")
        self.switch_idle_mode(IdleMode.breathing.value)

    async def _breathing(self):
        while True:
            _, current_antennas = self.mini.get_current_joint_positions()
            current_head_pose = self.mini.get_current_head_pose()
            breathing_move = BreathingMove(
                interpolation_start_pose=current_head_pose,
                interpolation_start_antennas=current_antennas,
                interpolation_duration=1.0,
            )
            await self.mini.async_play_move(breathing_move)

    async def _listening(self):
        while True:
            _, current_antennas = self.mini.get_current_joint_positions()
            current_head_pose = self.mini.get_current_head_pose()
            listening_move = ListeningMove(
                interpolation_start_pose=current_head_pose,
                interpolation_start_antennas=current_antennas,
            )
            await self.mini.async_play_move(listening_move)

    async def _thinking(self):
        while True:
            _, current_antennas = self.mini.get_current_joint_positions()
            current_head_pose = self.mini.get_current_head_pose()
            thinking_move = ThinkingMove(
                interpolation_start_pose=current_head_pose,
                interpolation_start_antennas=current_antennas,
            )
            await self.mini.async_play_move(thinking_move)

    async def context_messages(self):
        msg = Message.new(name="__reachy_mini_head__")

        if self._idle_mode == IdleMode.head_tracking.value:
            msg.with_content(
                Text(text="Idle face tracking is enabled; body actions pause it and resume it on completion."),
            )
            face_id = self._head_tracker.face_id
            if face_id:
                perception = self._perceiver.get_latest()
                pos = (
                    get_position_by_face_id(perception.positions, face_id)
                    if perception is not None else None
                )
                if pos is not None:
                    msg.with_content(
                        Text(text=f"Current tracking {pos.display_label or face_id}")
                    )
                else:
                    msg.with_content(
                        Text(text=f"Current tracking {face_id} (temporarily lost; waiting for reappearance)")
                    )

        if msg.is_empty():
            return []
        return [msg]

    async def _run_idle_mode(self, mode: str):
        if mode == IdleMode.head_tracking.value:
            if self._needs_neutral:
                self.logger.info("Idle: returning head to neutral before face tracking")
                await self._return_to_neutral()
            await self._head_tracker.run()
        elif mode == IdleMode.breathing.value:
            await self._breathing()
        elif mode == IdleMode.listening.value:
            await self._listening()
        elif mode == IdleMode.thinking.value:
            await self._thinking()
        else:
            # hold / unknown idle mode: park here to avoid spinning and hammering the motors.
            await asyncio.Future()

    async def on_idle(self):
        self.logger.info("Head on-idle entering")
        self._loop = asyncio.get_running_loop()
        while True:
            # Clear first, then read the mode: if a switch happens in between, the event
            # is already set and wait returns immediately to re-dispatch, so no switch
            # is missed.
            self._idle_mode_changed.clear()
            mode = self._idle_mode
            mode_task = asyncio.ensure_future(self._run_idle_mode(mode))
            # Remember the current idle animation so idle_yielded() can cancel + await it
            # when yielding.
            self._mode_task = mode_task
            changed_task = asyncio.ensure_future(self._idle_mode_changed.wait())
            try:
                await asyncio.wait(
                    {mode_task, changed_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
            except asyncio.CancelledError:
                self.logger.info("Head on_idle task cancelled successfully")
                raise
            finally:
                # asyncio.wait does not cancel unfinished tasks for us (including when the
                # outer scope is cancelled).
                for task in (mode_task, changed_task):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(mode_task, changed_task, return_exceptions=True)
            if mode_task.done() and not mode_task.cancelled():
                exc = mode_task.exception()
                if exc is not None:
                    self.logger.error(
                        "Head idle mode '%s' crashed, restarting in 1s", mode, exc_info=exc,
                    )
                    await asyncio.sleep(1.0)
