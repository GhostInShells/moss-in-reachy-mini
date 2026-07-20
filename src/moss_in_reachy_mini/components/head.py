import asyncio
import enum
import logging

from ghoshell_common.contracts import LoggerItf
from ghoshell_moss import PyChannel, Message, Text
from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose

from framework.vision.models import get_position_by_track_id, get_position_by_track_name
from framework.vision.perceiver import Perceiver
from moss_in_reachy_mini.moves.head_move import HeadMove, BreathingMove, ListeningMove
from moss_in_reachy_mini.components.head_tracker import HeadTracker


class IdleMode(enum.Enum):
    hold = "hold"
    breathing = "breathing"
    head_tracking = "head_tracking"
    listening = "listening"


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
        # 聆听态专用返回位: 与 _last_idle_mode 隔离(后者被 tracking 占用且只有一层深度)
        self._mode_before_listening: str = IdleMode.breathing.value
        self._idle_mode_changed = asyncio.Event()
        try:
            self._loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = None

        self._current_body_yaw = 0.0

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
            yaw (float): Yaw angle. range(degree)，正数是左转头，负数是右转头: [-60, +60]
            body_yaw (float): Body yaw angle. range(degree): [-155, +155]
            duration (float): Duration in seconds.
        """
        await self.mini.async_play_move(move=HeadMove(
            self.mini.get_current_head_pose(),
            create_head_pose(x, y, z, roll, pitch, yaw),
            self._current_body_yaw,
            body_yaw,
            duration=duration
        ))

        self._current_body_yaw = body_yaw

    def switch_idle_mode(self, mode: str):
        self._last_idle_mode = self._idle_mode
        self._idle_mode = mode
        self._idle_mode_changed.set()

    async def enter_listening(self) -> None:
        """CTML 入口: `<reachy_mini:enter_listening/>`。UtteranceSignal(started) 经
        ArbitrationAdapter → Impulse.logos → Articulator → shell 调到此。

        替代旧 MicKeyTopic(mic_open) 直触发路径。状态语义不变: 进入聆听姿态,
        记住之前的 idle_mode 供 exit_listening 恢复。
        """
        self._enter_listening()

    async def exit_listening(self) -> None:
        """CTML 入口: `<reachy_mini:exit_listening/>`。UtteranceSignal(final/aborted)
        经 ArbitrationAdapter → Impulse.logos 调到此。"""
        self._exit_listening()

    def _enter_listening(self) -> None:
        if self._idle_mode in (IdleMode.listening.value, IdleMode.head_tracking.value):
            return
        self._mode_before_listening = self._idle_mode
        self.switch_idle_mode(IdleMode.listening.value)
        self.logger.info("Head entering listening posture (was '%s')", self._mode_before_listening)

    def _exit_listening(self) -> None:
        if self._idle_mode != IdleMode.listening.value:
            return
        self.switch_idle_mode(self._mode_before_listening)
        self.logger.info("Head leaving listening posture -> '%s'", self._idle_mode)

    async def set_idle(self, mode: str):
        """
        设置空闲模式。hold=静止锁定当前姿态, breathing=呼吸动画, head_tracking=人脸追踪
        """
        self.switch_idle_mode(mode)

    async def reset(self, idle_mode: str, duration: float = 0.5):
        """
        Reset the head, watching forward

        :param idle_mode: 重置后保持的空闲模式，可选："hold"（空闲时静止）、"breathing"（空闲时呼吸，推荐）
        :param duration: 重置时间，单位秒
        """
        self.switch_idle_mode(idle_mode)
        await self.mini.async_play_move(move=HeadMove(
            self.mini.get_current_head_pose(),
            create_head_pose(),
            self._current_body_yaw,
            0.0,
            duration=duration,
        ))
        self._current_body_yaw = 0.0

    async def can_see(self, name: str) -> bool:
        """
        查询当前画面里是否看得到指定的人。返回 True/False，可作为 branch 的条件。

        Args:
            name: 要找的人的标签——已注册用户填名字（如 Alice），未注册的陌生人填他
                在画面标注上的标签（如 visitor_0）。
        """
        perception = self._perceiver.get_latest()
        if perception is None:
            return False
        pos = get_position_by_track_name(perception.positions, name)
        return pos is not None and bool(pos.track_id)

    async def start_tracking_face(self, name: str):
        """
        启动人脸追踪，会在空闲时间一直看着指定的人。

        Args:
            name: 画面里那个人的标签——已注册用户填名字（如 Alice），未注册的陌生人
                填他在画面标注上的标签（如 visitor_0）。必须是你当前看得到的人。
        """
        if name == "unknown":
            raise ValueError("unknown表示当前用户未识别，不能作为追踪目标")
        perception = self._perceiver.get_latest()
        pos = (
            get_position_by_track_name(perception.positions, name)
            if perception is not None else None
        )
        if pos is None or not pos.track_id:
            raise ValueError(f"当前画面里没有看到 '{name}'，无法跟随。")
        self.switch_idle_mode(IdleMode.head_tracking.value)
        self._head_tracker.set_target_track_id(pos.track_id, pos.person_id)

    async def stop_tracking_face(self):
        """
        停止人脸追踪
        """
        self.switch_idle_mode(self._last_idle_mode)
        self._head_tracker.set_target_track_id("")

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

    async def context_messages(self):
        msg = Message.new(name="__reachy_mini_head__")

        perception = self._perceiver.get_latest()
        if perception is not None:
            recognized_names = [
                pos.display_label for pos in perception.positions
                if pos.is_strong_identity and pos.display_label
            ]
            if recognized_names:
                msg.with_content(
                    Text(text=f"当前视觉中识别到的已注册用户: {', '.join(recognized_names)}")
                )

        if self._idle_mode == IdleMode.head_tracking.value:
            msg.with_content(
                Text(text="You are keep tracking user face"),
            )
            track_id = self._head_tracker.track_id
            if track_id:
                pos = (
                    get_position_by_track_id(perception.positions, track_id)
                    if perception is not None else None
                )
                if pos is not None:
                    msg.with_content(
                        Text(text=f"Current tracking {pos.display_label or track_id}")
                    )
                else:
                    msg.with_content(
                        Text(text=f"Current tracking {track_id}（暂时丢失，正在等待重新出现）")
                    )

        if msg.is_empty():
            return []
        return [msg]

    async def _run_idle_mode(self, mode: str):
        if mode == IdleMode.head_tracking.value:
            await self._head_tracker.run()
        elif mode == IdleMode.breathing.value:
            await self._breathing()
        elif mode == IdleMode.listening.value:
            await self._listening()
        else:
            # hold / 未知 idle mode：park 住避免空转刷电机。
            await asyncio.Future()

    async def on_idle(self):
        self.logger.info("Head on-idle entering")
        self._loop = asyncio.get_running_loop()
        while True:
            # 先 clear 再读 mode: 若二者之间发生 switch, event 已置位, wait 立即
            # 返回重派发, 不会漏切换。
            self._idle_mode_changed.clear()
            mode = self._idle_mode
            mode_task = asyncio.ensure_future(self._run_idle_mode(mode))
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
                # asyncio.wait 不会替我们取消未完成的任务(包括外层被 cancel 时)。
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
