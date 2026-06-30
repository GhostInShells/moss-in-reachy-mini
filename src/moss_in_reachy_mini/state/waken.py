import asyncio
import logging
import time

from ghoshell_common.contracts import LoggerItf
from ghoshell_moss import Message, Text
from ghoshell_moss.core.blueprint.channel_builder import CommandUtil
from ghoshell_moss.core.blueprint.mindflow import Priority, Signal
from ghoshell_moss.core.concepts.channel import ChannelCtx
from ghoshell_moss.core.concepts.command import PyCommand
from reachy_mini import ReachyMini

from framework.vision.perceiver import Perceiver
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
        perceiver: Perceiver,
        body: Body,
        head: Head,
        antennas: Antennas,
        music: Music,
        logger: LoggerItf = None,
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
            "set_idle": PyCommand(
                self._head.set_idle,
                name="set_idle",
                blocking=False,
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
            "download_music": PyCommand(
                self._music.download_music,
                name="download_music",
                blocking=False,
            ),
            "play_music": PyCommand(
                self._music.play_music,
                name="play_music",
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
            "clear_choreography": PyCommand(
                self._music.clear_choreography,
                name="clear_choreography",
                blocking=False,
            ),
        })

    async def on_startup(self):
        self._mini.enable_motors()
        # 唤醒期间锁住 idle,否则 breathing 第一帧会从尚未落定的歪头姿态起插值,与唤醒动画抢电机
        self._head.switch_idle_mode("hold")
        # wake_up 是同步阻塞调用(~2.5s),挪出事件循环执行,await 确保动画跑完再继续
        await asyncio.to_thread(self._mini.wake_up)
        self._head.switch_idle_mode("breathing")
        self._perceiver.start()
        await self._head_tracker.start()

    async def on_close(self):
        self._head_tracker.set_target_track_id("")

    async def on_idle(self):
        self.logger.info("WakenState.on_idle Enter")
        self._perceiver.exit_motion()
        self._head_tracker.resume_track_lost()
        idle_start = time.time()
        head_task = asyncio.create_task(self._head.on_idle())
        try:
            while not head_task.done():
                await asyncio.wait([head_task], timeout=1.0)

                # -- poll vision events → MOSS signals (dedup by type+name) --
                events = self._perceiver.drain_events()
                seen: set[tuple[str, str]] = set()
                for evt in events:
                    # 按稳定 track_id 去重（visual-track-foundation）；手势事件 track_id 为空，
                    # 退回按 name 去重（行为不变）。
                    key = (evt.type, evt.track_id or evt.name)
                    if key in seen:
                        continue
                    seen.add(key)
                    self._send_signal(evt)

                if time.time() - idle_start > 3600:
                    self.logger.info("WakenState idle 3600s, switching to boring")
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
            if not head_task.done():
                head_task.cancel()
            self._head_tracker.suppress_track_lost()
            self._perceiver.enter_motion()
            raise
        self.logger.info("WakenState.on_idle Exit")

    def _send_signal(self, evt) -> None:
        # 陌生人 left/not_found 是识别抖动噪声，不发 signal
        if not evt.is_known and evt.type in ("person_left", "person_not_found"):
            return

        def _desc_appeared(e) -> str:
            if e.is_known:
                return f"你看到了 {e.name}，可以主动打招呼"
            return "有一个不认识的人出现在你面前"

        def _desc_left(e) -> str:
            return f"{e.name} 离开了你的视野，你可以左右转动头部尝试重新找到他"

        def _desc_not_found(e) -> str:
            return f"你转动头部找过了，{e.name} 还是没找到，可能已经走远了"

        signal_map = {
            "person_appeared": ("vision:person_appeared", _desc_appeared),
            "person_left": ("vision:person_left", _desc_left),
            "person_not_found": ("vision:person_not_found", _desc_not_found),
            "gesture_open_palm": ("vision:gesture_open_palm", lambda e: "有人向你张开手掌打招呼"),
            "gesture_thumb_up": ("vision:gesture_thumb_up", lambda e: "有人对你竖起大拇指点赞"),
            "gesture_thumb_down": ("vision:gesture_thumb_down", lambda e: "有人对你竖起大拇指朝下"),
            "gesture_victory": ("vision:gesture_victory", lambda e: "有人对你比了个剪刀手"),
            "gesture_pointing_up": ("vision:gesture_pointing_up", lambda e: "有人竖起食指指向上方"),
            "gesture_closed_fist": ("vision:gesture_closed_fist", lambda e: "有人对你握紧拳头"),
            "gesture_iloveyou": ("vision:gesture_iloveyou", lambda e: "有人对你比了个 I Love You 手势"),
        }
        entry = signal_map.get(evt.type)
        if entry is None:
            return
        signal_name, desc_fn = entry
        description = desc_fn(evt)
        self.logger.info("WakenState sending signal: %s — %s", signal_name, description)
        try:
            signal = Signal.new(
                "vision",
                Message.new().with_content(Text(text=description)),
                priority=Priority.INFO,
                strength=50,
                description=f"waken vision event: {evt.type}",
            )
            CommandUtil.send_signal(signal)
        except Exception:
            self.logger.exception("Failed to send signal: %s", signal_name)

    def own_commands(self) -> dict[str, PyCommand]:
        return self._own_commands
