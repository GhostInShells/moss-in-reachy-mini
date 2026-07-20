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
from framework.vision.presence_detector import PresenceEvent
from moss_in_reachy_mini.components.antennas import Antennas
from moss_in_reachy_mini.components.body import Body
from moss_in_reachy_mini.components.head import Head
from moss_in_reachy_mini.components.head_tracker import HeadTracker
from moss_in_reachy_mini.components.music import Music
from moss_in_reachy_mini.state.abcd import BaseReachyState


# 视觉感知文案：一律第三人称客观陈述（环境事实），不对机器人下祈使指令——否则模型会
# 把系统感知误当成用户发话来回应。是否出声、说什么，交给模型自行决定。
def _desc_appeared(e) -> str:
    if e.is_known:
        return f"视野中出现了 {e.name}，你猜一下他的身份"
    return "视野中出现了一个不认识的人"


def _desc_left(e) -> str:
    # 客观陈述离开这一环境事实，后附一段可直接照抄的找回范例（非社交祈使）：先 set_idle('hold')
    # 锁姿态（否则 head_move 看完会被呼吸拉回中位），再一轮轮转头查看——每轮 head_move 换个
    # 方向、sleep 等画面稳，然后必须用 branch 以 can_see 为条件分支：看到就 start_tracking_face
    # 锁定，没看到就在 false 分支里继续下一轮；几轮都没找到再 head_reset 回中位。
    # 直接内嵌 <branch> 实例，避免模型只描述不落语法。
    name = e.name
    return (
        f"{name} 从视野中消失了。想找回的话，先锁住姿态，再一轮轮转头找，每轮用 branch 判断"
        f"先说 看不到{name}  再执行下面的找人动作"
        "看到没有——看到就锁定，没看到就换方向继续。可直接照抄下面这段并调整 yaw / 轮数：\n"
        '<reachy_mini:set_idle mode="hold"/>\n'
        '<reachy_mini:head_move yaw="40" duration="1.0"/>\n'
        '<sleep duration="2.0"/>\n'
        '<branch>\n'
        f'  <reachy_mini:can_see name="{name}"/>\n'
        f'  <reachy_mini:start_tracking_face name="{name}"/>\n'
        '  <reachy_mini:head_move yaw="-40" duration="1.0"/>\n'
        '</branch>\n'
        '<sleep duration="2.0"/>\n'
        '<branch>\n'
        f'  <reachy_mini:can_see name="{name}"/>\n'
        f'  <reachy_mini:start_tracking_face name="{name}"/>\n'
        '  <reachy_mini:head_reset idle_mode="breathing"/>\n'
        '</branch>'
    )


def _desc_greeting(e) -> str:
    if e.is_known:
        return f"{e.name} 向你张开手掌"
    return "有人向你张开手掌"


_VISION_DESC = {
    "person_appeared": _desc_appeared,
    # "person_left": _desc_left,
    "gesture_open_palm": _desc_greeting,
}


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
            "enter_listening": PyCommand(
                self._head.enter_listening,
                name="enter_listening",
                blocking=False,
            ),
            "exit_listening": PyCommand(
                self._head.exit_listening,
                name="exit_listening",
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
            "can_see": PyCommand(
                self._head.can_see,
                name="can_see",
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

                # -- poll vision events → 压成一条 MOSS signal --
                # 按用户粒度（track_id，手势事件退回 name）去重，每人只保留本批最新事件
                # （dict 后写覆盖先写，events 按时序 append，故末条即最新）；再把所有人的
                # 感知文案压进同一条 <vision> signal，避免一批里刷出多条环境感知。
                # 已知的人离开只发感知信号，找不找、怎么找由 ghost 自主决定（用现有头部命令）。
                events = self._perceiver.drain_events()
                latest: dict[str, PresenceEvent] = {}
                for evt in events:
                    latest[evt.track_id or evt.name] = evt

                descriptions: list[str] = []
                for evt in latest.values():
                    desc = self._describe(evt)
                    if desc is not None:
                        descriptions.append(desc)

                self._emit_vision_signal(descriptions)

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

    def _describe(self, evt) -> str | None:
        """把一个感知事件转成第三人称客观文案；被过滤则返回 None。"""
        # 只保留认识的人的事件，陌生人一律不发 signal
        if not evt.is_known:
            return None

        # 冗余抑制:打招呼的人若已经是机器人正锁定注视的对象，招呼是多余的（他已被关注），
        # 不再发 signal。感知门（举手+靠近+贴脸）在 Perceiver，这里只做反向去冗余。
        if (
            evt.type.startswith("gesture_")
            and evt.track_id
            and evt.track_id == self._head_tracker.track_id
        ):
            return None

        # 冗余抑制:正在锁定追踪的用户，其"出现"事件是多余的（本就一直在视野里被注视），
        # 不再发 signal，避免追踪期间反复刷"视野中出现了 X"。
        if (
            evt.type == "person_appeared"
            and evt.track_id
            and evt.track_id == self._head_tracker.track_id
        ):
            return None

        desc_fn = _VISION_DESC.get(evt.type)
        if desc_fn is None:
            return None
        return desc_fn(evt)

    def _emit_vision_signal(self, descriptions: list[str]) -> None:
        """把一批感知文案压成一条 <vision> signal 发出。空列表不发。"""
        if not descriptions:
            return
        text = "\n".join(descriptions)
        self.logger.info("WakenState sending vision signal (%d facts): %s",
                         len(descriptions), text.replace("\n", " | "))
        try:
            signal = Signal.new(
                "vision",
                Message.new(tag="vision", name="__vision__").with_content(Text(text=text)),
                priority=Priority.INFO,
                strength=50,
                description="waken vision events",
            )
            CommandUtil.send_signal(signal)
        except Exception:
            self.logger.exception("Failed to send vision signal")

    def own_commands(self) -> dict[str, PyCommand]:
        return self._own_commands
