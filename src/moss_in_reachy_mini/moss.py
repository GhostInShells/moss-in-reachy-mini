import logging

from ghoshell_common.contracts import LoggerItf
from ghoshell_moss import PyChannel, Message, Text
from ghoshell_moss.core.concepts.channel import ChannelCtx
from reachy_mini import ReachyMini

from moss_in_reachy_mini.components.head import Head
from moss_in_reachy_mini.components.sound import Sound
from moss_in_reachy_mini.components.vision import Vision
from moss_in_reachy_mini.state.asleep import AsleepState
from moss_in_reachy_mini.state.boring import BoringState
from moss_in_reachy_mini.state.enrolling import EnrollingState
from moss_in_reachy_mini.state.teaching import TeachingState
from moss_in_reachy_mini.state.waken import WakenState


class MossInReachyMini:
    """Reachy Mini 躯体控制器 — 组装 StatefulChannel，状态切换由 MOSS runtime 管理。"""

    def __init__(
        self,
        mini: ReachyMini,
        head: Head,
        waken: WakenState,
        boring: BoringState,
        asleep: AsleepState,
        teaching: TeachingState,
        enrolling: EnrollingState,
        logger: LoggerItf = None,
        sound: Sound = None,
        vision: Vision = None,
    ):
        self._mini = mini
        self._head = head
        self.logger = logger or logging.getLogger(__name__)

        self._waken = waken
        self._boring = boring
        self._asleep = asleep
        self._teaching = teaching
        self._enrolling = enrolling

        self._sound = sound
        self._vision = vision

    # -- context messages -----------------------------------------------------

    async def context_messages(self):
        messages = []

        state_message = Message.new(name="__reachy_mini_state__").with_content(
            Text(text="Reachy Mini body channel — 各状态下可用命令通过 switch_state 切换后暴露"),
        )
        messages.append(state_message)

        head_messages = await self._head.context_messages()
        messages.extend(head_messages)

        return messages

    # -- channel assembly -----------------------------------------------------

    def as_channel(self) -> PyChannel:
        self.logger.info("MossInReachyMini.as_channel()")

        channel = PyChannel(
            name="reachy_mini",
            description="reachy mini root channel",
            blocking=True,
        )

        channel.build.context_messages(self.context_messages)
        channel.build.startup(self.bootstrap)
        channel.build.close(self.aclose)

        # 每个状态是一个 ChannelState，通过 with_state 注册
        # MOSS 自动生成 switch_state 命令，LLM 直接调用切换
        # 各状态 on_idle() 里用 ChannelCtx.runtime().switch_state() 做超时自动切换
        channel.with_state(self._waken)
        channel.with_state(self._boring)
        channel.with_state(self._asleep)
        channel.with_state(self._teaching)
        channel.with_state(self._enrolling)

        # 视觉和语音独立成轨，不会和其他动作轨打架
        sub_channels = []
        if self._vision is not None:
            sub_channels.append(self._vision.as_channel())
        if self._sound is not None:
            sub_channels.append(self._sound.as_channel())
        if sub_channels:
            channel.import_channels(*sub_channels)

        return channel

    # -- lifecycle ------------------------------------------------------------

    async def bootstrap(self):
        self._mini.__enter__()
        runtime = ChannelCtx.runtime()
        if runtime is not None:
            await runtime.switch_state("waken")

    async def aclose(self):
        self._mini.__exit__(None, None, None)
