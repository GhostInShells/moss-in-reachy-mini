import logging

from ghoshell_common.contracts import LoggerItf
from ghoshell_container import Provider, IoCContainer
from ghoshell_moss import PyChannel, Message, Text
from ghoshell_moss.core.concepts.channel import ChannelCtx
from ghoshell_moss.core.blueprint.states_channel import StatefulChannelRuntime
from reachy_mini import ReachyMini

from moss_in_reachy_mini.components.head import Head
from moss_in_reachy_mini.components.music import Music
from moss_in_reachy_mini.components.sound import Sound
from moss_in_reachy_mini.components.vision import Vision
from moss_in_reachy_mini.state.asleep import AsleepState
from moss_in_reachy_mini.state.boring import BoringState
from moss_in_reachy_mini.state.enrolling import EnrollingState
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
        enrolling: EnrollingState,
        sound: Sound,
        vision: Vision,
        music: Music,
        logger: LoggerItf = None,

    ):
        self._mini = mini
        self._head = head
        self.logger = logger or logging.getLogger(__name__)

        self._waken = waken
        self._boring = boring
        self._asleep = asleep
        self._enrolling = enrolling

        self._sound = sound
        self._vision = vision
        self._music = music

    # -- context messages -----------------------------------------------------

    async def context_messages(self):
        messages = []

        state_message = Message.new(name="__reachy_mini_state__").with_content(
            Text(text="Reachy Mini body channel — 各状态下可用命令通过 switch_state 切换后暴露"),
        )
        messages.append(state_message)

        head_messages = await self._head.context_messages()
        messages.extend(head_messages)

        music_messages = await self._music.context_messages()
        messages.extend(music_messages)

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

        channel.build.command(
            doc=(
                "启动人脸注册/录入流程。当用户说'录入人脸'、'注册人脸'、或同意进行人脸注册时，"
                "必须立即调用此指令，不要自己尝试拍照或引导。"
                "调用后系统将全自动引导用户完成拍照和识别，你不需要再生成任何后续动作或语音。"
                "\n\n:param user_name: 用户告诉你的称呼（必须使用用户明确说出的名字，"
                "禁止使用代词或泛称如'用户'、'你'、'朋友'）"
            ),
        )(self.start_enrolling)

        # 每个状态是一个 ChannelState，通过 with_state 注册
        # MOSS 自动生成 switch_state 命令，LLM 直接调用切换
        # 各状态 on_idle() 里用 ChannelCtx.runtime().switch_state() 做超时自动切换
        channel.with_state(self._waken)
        channel.with_state(self._boring)
        channel.with_state(self._asleep)
        channel.with_state(self._enrolling)

        # 视觉和语音独立成轨，不会和其他动作轨打架
        channel.import_channels(
            self._vision.as_channel(),
            self._sound.as_channel()
        )

        return channel

    async def start_enrolling(self, user_name: str):
        """启动人脸注册流程，调用后系统将自动引导用户完成拍照和识别。

        :param user_name: 用户告诉你的称呼（必须使用用户明确说出的名字，禁止使用代词或泛称）
        """
        self._enrolling.target_name = user_name
        runtime = ChannelCtx.runtime()
        if runtime is None:
            self.logger.error("start_enrolling: ChannelCtx.runtime() is None")
            return
        if not isinstance(runtime, StatefulChannelRuntime):
            self.logger.error("start_enrolling: runtime is not StatefulChannelRuntime, got %s", type(runtime))
            return
        await runtime.switch_state("enrolling")

    # -- lifecycle ------------------------------------------------------------

    async def bootstrap(self):
        self._mini.__enter__()
        runtime = ChannelCtx.runtime()
        if isinstance(runtime, StatefulChannelRuntime):
            await runtime.switch_state("waken")

    async def aclose(self):
        self._mini.__exit__(None, None, None)


class ReachyMiniProvider(Provider[ReachyMini]):

    def singleton(self) -> bool:
        return True

    def factory(self, con: IoCContainer) -> ReachyMini:
        return ReachyMini()
