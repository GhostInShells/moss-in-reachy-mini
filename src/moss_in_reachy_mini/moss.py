import logging
import re

from ghoshell_common.contracts import LoggerItf
from ghoshell_container import Provider, IoCContainer
from ghoshell_moss import PyChannel, Message, Text
from ghoshell_moss.core.blueprint.channel_builder import CommandUtil
from ghoshell_moss.core.concepts.channel import ChannelCtx
from ghoshell_moss.core.blueprint.states_channel import StatefulChannelRuntime

from reachy_mini import ReachyMini

from moss_in_reachy_mini.components.head import Head
from moss_in_reachy_mini.components.music import Music
from moss_in_reachy_mini.components.sound import Sound
from moss_in_reachy_mini.components.vision import Vision
from moss_in_reachy_mini.state.asleep import AsleepState
from moss_in_reachy_mini.state.boring import BoringState
from moss_in_reachy_mini.state.face_enrollment import FaceEnrollmentState
from moss_in_reachy_mini.state.waken import WakenState
from moss_in_reachy_mini.video.recorder_channel import VideoRecorder


# 陌生人占位标签（FaceTracker 给未识别人脸的 display_label）。模型有时会把画面上下文里
# 看到的这类标签误当成姓名传进 start_face_enrollment——录入必须用用户真实姓名，拦掉占位名。
_PLACEHOLDER_NAME_RE = re.compile(r"^(visitor|track)(_\d+)?$|^unknown$", re.IGNORECASE)


def _is_placeholder_name(name: str) -> bool:
    return not name or not name.strip() or bool(_PLACEHOLDER_NAME_RE.match(name.strip()))


class MossInReachyMini:
    """Reachy Mini 躯体控制器 — 组装 StatefulChannel，状态切换由 MOSS runtime 管理。"""

    def __init__(
        self,
        mini: ReachyMini,
        head: Head,
        waken: WakenState,
        boring: BoringState,
        asleep: AsleepState,
        face_enrollment: FaceEnrollmentState | None = None,
        sound: Sound | None = None,
        vision: Vision | None = None,
        music: Music | None = None,
        video_recorder: VideoRecorder | None = None,
        rgb=None,
        logger: LoggerItf = None,
        face_perceiver=None,
    ):
        self._mini = mini
        self._head = head
        self.logger = logger or logging.getLogger(__name__)

        self._waken = waken
        self._boring = boring
        self._asleep = asleep
        self._face_enrollment = face_enrollment

        self._sound = sound
        self._vision = vision
        self._music = music
        self._video_recorder = video_recorder
        self._rgb = rgb
        self._face_perceiver = face_perceiver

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

    def as_channel(self, channel: PyChannel | None = None) -> PyChannel:
        self.logger.info("MossInReachyMini.as_channel()")

        if channel is None:
            channel = PyChannel(
                name="reachy_mini",
                description="reachy mini root channel",
                blocking=True,
            )

        channel.build.context_messages(self.context_messages)
        channel.build.startup(self.bootstrap)
        channel.build.close(self.aclose)

        if self._face_enrollment is not None:
            @channel.build.command()
            async def start_face_enrollment(name: str) -> str:
                """开始人脸录入。调用后自动切换到人脸录入状态，由AI自主决定采集策略（角度数、角度名、何时训练验证）。
                仅在用户明确说出「录入人脸」「注册人脸」「认识我」时调用一次。
                :param name: 用户真实姓名，必须先开口问用户「怎么称呼你」再填。
                    严禁使用画面里的 visitor_0 / visitor_N / unknown 这类陌生人占位标签当姓名——
                    那不是用户的名字。还不知道名字就先问，别调用本命令。
                """
                if self._face_enrollment.current_name:
                    return f"正在为 {self._face_enrollment.current_name} 录入人脸，请等待完成"
                if _is_placeholder_name(name):
                    return CommandUtil.observe(
                        f"'{name}' 是画面里的陌生人占位标签，不是用户的真实姓名。"
                        f"请先开口问用户「怎么称呼你」，拿到真实姓名后再调用 start_face_enrollment。"
                    )
                self._face_enrollment.set_name(name)
                runtime = ChannelCtx.runtime()
                if isinstance(runtime, StatefulChannelRuntime):
                    await runtime.switch_state("face_enrollment")
                elif runtime is not None:
                    await runtime.execute_command("switch_state", kwargs={"name": "face_enrollment"})
                return CommandUtil.observe(
                    f"人脸录入状态已激活，用户姓名为 {name}。"
                    f"你只能使用 capture_frame / train / verify / cancel_enrollment。"
                    f"禁止调用 vision:look。一次只发一个命令。"
                    f"第一步：告诉用户「请正面看着我」，调用 capture_frame(pose=\"front\") 。"
                )

        channel.with_state(self._waken)
        channel.with_state(self._boring)
        channel.with_state(self._asleep)
        if self._face_enrollment is not None:
            channel.with_state(self._face_enrollment)

        channels = []
        if self._vision is not None:
            channels.append(self._vision.as_channel())
        if self._sound is not None:
            channels.append(self._sound.as_channel())
        if self._video_recorder is not None:
            channels.append(self._video_recorder.as_channel())
        if self._rgb is not None:
            channels.append(self._rgb)
        channel.import_channels(*channels)

        return channel

    # -- lifecycle ------------------------------------------------------------

    async def bootstrap(self):
        runtime = ChannelCtx.runtime()
        if isinstance(runtime, StatefulChannelRuntime):
            await runtime.switch_state("waken")

    async def aclose(self):
        if self._face_perceiver is not None:
            try:
                self._face_perceiver.stop()
            except Exception:
                pass
        self._mini.__exit__(None, None, None)


class ReachyMiniProvider(Provider[ReachyMini]):

    def singleton(self) -> bool:
        return True

    def factory(self, con: IoCContainer) -> ReachyMini:
        return ReachyMini(log_level="WARNING")
