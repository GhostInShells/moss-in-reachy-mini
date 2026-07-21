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
from moss_in_reachy_mini.state.waken import WakenState
from moss_in_reachy_mini.video.recorder_channel import VideoRecorder


class MossInReachyMini:
    """Reachy Mini 躯体控制器 — 组装 StatefulChannel，状态切换由 MOSS runtime 管理。"""

    def __init__(
        self,
        mini: ReachyMini,
        head: Head,
        waken: WakenState,
        boring: BoringState,
        asleep: AsleepState,
        sound: Sound | None = None,
        vision: Vision | None = None,
        music: Music | None = None,
        video_recorder: VideoRecorder | None = None,
        body_mic=None,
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

        self._sound = sound
        self._vision = vision
        self._music = music
        self._video_recorder = video_recorder
        self._body_mic = body_mic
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

        channel.with_state(self._waken)
        channel.with_state(self._boring)
        channel.with_state(self._asleep)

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
        if self._body_mic is not None:
            await self._body_mic.start()

    async def aclose(self):
        if self._body_mic is not None:
            await self._body_mic.stop()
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
