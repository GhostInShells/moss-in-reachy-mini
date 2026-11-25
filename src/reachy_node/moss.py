import logging

from ghoshell_common.contracts import LoggerItf
from ghoshell_moss import PyChannel, Message, Text
from ghoshell_moss.core.concepts.channel import ChannelCtx
from ghoshell_moss.core.blueprint.states_channel import StatefulChannelRuntime

from reachy_mini import ReachyMini

from reachy_node.components.head import Head
from reachy_node.components.music import Music
from reachy_node.components.sound import Sound
from reachy_node.components.vision import Vision
from reachy_node.state.asleep import AsleepState
from reachy_node.state.waken import WakenState
from reachy_node.video.recorder_channel import VideoRecorder


class MossInReachyMini:
    """Reachy Mini body controller — assembles the StatefulChannel; state transitions are managed by the MOSS runtime."""

    def __init__(
        self,
        mini: ReachyMini,
        head: Head,
        waken: WakenState,
        asleep: AsleepState,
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
        self._asleep = asleep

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
            Text(text="Reachy Mini body channel: use switch_state to expose the commands available in each state"),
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

        channel.with_state(self._waken)
        channel.with_state(self._asleep)

        return channel

    def attach_to(self, root: PyChannel) -> PyChannel:
        """Mount the three primary capabilities as siblings beneath one node root."""
        body = self.as_channel(PyChannel(
            name="body", description="Reachy Mini motion, expressions and idle tracking",
        ))
        channels = [(body, "body")]
        if self._vision is not None:
            channels.append((self._vision.as_channel(), "vision"))
        if self._sound is not None:
            channels.append((self._sound.as_channel(), "sound"))
        if self._video_recorder is not None:
            channels.append((self._video_recorder.as_channel(), "video_recorder"))
        if self._rgb is not None:
            channels.append(self._rgb)
        root.import_channels(*channels)
        return root

    # -- lifecycle ------------------------------------------------------------

    async def bootstrap(self):
        runtime = ChannelCtx.runtime()
        if isinstance(runtime, StatefulChannelRuntime):
            await runtime.switch_state("waken")
