"""按 role 消费 UtteranceTopic 的 sink 对象。

main.py 只做装配 + 干净分发循环;role-specific 行为归 sink:
- PrimarySink: final 发 SpeechTopic(meta.creator="listener/primary")
- AmbientSink: final 匿名命名(cluster:N → 现场观众N+1)+ 发 SpeechTopic
  (meta.creator="listener/ambient")

on_started/on_partial/on_aborted 当前空操作或仅日志——T2-5/SpeakingState/Transcript
已删,mic-key-retirement 后 turn_id/mute_flush 不再走 sink。pipeline 通过 on_topic
回调把所有 kind 喂给 sink,由 sink 内部分发。
"""
from __future__ import annotations

import logging
import time
from abc import ABC

from ghoshell_moss.host.speech.capture.audio_transport import AudioTransport
from ghoshell_moss.topics.audio import SpeechTopic

from framework.topics.utterance import UtteranceTopic


class UtteranceSink(ABC):
    """按 role 消费 UtteranceTopic 的所有 kind。

    pipeline 调 ``on_topic`` 分发;子类按需覆盖 kind 方法。
    """

    async def on_topic(self, topic: UtteranceTopic) -> None:
        kind = topic.kind
        if kind == "started":
            await self.on_started(topic)
        elif kind == "partial":
            await self.on_partial(topic)
        elif kind == "final":
            await self.on_final(topic)
        elif kind == "aborted":
            await self.on_aborted(topic)

    async def on_started(self, topic: UtteranceTopic) -> None: ...

    async def on_partial(self, topic: UtteranceTopic) -> None: ...

    async def on_final(self, topic: UtteranceTopic) -> None: ...

    async def on_aborted(self, topic: UtteranceTopic) -> None: ...


class _SpeechPublishingSink(UtteranceSink):
    """共享: on_aborted 仅日志; on_final 发 SpeechTopic。

    role-specific 命名差异由子类在 on_final 里决定后调 _publish_speech。
    """

    def __init__(
        self,
        *,
        role: str,
        transport: AudioTransport,
        logger: logging.Logger,
    ):
        self._role = role
        self._transport = transport
        self._logger = logger

    async def on_aborted(self, topic: UtteranceTopic) -> None:
        self._logger.info("Utterance aborted: reason=%s", topic.abort_reason)

    async def _publish_speech(
        self, topic: UtteranceTopic, speaker_name: str,
    ) -> None:
        speech = SpeechTopic(
            text=topic.text,
            speaker_id=topic.speaker_id or "unknown",
            speaker_name=speaker_name,
            role="human",
            timestamp=time.monotonic(),
        )
        if self._role:
            speech.meta.creator = f"listener/{self._role}"
        self._transport.pub_topic(speech)
        self._logger.info("Published SpeechTopic: %s", topic.text)


class PrimarySink(_SpeechPublishingSink):
    """primary role: final 直接发 SpeechTopic(佩戴者语音, 已有声纹归因)。"""

    async def on_final(self, topic: UtteranceTopic) -> None:
        await self._publish_speech(topic, topic.speaker_name or "")


class AmbientSink(_SpeechPublishingSink):
    """ambient role: final 匿名命名(cluster:N → 现场观众N+1)再发 SpeechTopic。"""

    async def on_final(self, topic: UtteranceTopic) -> None:
        speaker_name = topic.speaker_name or ""
        if not speaker_name:
            speaker_id = topic.speaker_id or "unknown"
            if speaker_id.startswith("cluster:"):
                idx = speaker_id.rsplit(":", 1)[-1]
                speaker_name = (
                    f"现场观众{int(idx) + 1}" if idx.isdigit() else "现场观众"
                )
            else:
                speaker_name = "现场旁人"
        await self._publish_speech(topic, speaker_name)


def create_sink(
    *,
    role: str,
    transport: AudioTransport,
    logger: logging.Logger,
) -> UtteranceSink:
    if role == "ambient":
        return AmbientSink(role=role, transport=transport, logger=logger)
    return PrimarySink(role=role, transport=transport, logger=logger)
