"""UtterancePipeline——recognize 层单状态机。

PCM 流入 → ASR 转写 → TurnPolicy 判停 → 声纹归因 → 双发 SpeechTopic + Signal。

替代旧 1157 行 listener/main.py 的 run_pipeline 千行循环。与旧循环的核心区别:
- 回声防御:整体删除(AEC 在 capture 层物理解决)
- 字幕/音量:不发(消费方自理)
- 判停:归 TurnPolicy,ASR 后端纯 segment 供应商
- 输出:SpeechTopic(Zenoh topic 总线) + UtteranceSignal(mindflow 信号总线),双发
- 多 segment 拼装:TurnPolicy 判"未完"→ pipeline 继续启动新 ASR session 读后续音频

Pipeline 持有自己的 stream、ASR、gate。run() 零参数自循环。
run_once 仍接受外部 ChunkReader(测试用)。
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Awaitable, Callable

import numpy as np

from ghoshell_moss.contracts.asr import ASR
from ghoshell_moss.topics.audio import SpeechTopic

from _pcm import _resample, _unpack_pcm
from contracts.asr import TurnPolicy
from framework.mindflow.hearing_nucleus import UtteranceSignal
from framework.identity.attribution import SpeakerAttributor, UtteranceAudio
from framework.topics.utterance import UtteranceTopic
from listener_config import ListenerConfig

__all__ = ["ChunkReader", "UtterancePipeline"]

_LOGGER = logging.getLogger("moss.hearing.recognize")

ChunkReader = Callable[[], Awaitable[np.ndarray | None]]


class UtterancePipeline:
    """识别层单状态机:空闲→听写中→收尾→空闲。

    session 非 None 时:自持 stream 订阅 + ASR 生命周期,run() 自循环。
    session=None 时:纯状态机,run_once() 需外部 ChunkReader(测试用)。
    """

    def __init__(
        self,
        *,
        asr: ASR,
        turn_policy: TurnPolicy,
        config: ListenerConfig,
        source: str,
        attributor: SpeakerAttributor | None = None,
        transport: Any = None,
        session: Any = None,
        gate: Any = None,
    ):
        self._asr = asr
        self._turn_policy = turn_policy
        self._attributor = attributor
        self._transport = transport
        self._session = session
        self._source = source
        self._gate = gate
        self._stale_seconds = config.stale_seconds
        self._silence_timeout = config.silence_timeout
        self._attribution_timeout = config.attribution_timeout
        self._logger = _LOGGER.getChild(source)

        self._stream = None
        _get_stream = getattr(session, "get_stream", None)
        if _get_stream is not None:
            self._stream = _get_stream(f"audio/pcm/{source}", maxsize=128)

    # -- lifecycle --

    async def __aenter__(self):
        if self._stream is not None:
            await self._stream.__aenter__()
        return self

    async def __aexit__(self, *args):
        if self._stream is not None:
            await self._stream.__aexit__(None, None, None)
        await self._asr.close()

    # -- public API --

    async def run(self) -> None:
        """消费自身 stream 直到 CancelledError,逐句 try/except。"""
        assert self._stream is not None, "run() requires session"
        read_chunk = self._make_reader()
        while True:
            try:
                deliberate = self._gate.is_open if self._gate is not None else True
                await self.run_once(read_chunk, deliberate=deliberate)
            except asyncio.CancelledError:
                raise
            except Exception:
                self._logger.exception(
                    "Recognition failed for this utterance, dropping (pipeline stays up)"
                )
                await asyncio.sleep(1.0)

    async def run_once(
        self,
        read_chunk: ChunkReader,
        *,
        deliberate: bool = True,
    ) -> UtteranceTopic | None:
        """运行一个 utterance 周期:从开口到话语落定(或中止)。

        一个 turn 可能跨多个 ASR segment(TurnPolicy 持住拼装),pipeline 内部
        自动启动多轮 ASR session,调用方只看到一个最终结果。

        :param read_chunk: 异步读 PCM 块的回调。int16 numpy 数组;None=流结束。
        :param deliberate: UtteranceSignal.deliberate 标签。
        :returns: 终态 UtteranceTopic(kind=final|aborted);无语音时返回 None。
        """
        self._deliberate = deliberate
        utterance_id = _new_id()
        self._turn_policy.reset()

        started = False
        ts_start = 0.0
        held_audio: list[np.ndarray] = []
        last_activity = time.monotonic()

        try:
            while True:
                silence = time.monotonic() - last_activity
                if silence >= self._silence_timeout:
                    decision = await self._turn_policy.on_silence(silence)
                    if decision.complete and decision.text:
                        return await self._finalize(
                            utterance_id, decision.text, held_audio, ts_start,
                        )
                    if started:
                        return await self._abort(utterance_id, "silence_timeout")
                    return None

                peek = await read_chunk()
                if peek is None:
                    if not started:
                        return None
                    await asyncio.sleep(0.05)
                    continue
                held_audio.append(peek)

                segment_text = ""
                async for result in self._asr.recognize(self._iter_rest(read_chunk, peek, held_audio)):
                    last_activity = time.monotonic()

                    if not result.is_final:
                        if not started:
                            started = True
                            ts_start = time.time()
                            self._emit(UtteranceTopic(
                                utterance_id=utterance_id, kind="started", text="",
                                source=self._source,
                                ts_start=ts_start, ts=ts_start,
                            ))
                        if result.text:
                            self._emit(UtteranceTopic(
                                utterance_id=utterance_id, kind="partial",
                                text=result.text, source=self._source,
                                ts_start=ts_start, ts=time.time(),
                            ))
                    else:
                        segment_text = result.text
                        break

                if not segment_text:
                    continue

                if not started:
                    started = True
                    ts_start = time.time()
                    self._emit(UtteranceTopic(
                        utterance_id=utterance_id, kind="started", text="",
                        source=self._source,
                        ts_start=ts_start, ts=ts_start,
                    ))

                decision = await self._turn_policy.on_segment(segment_text, time.time())
                if decision.complete:
                    return await self._finalize(
                        utterance_id, decision.text, held_audio, ts_start,
                    )

        except asyncio.CancelledError:
            raise
        except Exception:
            _LOGGER.exception("UtterancePipeline.run_once failed (utterance=%s)", utterance_id)
            if started:
                return await self._abort(utterance_id, "silence_timeout")
            return None

    # -- private --

    def _make_reader(self) -> ChunkReader:
        async def read_chunk():
            try:
                sample = await self._stream.__anext__()
            except StopAsyncIteration:
                return None
            samples, rate = _unpack_pcm(sample.payload)
            return _resample(samples, rate)
        return read_chunk

    async def _iter_rest(
        self, read_chunk: ChunkReader, first: np.ndarray, held_audio: list[np.ndarray],
    ):
        yield first
        while True:
            chunk = await read_chunk()
            if chunk is None:
                return
            held_audio.append(chunk)
            yield chunk

    async def _finalize(
        self,
        utterance_id: str,
        text: str,
        held_audio: list[np.ndarray],
        ts_start: float,
    ) -> UtteranceTopic:
        speaker_id = ""
        speaker_name = ""
        speaker_status = "skipped"

        if self._attributor and held_audio:
            pcm16 = np.concatenate(held_audio) if len(held_audio) > 1 else held_audio[0]
            pcm_f32 = pcm16.astype(np.float32) / 32768.0
            try:
                attribution = await asyncio.wait_for(
                    asyncio.to_thread(
                        self._attributor.attribute,
                        UtteranceAudio(pcm_f32, 16000),
                    ),
                    timeout=self._attribution_timeout,
                )
                if not attribution.is_unknown:
                    speaker_id = attribution.speaker_id
                    speaker_name = attribution.speaker_name
                    speaker_status = "matched" if attribution.is_known else "anonymous"
            except asyncio.TimeoutError:
                _LOGGER.warning("Speaker attribution timed out for %s", utterance_id)

        topic = UtteranceTopic(
            utterance_id=utterance_id,
            kind="final",
            text=text,
            source=self._source,
            speaker_id=speaker_id,
            speaker_name=speaker_name,
            speaker_status=speaker_status,
            ts_start=ts_start,
            ts=time.time(),
        )

        if self._transport is not None:
            speech = SpeechTopic(
                text=text,
                speaker_id=speaker_id or "unknown",
                speaker_name=speaker_name or "",
                role="human",
                timestamp=time.monotonic(),
            )
            if self._source:
                speech.meta.creator = f"listener/{self._source}"
            self._transport.pub_topic(speech)
            self._logger.info("Published SpeechTopic: %s", text)

        if self._session is not None:
            signal = UtteranceSignal(utterance=topic, deliberate=self._deliberate)
            self._session.add_signal(signal.to_signal(stale_timeout=self._stale_seconds))

        return topic

    async def _abort(self, utterance_id: str, reason: str) -> UtteranceTopic:
        topic = UtteranceTopic(
            utterance_id=utterance_id,
            kind="aborted",
            abort_reason=reason,
            source=self._source,
            ts=time.time(),
        )
        self._logger.info("Utterance aborted: reason=%s", reason)

        if self._session is not None:
            signal = UtteranceSignal(utterance=topic, deliberate=self._deliberate)
            self._session.add_signal(signal.to_signal(stale_timeout=self._stale_seconds))

        return topic

    def _emit(self, topic: UtteranceTopic) -> None:
        if self._session is not None:
            signal = UtteranceSignal(utterance=topic, deliberate=self._deliberate)
            self._session.add_signal(signal.to_signal(stale_timeout=self._stale_seconds))


def _new_id() -> str:
    import uuid
    return uuid.uuid4().hex[:12]
