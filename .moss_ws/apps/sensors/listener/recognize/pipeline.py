"""HearingPipeline——recognize 层单状态机。

PCM 流入 → ASR 转写 → TurnPolicy 判停 → 声纹归因 → 双发 SpeechTopic + Signal。

替代旧 1157 行 listener/main.py 的 run_pipeline 千行循环。与旧循环的核心区别:
- 回声防御:整体删除(AEC 在 capture 层物理解决)
- 字幕/音量:不发(消费方自理)
- 判停:归 TurnPolicy,ASR 后端纯 segment 供应商
- 输出:SpeechTopic(Zenoh topic 总线) + HearingSignal(mindflow 信号总线),双发
- 多 segment 拼装:TurnPolicy 判"未完"→ pipeline 继续启动新 ASR session 读后续音频

Pipeline 持有自己的 stream、ASR、gate。start() 打开流,run() 零参数自循环,stop() 清理。
"""
from __future__ import annotations

import asyncio
import logging
import time
from logging import Logger

import numpy as np

from ghoshell_moss.contracts.asr import ASR
from ghoshell_moss.core.blueprint.session import Session
from ghoshell_moss.host.speech.capture.audio_transport import AudioTransport
from ghoshell_moss.topics.audio import SpeechTopic

from _pcm import _resample, _unpack_pcm
from contracts.asr import TurnPolicy
from framework.mindflow.hearing_nucleus import HearingSignal
from framework.identity.attribution import SpeakerAttributor, UtteranceAudio
from framework.topics.hearing import HearingTopic
from gate import MicGate, ptt_active
from listener_config import ListenerConfig

__all__ = ["HearingPipeline"]


class HearingPipeline:
    """识别层单状态机:空闲→听写中→收尾→空闲。

    run() 自持 stream 订阅 + ASR 生命周期,零参数自循环。
    """

    def __init__(
        self,
        *,
        asr: ASR,
        turn_policy: TurnPolicy,
        config: ListenerConfig,
        source: str,
        attributor: SpeakerAttributor,
        transport: AudioTransport,
        session: Session,
        gate: MicGate,
        force_nondeliberate: bool = False,
        logger: Logger | None = None,
    ):
        self._asr = asr
        self._turn_policy = turn_policy
        self._attributor = attributor
        self._session = session
        self._source = source
        self._gate = gate
        self.force_nondeliberate = force_nondeliberate
        self._stale_seconds = config.stale_seconds
        self._silence_timeout = config.silence_timeout
        self._attribution_timeout = config.attribution_timeout
        self._onset_rms_threshold = config.onset_rms_threshold
        self._onset_min_ms = config.onset_min_ms
        self._logger = logger or logging.getLogger(f"moss.hearing.recognize.{source}")

        self._stream = transport.sub_pcm_stream(maxsize=128)
        # -- diagnostics: 跟踪 chunk 到达间隔 --
        self._diag_arrivals: list[float] = []   # inter-arrival ms
        self._diag_last_arrival: float | None = None
        self._diag_chunk_count = 0
        self._DIAG_REPORT_EVERY = 200

    def _deliberate(self) -> bool:
        """当前闸门是否视为主动发言。ambient 管线永不视为主动。"""
        if self.force_nondeliberate:
            return False
        return self._gate.is_open

    def _ptt_held(self) -> bool:
        """PTT 按住期间——此时不应提交或中止 utterance。"""
        return self._deliberate() and self._gate.state == ptt_active

    # -- lifecycle --

    async def start(self):
        await self._stream.__aenter__()

    async def stop(self):
        await self._stream.__aexit__(None, None, None)
        await self._asr.close()

    # -- public API --

    async def run(self) -> None:
        """消费自身 stream 直到 CancelledError。"""

        def _reset():
            nonlocal utterance_id, started, ts_start, held_audio, last_activity, accumulated_texts, onset_ms, saw_text
            utterance_id = ""
            self._turn_policy.reset()
            started = False
            ts_start = 0.0
            held_audio.clear()
            last_activity = time.monotonic()
            accumulated_texts.clear()
            onset_ms = 0.0
            saw_text = False

        def _check_onset(chunk: np.ndarray) -> None:
            """能量 onset:gate 开时 RMS 连续过阈即提前发 started,不等首个带字 partial。

            兑现 HearingTopic 契约"started=物理开口事件"(framework/topics/hearing.py),
            听觉可视化与 ghost 让位随之提前 ~0.5-1s。低于阈值即重置累计(防抖)。
            """
            nonlocal onset_ms, started, ts_start, deliberate
            if started or not self._onset_rms_threshold or not self._deliberate():
                onset_ms = 0.0
                return
            f32 = chunk.astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(f32 * f32))) if chunk.size else 0.0
            if rms < self._onset_rms_threshold:
                onset_ms = 0.0
                return
            onset_ms += chunk.size / 16.0  # 16kHz → samples/16 = ms
            if onset_ms < self._onset_min_ms:
                return
            started = True
            deliberate = True
            ts_start = time.time()
            self._logger.info("energy onset: early started (rms=%.4f)", rms)
            self._emit(HearingTopic(
                utterance_id=utterance_id, kind="started", text="",
                source=self._source,
                ts_start=ts_start, ts=ts_start,
                deliberate=True,
            ), deliberate=True)

        utterance_id = ""
        deliberate = False
        started = False
        ts_start = 0.0
        held_audio: list[np.ndarray] = []
        last_activity = time.monotonic()
        accumulated_texts: list[str] = []
        onset_ms = 0.0
        saw_text = False

        while True:
            try:
                deliberate = deliberate or self._deliberate()

                # PTT released with accumulated text → finalize immediately
                if accumulated_texts and not self._deliberate():
                    flush = await self._turn_policy.on_silence(self._silence_timeout)
                    if flush.complete and flush.text:
                        accumulated_texts.append(flush.text)
                    await self._finalize(
                        utterance_id, " ".join(accumulated_texts), held_audio, ts_start,
                        deliberate=deliberate,
                    )
                    _reset()
                    continue

                if started:
                    silence = time.monotonic() - last_activity
                    if silence >= self._silence_timeout:
                        decision = await self._turn_policy.on_silence(silence)
                        if decision.complete and decision.text:
                            if self._ptt_held():
                                accumulated_texts.append(decision.text)
                                self._turn_policy.reset()
                                last_activity = time.monotonic()
                                continue
                            all_text = " ".join(accumulated_texts + [decision.text]) if accumulated_texts else decision.text
                            await self._finalize(
                                utterance_id, all_text, held_audio, ts_start,
                                deliberate=deliberate or self._deliberate(),
                            )
                        else:
                            if self._ptt_held():
                                last_activity = time.monotonic()
                                continue
                            await self._abort(utterance_id, "silence_timeout",
                                              deliberate=deliberate or self._deliberate())
                        _reset()
                        continue

                # During PTT hold with accumulated text, race read against gate close
                if accumulated_texts and self._ptt_held():
                    read_task = asyncio.ensure_future(self._read_chunk())
                    close_task = asyncio.ensure_future(self._gate.wait_closed())
                    done, pending = await asyncio.wait(
                        [read_task, close_task],
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if close_task in done:
                        read_task.cancel()
                        flush = await self._turn_policy.on_silence(self._silence_timeout)
                        if flush.complete and flush.text:
                            accumulated_texts.append(flush.text)
                        await self._finalize(
                            utterance_id, " ".join(accumulated_texts), held_audio, ts_start,
                            deliberate=deliberate or self._deliberate(),
                        )
                        _reset()
                        continue
                    else:
                        close_task.cancel()
                        peek = read_task.result()
                        # read won the race, but gate may have closed by now.
                        # Finalize immediately rather than entering a new ASR
                        # session that would block the flush path at loop top.
                        if not self._deliberate():
                            flush = await self._turn_policy.on_silence(self._silence_timeout)
                            if flush.complete and flush.text:
                                accumulated_texts.append(flush.text)
                            await self._finalize(
                                utterance_id, " ".join(accumulated_texts), held_audio, ts_start,
                                deliberate=deliberate,
                            )
                            _reset()
                            continue
                else:
                    peek = await self._read_chunk()

                if peek is None:
                    await asyncio.sleep(0.05)
                    continue

                if not utterance_id:
                    utterance_id = _new_id()
                    self._turn_policy.reset()
                    last_activity = time.monotonic()
                    deliberate = self._deliberate()

                held_audio.append(peek)
                _check_onset(peek)

                segment_text = ""
                async for result in self._asr.recognize(
                    self._iter_rest(peek, held_audio, on_chunk=_check_onset)
                ):
                    last_activity = time.monotonic()
                    if result.text:
                        saw_text = True

                    if not result.is_final:
                        deliberate = deliberate or self._deliberate()
                        if not started:
                            started = True
                            ts_start = time.time()
                            self._emit(HearingTopic(
                                utterance_id=utterance_id, kind="started", text="",
                                source=self._source,
                                ts_start=ts_start, ts=ts_start,
                                deliberate=deliberate,
                            ), deliberate=deliberate)
                        if result.text:
                            self._logger.info("partial: %s", result.text)
                            self._emit(HearingTopic(
                                utterance_id=utterance_id, kind="partial",
                                text=result.text, source=self._source,
                                ts_start=ts_start, ts=time.time(),
                                deliberate=deliberate,
                            ), deliberate=deliberate)
                    else:
                        segment_text = result.text
                        break

                if not segment_text:
                    if started and not saw_text and not accumulated_texts:
                        # 能量 onset 发过 started 但整轮 ASR 无字(误报:咳嗽/碰麦):
                        # 立即 abort 收终态,不等 silence_timeout,压缩误亮/误让位窗口。
                        await self._abort(utterance_id, "no_text",
                                          deliberate=deliberate or self._deliberate())
                        _reset()
                    continue

                deliberate = deliberate or self._deliberate()
                self._logger.info("segment: %s", segment_text)

                if not started:
                    started = True
                    ts_start = time.time()
                    self._emit(HearingTopic(
                        utterance_id=utterance_id, kind="started", text="",
                        source=self._source,
                        ts_start=ts_start, ts=ts_start,
                        deliberate=deliberate,
                    ), deliberate=deliberate)

                decision = await self._turn_policy.on_segment(segment_text, time.time())
                if decision.complete:
                    if self._ptt_held():
                        accumulated_texts.append(decision.text)
                        self._turn_policy.reset()
                        last_activity = time.monotonic()
                        continue
                    all_text = " ".join(accumulated_texts + [decision.text]) if accumulated_texts else decision.text
                    await self._finalize(
                        utterance_id, all_text, held_audio, ts_start,
                        deliberate=deliberate or self._deliberate(),
                    )
                    _reset()

            except asyncio.CancelledError:
                raise
            except Exception:
                self._logger.exception(
                    "Recognition failed for this utterance, dropping (pipeline stays up)"
                )
                if started:
                    await self._abort(utterance_id, "silence_timeout",
                                      deliberate=deliberate or self._deliberate())
                _reset()

    # -- private --

    async def _read_chunk(self) -> np.ndarray | None:
        """从自身 stream 读一块 PCM，解包并重采样。"""
        try:
            sample = await self._stream.__anext__()
        except StopAsyncIteration:
            return None
        now = time.monotonic()
        if self._diag_last_arrival is not None:
            self._diag_arrivals.append((now - self._diag_last_arrival) * 1000)
        self._diag_last_arrival = now
        # periodic diagnostic: chunk arrival gap distribution
        self._diag_chunk_count += 1
        if self._diag_chunk_count % self._DIAG_REPORT_EVERY == 0 and self._diag_arrivals:
            arr = np.array(self._diag_arrivals, dtype=np.float64)
            self._diag_arrivals.clear()
            label = self._logger.info if self._logger else (lambda m, *a: print(m % a))
            label(
                "[%s] pipeline diag: %d chunks | arrival_gap: min=%.1fms median=%.1fms max=%.1fms",
                self._source, self._DIAG_REPORT_EVERY,
                arr.min(), np.median(arr), arr.max(),
            )
        samples, rate = _unpack_pcm(sample.payload)
        return _resample(samples, rate)

    async def _iter_rest(
        self, first: np.ndarray, held_audio: list[np.ndarray],
        on_chunk=None,
    ):
        """从 first 起续读，边喂 ASR 边攒 held_audio。

        小 chunk 源（如 Reachy Mini 20ms）攒到 ~50ms 再喂 ASR，
        避免 volcengine VAD 在小帧流上判停失准导致串句和延迟累积。
        已是大帧的源（如 Mac VPIO 50ms）原样透传。
        """
        _MIN_SAMPLES = 800  # 50ms at 16kHz
        _need_batch = len(first) < _MIN_SAMPLES
        buf = first
        yield first
        while True:
            chunk = await self._read_chunk()
            if chunk is None:
                if _need_batch and len(buf) > 0:
                    yield buf
                return
            held_audio.append(chunk)
            if on_chunk is not None:
                on_chunk(chunk)
            if not _need_batch:
                yield chunk
                continue
            buf = np.concatenate([buf, chunk])
            if len(buf) >= _MIN_SAMPLES:
                yield buf
                buf = np.array([], dtype=np.int16)

    async def _finalize(
        self,
        utterance_id: str,
        text: str,
        held_audio: list[np.ndarray],
        ts_start: float,
        *,
        deliberate: bool,
    ) -> HearingTopic:
        speaker_id = ""
        speaker_name = ""
        speaker_status = "skipped"

        if held_audio:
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
                self._logger.warning("Speaker attribution timed out for %s", utterance_id)

        topic = HearingTopic(
            utterance_id=utterance_id,
            kind="final",
            text=text,
            source=self._source,
            speaker_id=speaker_id,
            speaker_name=speaker_name,
            speaker_status=speaker_status,
            ts_start=ts_start,
            ts=time.time(),
            deliberate=deliberate,
        )

        speech = SpeechTopic(
            text=text,
            speaker_id=speaker_id or "unknown",
            speaker_name=speaker_name or "",
            role="human",
            timestamp=time.monotonic(),
        )
        if self._source:
            speech.meta.creator = f"listener/{self._source}"
        self._session.topics.pub(topic)
        self._session.topics.pub(speech)
        self._logger.info("Published SpeechTopic: %s", text)
        self._logger.info(
            "HearingSignal → mindflow: source=%s deliberate=%s text=%s",
            self._source, deliberate, text,
        )

        signal = HearingSignal(hearing=topic, deliberate=deliberate)
        self._session.add_signal(signal.to_signal(stale_timeout=self._stale_seconds))

        return topic

    async def _abort(self, utterance_id: str, reason: str, *, deliberate: bool) -> HearingTopic:
        topic = HearingTopic(
            utterance_id=utterance_id,
            kind="aborted",
            abort_reason=reason,
            source=self._source,
            ts=time.time(),
            deliberate=deliberate,
        )
        self._logger.info("Utterance aborted: reason=%s", reason)

        self._session.topics.pub(topic)
        signal = HearingSignal(hearing=topic, deliberate=deliberate)
        self._session.add_signal(signal.to_signal(stale_timeout=self._stale_seconds))

        return topic

    def _emit(self, topic: HearingTopic, *, deliberate: bool) -> None:
        self._session.topics.pub(topic)
        signal = HearingSignal(hearing=topic, deliberate=deliberate)
        self._session.add_signal(signal.to_signal(stale_timeout=self._stale_seconds))


def _new_id() -> str:
    import uuid
    return uuid.uuid4().hex[:12]
