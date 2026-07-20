"""UtterancePipeline——recognize 层单状态机。

PCM 流入 → ASR 转写 → TurnPolicy 判停 → 声纹归因 → 双发 UtteranceTopic + Signal。

替代旧 1157 行 listener/main.py 的 run_pipeline 千行循环。与旧循环的核心区别:
- 回声防御:整体删除(AEC 在 capture 层物理解决)
- 字幕/音量:不发(消费方自理)
- 判停:归 TurnPolicy,ASR 后端纯 segment 供应商
- 输出:UtteranceTopic(生命周期观测) + UtteranceSignal(仲裁输入),双发
- 多 segment 拼装:TurnPolicy 判"未完"→ pipeline 继续启动新 ASR session 读后续音频
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Awaitable, Callable

import numpy as np

from ghoshell_moss.contracts.asr import ASR

from framework.hearing.contracts import (
    ArbitrationPort,
    InterjectPolicy,
    SpeakerAttributor,
    StopWordMatcher,
    TurnPolicy,
    UtteranceAudio,
    UtteranceSignal,
    UtteranceTopic,
)

__all__ = ["UtterancePipeline"]

_LOGGER = logging.getLogger("moss.hearing.recognize")

# chunk 读取回调:返回下一块 int16 PCM,None=流结束
ChunkReader = Callable[[], Awaitable[np.ndarray | None]]
# 发布回调:app.py 注入 Matrix 发布能力
TopicPublisher = Callable[[UtteranceTopic], Awaitable[None]]
SignalEmitter = Callable[[UtteranceSignal], Awaitable[None]]

# 默认值(议题3 定稿的 S0 基线参数)
DEFAULT_SILENCE_TIMEOUT = 5.0       # 防丢失兜底
DEFAULT_ATTRIBUTION_TIMEOUT = 0.8   # 声纹归因最多等 800ms


class UtterancePipeline:
    """识别层单状态机:空闲→听写中→收尾→空闲。

    层间只经 contracts/ 通信,不跨层 import。
    policy 层组件(stop_words / interject / attributor)由 app.py 装配时注入,可选——
    不传则对应功能关闭,纯转写。
    """

    def __init__(
        self,
        *,
        asr: ASR,
        turn_policy: TurnPolicy,
        attributor: SpeakerAttributor | None = None,
        arbitration: ArbitrationPort | None = None,
        stop_words: StopWordMatcher | None = None,
        interject: InterjectPolicy | None = None,
        on_topic: TopicPublisher | None = None,
        on_signal: SignalEmitter | None = None,
        channel: str = "primary",
        silence_timeout: float = DEFAULT_SILENCE_TIMEOUT,
        attribution_timeout: float = DEFAULT_ATTRIBUTION_TIMEOUT,
    ):
        self._asr = asr
        self._turn_policy = turn_policy
        self._attributor = attributor
        self._arbitration = arbitration
        self._stop_words = stop_words
        self._interject = interject
        self._on_topic = on_topic
        self._on_signal = on_signal
        self._channel = channel
        self._silence_timeout = silence_timeout
        self._attribution_timeout = attribution_timeout

    # -- public API --

    async def run_once(
        self,
        read_chunk: ChunkReader,
        *,
        abort_event: asyncio.Event | None = None,
        turn_id: str = "",
    ) -> UtteranceTopic | None:
        """运行一个 utterance 周期:从开口到话语落定(或中止)。

        一个 turn 可能跨多个 ASR segment(TurnPolicy 持住拼装),pipeline 内部
        自动启动多轮 ASR session,调用方只看到一个最终结果。

        :param read_chunk: 异步读 PCM 块的回调(通常是 consumer.read 的绑定)。
            int16 numpy 数组;返回 None 表示流结束。
        :param abort_event: 外部中止信号(mute_flush)。set 时立即作废当前 utterance。
        :param turn_id: 开麦窗口 ID,透传进 UtteranceTopic.turn_id。
        :returns: 终态 UtteranceTopic(kind=final|aborted);无语音时返回 None。
        """
        utterance_id = _new_id()
        self._turn_policy.reset()
        if self._interject:
            self._interject.reset()

        started = False
        ts_start = 0.0
        stopped_fast = False
        held_audio: list[np.ndarray] = []  # 归因用音频
        last_activity = time.monotonic()

        try:
            while True:
                # -- 段间静音检查:TurnPolicy 防丢失兜底 --
                silence = time.monotonic() - last_activity
                if silence >= self._silence_timeout:
                    decision = await self._turn_policy.on_silence(silence)
                    if decision.complete and decision.text:
                        return await self._finalize(
                            utterance_id, decision.text, held_audio, ts_start, turn_id,
                        )
                    if started:
                        return await self._abort(utterance_id, "silence_timeout")
                    return None

                # -- 尝试读一块音频,流耗尽则跳到静音裁决 --
                peek = await read_chunk()
                if peek is None:
                    # 流已结束:直接走静音裁决(下次循环 silence>=timeout 即触发)
                    if not started:
                        return None
                    await asyncio.sleep(0.05)
                    continue
                held_audio.append(peek)

                # -- 启动新 ASR session,消费音频直到后端切出一个 segment --
                segment_text = ""
                async for result in self._asr.recognize(self._iter_rest(read_chunk, peek, held_audio)):
                    last_activity = time.monotonic()

                    if abort_event is not None and abort_event.is_set():
                        return await self._abort(utterance_id, "mute_flush")

                    if not result.is_final:
                        # -- PARTIAL --
                        if not started:
                            started = True
                            ts_start = time.time()
                            await self._emit(UtteranceTopic(
                                utterance_id=utterance_id, kind="started", text="",
                                channel=self._channel, turn_id=turn_id,
                                ts_start=ts_start, ts=ts_start,
                            ))
                            if self._arbitration:
                                await self._arbitration.user_turn_opened(utterance_id)

                        if result.text:
                            await self._emit(UtteranceTopic(
                                utterance_id=utterance_id, kind="partial",
                                text=result.text, channel=self._channel,
                                turn_id=turn_id, ts_start=ts_start, ts=time.time(),
                            ))

                        # 停止词(partial 上做,最快响应;同 turn 只触发一次)
                        if self._stop_words and result.text and not stopped_fast:
                            if self._stop_words.match(result.text):
                                stopped_fast = True
                                if self._arbitration:
                                    await self._arbitration.meta_command("stop")

                        # 句中应和
                        if self._interject and started and result.text:
                            decision = self._interject.decide(
                                speaking_seconds=time.time() - ts_start,
                                ghost_state="",
                            )
                            if decision.interject and self._arbitration:
                                await self._arbitration.interject(decision.logos)
                    else:
                        # -- SEGMENT FINAL --
                        segment_text = result.text
                        break  # 退出 ASR 循环,进入 TurnPolicy 裁决

                # -- TurnPolicy 裁决 --
                if not segment_text:
                    # ASR 消费了音频但未产出文本(纯静音/噪声)→ 继续读下一块
                    continue

                if not started:
                    # 后端无 partial 直接出 final
                    started = True
                    ts_start = time.time()
                    await self._emit(UtteranceTopic(
                        utterance_id=utterance_id, kind="started", text="",
                        channel=self._channel, turn_id=turn_id,
                        ts_start=ts_start, ts=ts_start,
                    ))
                    if self._arbitration:
                        await self._arbitration.user_turn_opened(utterance_id)

                decision = await self._turn_policy.on_segment(segment_text, time.time())
                if decision.complete:
                    return await self._finalize(
                        utterance_id, decision.text, held_audio, ts_start, turn_id,
                    )
                # TurnPolicy 说没完 → while 继续,下一轮 ASR session

        except asyncio.CancelledError:
            raise
        except Exception:
            _LOGGER.exception("UtterancePipeline.run_once failed (utterance=%s)", utterance_id)
            if started:
                return await self._abort(utterance_id, "silence_timeout")
            return None

    # -- private --

    async def _iter_rest(
        self, read_chunk: ChunkReader, first: np.ndarray, held_audio: list[np.ndarray],
    ):
        """从已读的第一块 + read_chunk 续读创建 ASR session 的音频迭代器。

        每次 ASR session 创建一个新的迭代器——这样 TurnPolicy 判"未完"时,
        下一轮 ASR session 继续从同一个 read_chunk 源读后续音频。
        """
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
        turn_id: str,
    ) -> UtteranceTopic:
        """TurnPolicy 判定完成:声纹归因 → 发布 final。"""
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
            channel=self._channel,
            speaker_id=speaker_id,
            speaker_name=speaker_name,
            speaker_status=speaker_status,
            turn_id=turn_id,
            ts_start=ts_start,
            ts=time.time(),
        )
        await self._emit(topic)
        return topic

    async def _abort(self, utterance_id: str, reason: str) -> UtteranceTopic:
        """发布 aborted + 通知仲裁归还发言权。"""
        topic = UtteranceTopic(
            utterance_id=utterance_id,
            kind="aborted",
            abort_reason=reason,
            channel=self._channel,
            ts=time.time(),
        )
        await self._emit(topic)
        if self._arbitration:
            await self._arbitration.user_turn_abandoned(utterance_id, reason)
        return topic

    async def _emit(self, topic: UtteranceTopic) -> None:
        """双发 topic + signal(镜像)。"""
        if self._on_topic:
            await self._on_topic(topic)
        if self._on_signal:
            await self._on_signal(UtteranceSignal(utterance=topic))


def _new_id() -> str:
    import uuid
    return uuid.uuid4().hex[:12]
