"""UtterancePipeline 装配层:注入组件 + ChunkReader + 工厂函数。

Phase 5: 仲裁/停用词/应和决策移入 ghost 进程(HearingNucleus),
listener 侧只保留音频消费 + 重采样。

mic-key-retirement 后: mute_flush 机制删 —— gate close 边沿直接 set
abort_event, pipeline 在下个 ASR segment 边界 abort 当前 utterance
(reason="gate_closed")。feeder 不再持 flush 状态。
"""
from __future__ import annotations

import asyncio
import math
from typing import Callable

import numpy as np
from scipy import signal

from ghoshell_moss.contracts.asr import ASR

from framework.hearing.contracts import (
    TurnPolicy,
    UtteranceSignal,
)
from framework.topics.utterance import UtteranceTopic
from framework.hearing.recognize.pipeline import UtterancePipeline
from framework.hearing.recognize.turn_policy import SilenceThresholdPolicy


# =====================================================================
# ChunkReader: 封装音频消费
# =====================================================================

def _resample(samples: np.ndarray, orig_sr: int) -> np.ndarray:
    """重采样到 16kHz int16 PCM(ASR 统一采样率)。"""
    target_sr = 16000
    if orig_sr == target_sr:
        return samples
    g = math.gcd(orig_sr, target_sr)
    up = target_sr // g
    down = orig_sr // g
    return signal.resample_poly(samples.astype(np.float32), up, down).astype(np.int16)


class _ChunkFeeder:
    """从 AudioSequentialConsumer 读 PCM → buffer 解耦后逐块吐出, 经重采样到 16kHz。

    - pump 独立跑, 读 consumer → buffer
    - read() 从 buffer 取, 每块经重采样到 16kHz int16 PCM 后返回
    - 返回 None 表示流结束(consumer 关闭)

    gate close 中止由调用方 set abort_event 触发, pipeline 在 ASR segment
    边界检测后 abort; feeder 自身不持中止语义。
    """

    def __init__(
        self,
        consumer,
        orig_sr: int,
        abort_event: asyncio.Event,
        logger,
    ):
        self._consumer = consumer
        self._orig_sr = orig_sr
        self._abort_event = abort_event
        self._logger = logger

        self._buffer: asyncio.Queue = asyncio.Queue()
        self._pump_task: asyncio.Task | None = None

    async def start(self) -> None:
        self._pump_task = asyncio.create_task(self._pump())

    async def stop(self) -> None:
        if self._pump_task is not None:
            self._pump_task.cancel()
            try:
                await self._pump_task
            except asyncio.CancelledError:
                pass
            self._pump_task = None

    async def _pump(self) -> None:
        try:
            async for chunk in self._consumer:
                self._buffer.put_nowait(chunk)
        except asyncio.CancelledError:
            pass
        finally:
            self._buffer.put_nowait(None)

    def _process(self, chunk) -> np.ndarray:
        return _resample(chunk.samples, self._orig_sr)

    async def read(self) -> np.ndarray | None:
        """读下一块 16kHz int16 PCM。返回 None 表示流结束。"""
        chunk = await self._buffer.get()
        if chunk is None:
            return None
        return self._process(chunk)


# =====================================================================
# 工厂: 创建 UtterancePipeline + 注入全部组件
# =====================================================================

def create_pipeline(
    *,
    asr: ASR,
    role: str,
    speaker_service,  # SpeakerIdentityService (implements SpeakerAttributor)
    attribution_timeout: float = 0.5,
    turn_policy: TurnPolicy | None = None,
    on_topic: Callable[[UtteranceTopic], None] | None = None,
    on_signal: Callable[[UtteranceSignal], None] | None = None,
) -> UtterancePipeline:
    """装配 UtterancePipeline, 注入 listener 侧全部组件。

    Phase 5: 不再创建 arbitration/stop_words/interject——这些决策移入
    ghost 进程的 HearingNucleus。listener 只负责 ASR + 声纹 + 信号发布。
    """

    if turn_policy is None:
        turn_policy = SilenceThresholdPolicy()

    async def _on_topic(topic: UtteranceTopic) -> None:
        if on_topic is not None:
            on_topic(topic)

    async def _on_signal(sig: UtteranceSignal) -> None:
        if on_signal is not None:
            on_signal(sig)

    return UtterancePipeline(
        asr=asr,
        turn_policy=turn_policy,
        attributor=speaker_service,
        on_topic=_on_topic if on_topic is not None else None,
        on_signal=_on_signal if on_signal is not None else None,
        channel=role or "primary",
        silence_timeout=5.0,
        attribution_timeout=attribution_timeout,
    )
