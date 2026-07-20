"""UtterancePipeline 装配层:注入组件 + ChunkReader + 工厂函数。

将旧 run_pipeline 的 TTS 闸门/停止词/应和/快命等关注点实现为
UtterancePipeline 期望的契约组件(ArbitrationPort / StopWordMatcher / InterjectPolicy),
以及 ChunkReader 回调(封装音频消费 + 重采样 + TTS 检测 + mute flush)。
"""
from __future__ import annotations

import asyncio
import math
import os
import time
from typing import Callable

import numpy as np
from scipy import signal

from ghoshell_moss.contracts.asr import ASR
from ghoshell_moss.core.blueprint.mindflow import Priority, Signal, unique_id
from ghoshell_moss.core.mindflow.audio_signal import AudioAction, AudioSignal
from ghoshell_moss.message import Message
from ghoshell_moss.topics.audio import AudioRuntimeTopic

from framework.hearing.contracts import (
    ArbitrationPort,
    InterjectDecision,
    InterjectPolicy,
    StopWordMatcher,
    TurnPolicy,
    UtteranceTopic,
    UtteranceSignal,
)
from framework.hearing.recognize.pipeline import UtterancePipeline
from framework.hearing.recognize.turn_policy import SilenceThresholdPolicy

from config import (
    _ASR_SAMPLE_RATE,
    _BACKCHANNEL_ENABLE,
    _BACKCHANNEL_STALE_SECONDS,
    _FAST_COMMAND_ENABLE,
    _FAST_COMMAND_STALE_SECONDS,
    _FAST_COMMAND_STRIP_RE,
    _FAST_COMMAND_WORDS,
    _MIC_LEVEL_INTERVAL,
    _SPEAKER_ATTRIBUTION_TIMEOUT,
)


# =====================================================================
# ChunkReader: 封装音频消费
# =====================================================================

def _resample(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return samples
    g = math.gcd(orig_sr, target_sr)
    up = target_sr // g
    down = orig_sr // g
    return signal.resample_poly(samples.astype(np.float32), up, down).astype(np.int16)


class _ChunkFeeder:
    """从 AudioSequentialConsumer 读 PCM, 经 buffer 解耦后逐块吐出。

    保留旧 _audio_generator 的 buffer+pump 模式:
    - pump 独立跑, 读 consumer → buffer, TTS 检测 → set abort_event
    - read() 从 buffer 取, 支持 mute_flush race
    - 每块经重采样后追加到 utterance_chunks
    """

    def __init__(
        self,
        consumer,
        orig_sr: int,
        target_sr: int,
        runtime_window,
        abort_event: asyncio.Event,
        logger,
        utterance_chunks: list[np.ndarray],
        mute_flush: asyncio.Event | None = None,
        on_chunk: Callable | None = None,
    ):
        self._consumer = consumer
        self._orig_sr = orig_sr
        self._target_sr = target_sr
        self._runtime_window = runtime_window
        self._abort_event = abort_event
        self._logger = logger
        self._utterance_chunks = utterance_chunks
        self._mute_flush = mute_flush
        self._on_chunk = on_chunk

        self._buffer: asyncio.Queue = asyncio.Queue()
        self._pump_task: asyncio.Task | None = None
        self._flush_task: asyncio.Task | None = None
        self._flushed = False

    async def start(self) -> None:
        self._pump_task = asyncio.create_task(self._pump())
        if self._mute_flush is not None:
            self._flush_task = asyncio.create_task(self._mute_flush.wait())

    async def stop(self) -> None:
        if self._flush_task is not None:
            self._flush_task.cancel()
            self._flush_task = None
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
                if _is_tts_playing(self._runtime_window):
                    self._logger.info("TTS started during feed, aborting")
                    self._abort_event.set()
                    break
                self._buffer.put_nowait(chunk)
                if self._on_chunk is not None:
                    self._on_chunk(chunk)
        except asyncio.CancelledError:
            pass
        finally:
            self._buffer.put_nowait(None)

    def _process(self, chunk) -> np.ndarray:
        resampled = _resample(chunk.samples, self._orig_sr, self._target_sr)
        self._utterance_chunks.append(resampled)
        return resampled

    async def read(self) -> np.ndarray | None:
        """读下一块 16kHz int16 PCM。返回 None 表示流结束。"""
        # -- mute flush drain --
        if self._flushed:
            try:
                chunk = self._buffer.get_nowait()
            except asyncio.QueueEmpty:
                return None
            if chunk is None:
                return None
            return self._process(chunk)

        # -- race: mute_flush vs buffer --
        if self._flush_task is not None and self._flush_task.done():
            self._flushed = True
            self._logger.info("mic_mute edge — flushing utterance (EOF to ASR)")
            try:
                chunk = self._buffer.get_nowait()
            except asyncio.QueueEmpty:
                return None
            if chunk is None:
                return None
            return self._process(chunk)

        chunk = await self._buffer.get()
        if chunk is None:
            return None
        return self._process(chunk)


def _is_tts_playing(runtime_window) -> bool:
    """TTS 门控检查(模块级 _TTS_GATE_DISABLED 由 main.py 在启动时设置)。"""
    import main as listener_main

    if listener_main._TTS_GATE_DISABLED:
        return False
    for topic in reversed(runtime_window.values()):
        if topic.device_name == "speaker":
            return topic.running
    return False


# =====================================================================
# 停止词匹配
# =====================================================================

def _match_fast_command(text: str) -> str | None:
    """归一化后子串命中停止词表, 返回命中词(未命中返回 None)。"""
    normalized = _FAST_COMMAND_STRIP_RE.sub("", text)
    if not normalized:
        return None
    for word in _FAST_COMMAND_WORDS:
        if word in normalized:
            return word
    return None


class ListenerStopWordMatcher(StopWordMatcher):
    """停止词匹配: 包装现有 _match_fast_command。"""

    def match(self, text: str) -> bool:
        return _match_fast_command(text) is not None


# =====================================================================
# 句中应和策略
# =====================================================================

class ListenerInterjectPolicy(InterjectPolicy):
    """句中应和: 包装现有 _BackchannelPacer + 交互状态机门控。"""

    def __init__(self, pacer, state_getter: Callable[[], str | None] | None = None):
        self._pacer = pacer
        self._state_getter = state_getter

    def decide(self, *, speaking_seconds: float, ghost_state: str) -> InterjectDecision:
        now = time.time()
        state = self._state_getter() if self._state_getter else None
        if self._pacer.should_fire(now, state):
            return InterjectDecision(interject=True)
        return InterjectDecision(interject=False)

    def reset(self) -> None:
        self._pacer.reset()


# =====================================================================
# 仲裁端口(Phase 3 最小实现: meta_command + interject 发旧格式 Signal)
# =====================================================================

class ListenerArbitrationPort(ArbitrationPort):
    """发言权端口 Phase 3 实现。

    user_turn_opened/closed/abandoned 空操作(Phase 5 HearingNucleus 收拢);
    meta_command("stop") / interject(logos) 发旧格式 AudioSignal。
    """

    def __init__(
        self,
        session,
        role: str,
        stale_seconds: float,
        fast_command_enabled: bool = True,
        backchannel_enabled: bool = True,
    ):
        self._session = session
        self._role = role
        self._stale_seconds = stale_seconds
        self._fast_enabled = fast_command_enabled
        self._bc_enabled = backchannel_enabled
        self._utterance_id: str = ""
        self._fast_fired = False
        self._bc_count = 0

    # -- 话轮生命周期(Phase 5 收拢) --

    async def user_turn_opened(self, utterance_id: str) -> None:
        self._utterance_id = utterance_id
        self._fast_fired = False
        self._bc_count = 0

    async def user_turn_closed(self, utterance, opening_logos: str = "", context=()) -> None:
        pass

    async def user_turn_abandoned(self, utterance_id: str, reason: str) -> None:
        pass

    # -- 特殊通道 --

    async def meta_command(self, cmd: str) -> None:
        if cmd != "stop" or not self._fast_enabled or self._fast_fired:
            return
        self._fast_fired = True
        uid = self._utterance_id or unique_id()
        fast_meta = AudioSignal(action=AudioAction.WAKE_WORD)
        fast_md = fast_meta.model_dump(exclude_defaults=True, exclude_none=True)
        fast_md["fast_command"] = "stop"
        fast_md["matched"] = "stop"
        if self._role:
            fast_md["channel"] = self._role
        self._session.add_signal(Signal(
            id=f"{uid}-fast",
            name=fast_meta.signal_name(),
            priority=Priority.CRITICAL,
            messages=[Message.new().with_content("用户喊停")],
            description="Fast command: stop",
            metadata=fast_md,
            complete=True,
            stale_timeout=_FAST_COMMAND_STALE_SECONDS,
        ))

    async def interject(self, logos: str) -> None:
        if not self._bc_enabled:
            return
        self._bc_count += 1
        uid = self._utterance_id or unique_id()
        bc_meta = AudioSignal(action=AudioAction.WAKE_WORD)
        bc_md = bc_meta.model_dump(exclude_defaults=True, exclude_none=True)
        bc_md["backchannel"] = "1"
        if self._role:
            bc_md["channel"] = self._role
        self._session.add_signal(Signal(
            id=f"{uid}-bc{self._bc_count}",
            name=bc_meta.signal_name(),
            priority=Priority.WARNING,
            messages=[Message.new().with_content("用户仍在说话, 句中应和")],
            description="Backchannel cue",
            metadata=bc_md,
            complete=True,
            stale_timeout=_BACKCHANNEL_STALE_SECONDS,
        ))


# =====================================================================
# 工厂: 创建 UtterancePipeline + 注入全部组件
# =====================================================================

def create_pipeline(
    *,
    asr: ASR,
    role: str,
    matrix,
    logger,
    stale_seconds: float,
    speaker_service,  # SpeakerIdentityService (implements SpeakerAttributor)
    interaction_sm,  # InteractionStateMachine | None
    backchannel_pacer,  # _BackchannelPacer | None
    fast_command_enabled: bool = True,
    backchannel_enabled: bool = True,
    turn_policy: TurnPolicy | None = None,
    on_topic: Callable[[UtteranceTopic], None] | None = None,
    on_signal: Callable[[UtteranceSignal], None] | None = None,
) -> UtterancePipeline:
    """装配 UtterancePipeline, 注入 listener 侧全部组件。"""

    if turn_policy is None:
        turn_policy = SilenceThresholdPolicy()

    arbitration = ListenerArbitrationPort(
        session=matrix.session,
        role=role,
        stale_seconds=stale_seconds,
        fast_command_enabled=fast_command_enabled,
        backchannel_enabled=backchannel_enabled,
    )

    stop_words = ListenerStopWordMatcher() if fast_command_enabled else None

    interject = None
    if backchannel_enabled and backchannel_pacer is not None:
        state_getter = (lambda: interaction_sm.state) if interaction_sm is not None else None
        interject = ListenerInterjectPolicy(backchannel_pacer, state_getter)

    # on_topic is called synchronously from pipeline._emit — make it async-safe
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
        arbitration=arbitration,
        stop_words=stop_words,
        interject=interject,
        on_topic=_on_topic if on_topic is not None else None,
        on_signal=_on_signal if on_signal is not None else None,
        channel=role or "primary",
        silence_timeout=5.0,
        attribution_timeout=_SPEAKER_ATTRIBUTION_TIMEOUT,
    )
