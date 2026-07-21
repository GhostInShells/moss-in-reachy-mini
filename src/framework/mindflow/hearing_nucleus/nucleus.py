"""单核 HearingNucleus——一个仲裁域一个核,显式多意图槽。

消费 UtteranceSignal,翻译为 ArbitrationPort 调用。
从零设计,不继承 AudioNucleus。多意图槽 peek 序:meta > interject > utterance。

设计定稿:design/arbitration-nucleus.md 结论③⑤。
"""
from __future__ import annotations

import asyncio
import time
from typing import Callable, Iterable

from typing_extensions import Self

from ghoshell_container import IoCContainer
from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.contracts.logger import get_moss_logger
from ghoshell_moss.core.blueprint.mindflow import (
    Impulse,
    Nucleus,
    NucleusMeta,
    Priority,
    Signal,
    SignalMeta,
    SignalName,
)

from framework.mindflow.hearing_nucleus.policy.contracts import (
    InterjectPolicy,
    ReactionPolicy,
    StopWordMatcher,
)
from framework.mindflow.hearing_nucleus.signal import UtteranceSignal
from framework.topics.utterance import UtteranceTopic
from framework.mindflow.hearing_nucleus.arbitration_adapter import ArbitrationAdapter, IntentSlot

__all__ = [
    "HearingNucleus",
    "HearingNucleusMeta",
]

_NONDELIBERATE_BUFFER_MAX = 16


class HearingNucleus(Nucleus):
    """单核——一个仲裁域一个核。

    started  → port.user_turn_opened
    partial  → ①停用词匹配→port.meta_command ②应和决策→port.interject
    final    → reaction.render→port.user_turn_closed(含 ambient 合并)
    aborted  → port.user_turn_abandoned
    ambient  → 只进 side-buffer,永不触发,随下个 final 合并
    """

    NAME = "hearing_nucleus"

    def __init__(
        self,
        *,
        name: str = NAME,
        description: str = "",
        reaction: ReactionPolicy | None = None,
        interject: InterjectPolicy | None = None,
        stop_words: StopWordMatcher | None = None,
        stale_seconds: float = 3.0,
        ghost_state_getter: Callable[[], str] | None = None,
        logger: LoggerItf | None = None,
    ) -> None:
        self._name = name
        self._description = description or (
            "hearing nucleus — UtteranceSignal → ArbitrationPort → wheel Impulse"
        )
        self._reaction = reaction
        self._interject = interject
        self._stop_words = stop_words
        self._adapter = ArbitrationAdapter(stale_seconds=stale_seconds)
        self._ghost_state_getter = ghost_state_getter
        self._logger = logger or get_moss_logger()

        # -- 运行时状态 --
        self._impulse_notify: Callable[[Impulse], None] | None = None
        self._signal_broadcast: Callable[[Signal], None] | None = None
        self._event_loop: asyncio.AbstractEventLoop | None = None
        self._is_running = False

        # -- 每 turn 状态 --
        self._ts_start: float = 0.0
        self._stopped_fast: bool = False
        self._utterance_id: str = ""

        # -- ambient side-buffer(T2,从 FillerAudioNucleus 平移) --
        self._nondeliberate_signals: list[Signal] = []

    # =====================================================================
    # Nucleus ABC
    # =====================================================================

    def name(self) -> str:
        return self._name

    def description(self) -> str:
        return self._description

    def status(self) -> str:
        return ""

    def signals(self) -> list[SignalName]:
        return [UtteranceSignal.signal_name()]

    def is_running(self) -> bool:
        return self._is_running

    def with_bus(
        self,
        signal_broadcast: Callable[[Signal], None],
        impulse_notify: Callable[[Impulse], None],
    ) -> None:
        self._signal_broadcast = signal_broadcast
        self._impulse_notify = impulse_notify
        self._adapter.set_notify(self._on_impulse)

    def _on_impulse(self, impulse: Impulse) -> None:
        """Adapter 产生 impulse → 转发到 mindflow。"""
        if self._impulse_notify:
            self._impulse_notify(impulse)

    # =====================================================================
    # Signal → ArbitrationPort 翻译
    # =====================================================================

    def add_signal(self, signal: Signal) -> None:
        if not self._is_running:
            return

        utt_signal = UtteranceSignal.from_signal(signal)
        if utt_signal is None:
            return
        topic = utt_signal.utterance

        # -- non-deliberate:只进 side-buffer,永不触发 --
        if not utt_signal.deliberate:
            if topic.kind == "final":
                self._nondeliberate_signals.append(signal)
                # 去 stale + 上限裁剪
                self._nondeliberate_signals = [
                    s for s in self._nondeliberate_signals if not s.is_stale()
                ]
                if len(self._nondeliberate_signals) > _NONDELIBERATE_BUFFER_MAX:
                    self._nondeliberate_signals = self._nondeliberate_signals[-_NONDELIBERATE_BUFFER_MAX:]
            return

        # -- 主通道分发 --
        if topic.kind == "started":
            self._on_started(topic)
        elif topic.kind == "partial":
            self._on_partial(topic)
        elif topic.kind == "final":
            self._schedule(self._on_final(topic))
        elif topic.kind == "aborted":
            self._schedule(self._adapter.user_turn_abandoned(
                topic.utterance_id, topic.abort_reason,
            ))

    def _on_started(self, topic: UtteranceTopic) -> None:
        self._ts_start = topic.ts_start
        self._stopped_fast = False
        self._utterance_id = topic.utterance_id
        if self._interject:
            self._interject.reset()
        self._schedule(self._adapter.user_turn_opened(topic.utterance_id))

    def _on_partial(self, topic: UtteranceTopic) -> None:
        if not topic.text:
            return

        # ① 停用词匹配(一轮一次,最高优先)
        if self._stop_words and not self._stopped_fast:
            if self._stop_words.match(topic.text):
                self._stopped_fast = True
                self._schedule(self._adapter.meta_command("stop"))

        # ② 应和决策
        if self._interject and self._utterance_id:
            speaking_seconds = time.time() - self._ts_start
            ghost_state = self._ghost_state_getter() if self._ghost_state_getter else "listening"
            decision = self._interject.decide(
                speaking_seconds=speaking_seconds,
                ghost_state=ghost_state,
            )
            if decision.interject:
                self._schedule(self._adapter.interject(decision.logos))

    async def _on_final(self, topic: UtteranceTopic) -> None:
        # 取消待发应和(FINAL 后不"嗯")
        self._adapter.suppress_by_kind(IntentSlot.INTERJECT)

        # 获取 opening_logos
        opening_logos = ""
        if self._reaction:
            try:
                opening_logos = self._reaction.render(
                    topic.text or "",
                    speaker=topic.speaker_name,
                )
            except Exception:
                self._logger.debug(
                    "Reaction render failed for text=%r → empty logos",
                    topic.text[:50] if topic.text else "",
                )

        # 收集 ambient context
        context: list[UtteranceTopic] = []
        for s in self._nondeliberate_signals:
            ambient_sig = UtteranceSignal.from_signal(s)
            if ambient_sig is not None:
                context.append(ambient_sig.utterance)

        await self._adapter.user_turn_closed(topic, opening_logos, context)

    # -- 调度辅助(HearingNucleus.__aenter__ 设 event_loop) --

    def _schedule(self, coro) -> None:
        """在 nucleus 事件循环上调度协程,不阻塞 add_signal。"""
        if self._event_loop is not None:
            self._event_loop.create_task(coro)

    # =====================================================================
    # 转发给 adapter
    # =====================================================================

    def peek(self, no_stale: bool = True) -> Impulse | None:
        return self._adapter.peek(no_stale)

    def pop_impulse(self, impulse: Impulse) -> None:
        if not self._is_running:
            return
        self._adapter.pop_impulse(impulse)
        # complete pop → 清 ambient side-buffer
        if impulse is not None and impulse.complete:
            self._nondeliberate_signals.clear()

    def suppress(self, suppress_by: Impulse) -> None:
        self._adapter.suppress(suppress_by)

    def clear(self) -> None:
        self._adapter.clear()
        self._nondeliberate_signals.clear()
        self._ts_start = 0.0
        self._stopped_fast = False
        self._utterance_id = ""

    # =====================================================================
    # 生命周期
    # =====================================================================

    async def __aenter__(self) -> Self:
        self._is_running = True
        self._event_loop = asyncio.get_running_loop()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        self._is_running = False
        self._event_loop = None
        self.clear()


# =====================================================================
# NucleusMeta 工厂
# =====================================================================


class HearingNucleusMeta(NucleusMeta):
    """生产 HearingNucleus 的工厂。

    name() 返回 "audio_nucleus",与 FillerAudioNucleusMeta 同名——
    利用 mode manifests 的 dict.update 覆盖默认音频核。
    同时取代 FastCommandNucleusMeta(fast_command_nucleus 槽自然消失,
    HearingNucleus 内部处理停用词)。
    """

    def __init__(
        self,
        *,
        emotion_chan: str = "reachy_mini",
        pin_chan: str = "identity",
    ) -> None:
        self._emotion_chan = emotion_chan
        self._pin_chan = pin_chan

    def name(self) -> str:
        return "audio_nucleus"

    def description(self) -> str:
        return "hearing nucleus — UtteranceSignal → ArbitrationPort → wheel Impulse"

    def signals(self) -> Iterable[type[SignalMeta]]:
        yield UtteranceSignal

    def factory(self, container: IoCContainer) -> Nucleus:
        """从容器组装 HearingNucleus 的全部策略组件。

        所有策略从 ConfigStore 读配置(Phase 4 落地的类型化 ConfigType),
        改配置=改 yml,不重启音频进程。
        """
        from ghoshell_moss.contracts.configs import ConfigStore

        from framework.mindflow.hearing_nucleus.policy import (
            BucketReactionPolicy,
            SubstringStopWordMatcher,
            WordPoolInterjectPolicy,
        )
        from framework.mindflow.hearing_nucleus.policy.reaction.qwen_ollama import (
            QwenReactionClassifier,
        )

        configs = container.force_fetch(ConfigStore)

        # Reaction policy: Qwen 分类 → 桶查表 → CTML logos
        classifier = QwenReactionClassifier(configs)
        reaction = BucketReactionPolicy(
            classifier,
            configs,
            emotion_chan=self._emotion_chan,
            pin_chan=self._pin_chan,
        )

        # Interject policy: 说话时长 + ghost 状态 → 是否应和 + 词
        interject = WordPoolInterjectPolicy(configs)

        # Stop words: 停用词子串匹配
        stop_words = SubstringStopWordMatcher(configs)

        logger = container.force_fetch(LoggerItf)

        return HearingNucleus(
            reaction=reaction,
            interject=interject,
            stop_words=stop_words,
            logger=logger,
        )
