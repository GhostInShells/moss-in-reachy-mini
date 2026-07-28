"""ArbitrationPort 的 wheel 实现——所有内部依赖写法的唯一集中文件。

发言权(floor)状态机(_held_incomplete_id / _bc_used_id / _bc_impulse)在此有唯一的家;
HearingNucleus 把 pop/suppress 回调转交给它。

四处 wheel 内部依赖写法(location:behavior):

1. filler_audio_nucleus.py:85    → strength=200 压保护窗(barge-in 让位)
2. fast_command_nucleus.py:46    → FATAL interrupt + logos 非空(防 wait_ready 死锁)
3. filler_audio_nucleus.py:383   → 冒 held incomplete id 走 absorb 通道(句中应和)
4. filler_audio_nucleus.py:454   → bc_used_id 撞名 → {id}::final 绕去重

设计定稿:design/arbitration-nucleus.md 结论④⑥。
"""
from __future__ import annotations

import enum
import random
import re
import time
from typing import Callable, Sequence

from ghoshell_moss.contracts.cache import Cache
from ghoshell_moss.core.blueprint.mindflow import (
    Impulse,
    ImpulsePrimitive,
    Priority,
)
from ghoshell_moss.message import Message

from framework.mindflow.hearing_nucleus.arbitration import ArbitrationPort
from framework.topics.hearing import HearingTopic

__all__ = [
    "ArbitrationAdapter",
    "IntentSlot",
]

# -- 硬停确认语表(从 FastCommandNucleus.FAST_COMMANDS 平移) --
# stop 的 logos 必须非空:effort='none' + 空 logos → wait_ready None 预取死锁
# (Ctrl+G 打断曾因此回滚,整机变聋)。确认语禁含停止热词子串(如「停下了」含「停下」)
# ——TTS 回声漏入麦,自触发无限打断回环。
_FAST_COMMANDS: dict[str, dict] = {
    "stop": {
        "logos": ["好。", "好的。", "OK。", "收到。", "嗯，停了。"],
        "hint": "用户喊停",
    },
}

# 让位强度(FillerAudioNucleus._BARGE_IN_STRENGTH):wheel 默认 100,防守方 3s
# 保护窗内 current_strength=110(100×1.1 同源加成),110<110 判负——用户开口被压制。
# 提到 200 → 挑战 220 > 110,保护窗内也能赢。
_BARGE_IN_STRENGTH = 200

_ADAPTER_SOURCE = "hearing_nucleus"

# Cache key: reachy_mini app 在线心跳。host cell 运行时读此 key 决定是否发 Head CTML。
_REACHY_MINI_ONLINE_KEY = "apps/bodies/reachy_mini/online"

# Head 聆听姿态 CTML: 走 set_idle 切 idle mode,不设专用 enter/exit 命令。
# started → set_idle mode="listening", final/aborted → set_idle mode="breathing"。
_HEAD_ENTER_LISTENING = '<apps.bodies_reachy_mini:set_idle mode="listening"/>'
_HEAD_EXIT_LISTENING = '<apps.bodies_reachy_mini:set_idle mode="breathing"/>'

# 应和 logos 中 emotion 自闭合标签:离线时剥掉,只留 <say> 语音。
_EMOTION_TAG_RE = re.compile(r'<apps\.bodies_reachy_mini:emotion\s+[^>]*/>')


class IntentSlot(enum.StrEnum):
    """多意图槽类型——peek 序: meta > interject > utterance。"""
    META = "meta"
    INTERJECT = "interject"
    UTTERANCE = "utterance"


def _make_message(text: str, name: str = "", tag: str = "speech") -> Message:
    """构造一条 speech 消息,对齐 FillerAudioNucleus 的消息格式。"""
    return Message.new(tag, name=name or None).with_content(text)


def _fmt_ago(ts: float) -> str:
    """Unix timestamp → 相对时间字符串。"""
    if not ts:
        return ""
    delta = time.time() - ts
    if delta < 1:
        return "刚刚"
    if delta < 60:
        return f"{delta:.0f}秒前"
    if delta < 3600:
        return f"{delta / 60:.0f}分钟前"
    return f"{delta / 3600:.0f}小时前"


class ArbitrationAdapter(ArbitrationPort):
    """ArbitrationPort 的 wheel 实现。

    多意图槽(peek 序):meta > interject > utterance。
    发言权状态机完整从 FillerAudioNucleus 的三隐式变量平移,行为一字不变。
    """

    def __init__(self, *, stale_seconds: float = 3.0, cache: Cache) -> None:
        # -- 发言权状态(FillerAudioNucleus 三隐式变量) --
        self._held_incomplete_id: str | None = None
        self._bc_used_id: str | None = None
        self._bc_impulse: Impulse | None = None

        # -- 多意图槽 --
        self._utterance_impulse: Impulse | None = None
        self._meta_impulse: Impulse | None = None

        # -- 配置 --
        self._stale_seconds = stale_seconds
        self._cache = cache

        # -- 回调(HearingNucleus.with_bus 注入) --
        self._notify_cb: Callable[[Impulse], None] | None = None

        # -- 冷静期(从 FastCommandNucleus 平移) --
        self._suppress_until: float = 0.0

    @staticmethod
    def _strip_ctml(logos: str) -> str:
        """去掉 CTML 标签和空白,只留纯文本用于 hint。"""
        text = re.sub(r"<[^>]+>", "", logos)
        text = re.sub(r"[-]", "", text)  # PUA emoji
        return text.strip()

    def _opening_hint(self, opening_logos: str) -> str:
        """opening_logos 非空时构造 hint,防止 LLM 重复第一反应。"""
        plain = self._strip_ctml(opening_logos)
        if not plain:
            return ""
        return (
            f"你刚刚已经对用户说了「{plain}」（已通过语音播放）。"
            "接着往下说——你的输出会紧接在这句话后面。"
            "直接从实质内容开始，不要再加任何填充或确认词。"
        )

    # =====================================================================
    # Head 姿态 CTML 辅助
    # =====================================================================

    def _head_enter(self) -> str:
        if not self._cache.get(_REACHY_MINI_ONLINE_KEY):
            return ""
        return '<apps.bodies_reachy_mini:set_idle mode="listening"/>'

    def _head_exit(self) -> str:
        if not self._cache.get(_REACHY_MINI_ONLINE_KEY):
            return ""
        return '<apps.bodies_reachy_mini:set_idle mode="breathing"/>'

    # =====================================================================
    # 总线注入
    # =====================================================================

    def set_notify(self, cb: Callable[[Impulse], None]) -> None:
        self._notify_cb = cb

    # =====================================================================
    # 多意图槽
    # =====================================================================

    def peek(self, no_stale: bool = True) -> Impulse | None:
        """多意图槽:meta > interject > utterance。"""
        # meta slot (最高优先)
        if self._meta_impulse is not None:
            if no_stale and self._meta_impulse.is_stale():
                self._meta_impulse = None
            else:
                return self._meta_impulse

        # bc slot (FillerAudioNucleus.peek 同款 bc 侧槽)
        bc = self._bc_impulse
        if bc is not None:
            if no_stale and bc.is_stale():
                self._bc_impulse = None
            else:
                return bc

        # utterance slot
        if self._utterance_impulse is not None:
            if no_stale and self._utterance_impulse.is_stale():
                self._utterance_impulse = None
            else:
                return self._utterance_impulse

        return None

    # =====================================================================
    # pop / suppress / clear(由 HearingNucleus 转发)
    # =====================================================================

    def pop_impulse(self, impulse: Impulse) -> None:
        """pop 分流:bc 侧槽 / incomplete 记锁 id / complete 清全部状态。

        从 FillerAudioNucleus.pop_impulse 行为平移,一字不变。
        """
        # bc impulse 被 pop(被 attention absorb 或 initial)
        if impulse is not None and impulse is self._bc_impulse:
            if not impulse.is_stale():
                self._bc_used_id = impulse.id
            self._bc_impulse = None
            return

        if impulse is not None:
            if impulse.complete:
                # complete pop → 本句终结,清全部状态
                self._held_incomplete_id = None
                self._bc_impulse = None
                self._bc_used_id = None
            else:
                # incomplete pop → 记锁 id,供 bc 借 id 走 absorb
                self._held_incomplete_id = impulse.id

        # 清对应槽
        if impulse is self._utterance_impulse:
            self._utterance_impulse = None
        elif impulse is self._meta_impulse:
            self._meta_impulse = None
            # 胜利侧冷静期(FastCommandNucleus 同款)
            self._suppress_until = time.monotonic() + 0.5

    def suppress(self, suppress_by: Impulse) -> None:
        """失败侧:只清被压制的槽,保留发言权状态。

        从 FillerAudioNucleus.suppress 行为平移:
        - bc 侧槽被 suppress → 只吞侧槽,绝不动 utterance slot
        - 其余 → 清对应槽
        """
        if self._bc_impulse is not None:
            self._bc_impulse = None
            return
        # 清对应 impulse 槽(不影响发言权状态变量)
        if suppress_by is self._utterance_impulse:
            self._utterance_impulse = None
        elif suppress_by is self._meta_impulse:
            self._meta_impulse = None

    def suppress_by_kind(self, kind: IntentSlot) -> None:
        """按意图类型清槽: HearingNucleus._on_final 用 IntentSlot.INTERJECT 取消待发应和。"""
        if kind == IntentSlot.INTERJECT:
            self._bc_impulse = None
        elif kind == IntentSlot.UTTERANCE:
            self._utterance_impulse = None
        elif kind == IntentSlot.META:
            self._meta_impulse = None

    def clear(self) -> None:
        """排空全部状态。"""
        self._held_incomplete_id = None
        self._bc_used_id = None
        self._bc_impulse = None
        self._utterance_impulse = None
        self._meta_impulse = None
        self._suppress_until = 0.0

    # =====================================================================
    # ArbitrationPort 五方法——每个翻译成 wheel Impulse
    # =====================================================================

    async def user_turn_opened(self, utterance_id: str) -> None:
        """用户开口,发言权被索取 → incomplete impulse,strength=200,interrupt=True。

        从 FillerAudioNucleus._rebuild_impulse incomplete 分支平移。
        logos 携 Head 入聆听姿态 CTML —— Impulse 获得注意力(barge-in)时由
        Articulator 派发到 shell, 替代旧 MicKeyTopic(mic_open) 直触发。
        """
        impulse = Impulse(
            id=utterance_id,
            source=_ADAPTER_SOURCE,
            priority=Priority.WARNING,
            complete=False,
            interrupt=True,
            strength=_BARGE_IN_STRENGTH,
            logos=self._head_enter(),
            stale_timeout=self._stale_seconds,
            description="User started speaking",
        )
        self._utterance_impulse = impulse
        self._held_incomplete_id = utterance_id
        if self._notify_cb:
            self._notify_cb(impulse)

    async def user_turn_closed(
        self,
        utterance: HearingTopic,
        opening_logos: str = "",
        context: Sequence[HearingTopic] = (),
    ) -> None:
        """话轮结束 → complete impulse 携 opening_logos;bc_used_id 撞名则改名。

        从 FillerAudioNucleus._rebuild_impulse complete 分支平移。
        """
        messages = []
        if utterance.text:
            messages.append(_make_message(utterance.text, utterance.speaker_name))
        for ctx_utt in context:
            if ctx_utt.text:
                ago = _fmt_ago(ctx_utt.ts)
                prefix = f"[{ago}] " if ago else ""
                messages.append(_make_message(
                    f"{prefix}{ctx_utt.text}",
                    ctx_utt.speaker_name,
                    tag="ambient_speech",
                ))

        impulse_id = utterance.utterance_id
        trace_id = ""

        # bc_used_id 去重守卫:bc impulse 已借这个 id 被 absorb 过,attention 的
        # _buffered_impulse_ids 去重会把同 id FINAL 静默丢弃 → 改名绕开走 preempt。
        # 从 FillerAudioNucleus._rebuild_impulse bc_used_id 分支平移。
        if self._bc_used_id and impulse_id == self._bc_used_id:
            trace_id = impulse_id
            impulse_id = f"{impulse_id}::final"

        hint = self._opening_hint(opening_logos)
        if context:
            ambient_note = (
                "注意：<ambient_speech> 是你之前听到的环境背景音，"
                "不是用户当前对你说的话。不需要特别关注或回应，但可以引用或现挂。"
            )
            hint = f"{hint}\n{ambient_note}" if hint else ambient_note

        impulse = Impulse(
            id=impulse_id,
            trace_id=trace_id,
            source=_ADAPTER_SOURCE,
            priority=Priority.WARNING,
            complete=True,
            logos=self._head_exit() + opening_logos,
            messages=messages,
            stale_timeout=self._stale_seconds,
            description=f"Speech: {utterance.text[:80]}" if utterance.text else "Speech final",
            hint=hint,
        )

        # 清发言权状态(complete pop 语义)
        self._held_incomplete_id = None
        self._bc_impulse = None
        self._bc_used_id = None
        self._utterance_impulse = impulse

        if self._notify_cb:
            self._notify_cb(impulse)

    async def user_turn_abandoned(self, utterance_id: str, reason: str) -> None:
        """假开口归还发言权 —— 发 command-only impulse 携 Head 退出聆听姿态 CTML。

        user_turn_opened 已发 enter listening, 这里对称归还到 breathing。"""
        impulse = Impulse(
            id=f"{utterance_id}::abandoned",
            source=_ADAPTER_SOURCE,
            priority=Priority.WARNING,
            complete=True,
            stale_timeout=self._stale_seconds,
            description=f"User turn abandoned: {reason}",
        )
        ImpulsePrimitive.command_only(impulse, self._head_exit())
        if self._notify_cb:
            self._notify_cb(impulse)

    async def meta_command(self, cmd: str) -> None:
        """元指令 → FATAL interrupt impulse,logos 非空防 wait_ready 死锁。

        从 FastCommandNucleus.build_impulse 平移。"""
        if cmd != "stop":
            return
        # 冷静期守卫(FastCommandNucleus 同款)
        if time.monotonic() < self._suppress_until:
            return

        entry = _FAST_COMMANDS.get(cmd)
        if entry is None:
            return

        # 构造 FATAL interrupt impulse
        # FastCommandNucleus 用 Impulse.from_signal + ImpulsePrimitive.interrupt;
        # adapter 直接构造等价 impulse(无 signal 来源)。
        impulse = Impulse(
            id=f"stop-{time.monotonic():.0f}",
            source=_ADAPTER_SOURCE,
            priority=Priority.FATAL,
            complete=True,
            interrupt=True,
            stale_timeout=2.0,
            description="Fast command: stop",
        )
        ImpulsePrimitive.interrupt(impulse)

        logos = entry.get("logos")
        if logos:
            impulse.logos = random.choice(logos) if isinstance(logos, list) else logos
        if entry.get("hint"):
            impulse.hint = entry["hint"]

        self._meta_impulse = impulse
        if self._notify_cb:
            self._notify_cb(impulse)

    async def interject(self, logos: str) -> None:
        """应和 → 冒 held_incomplete_id 走 absorb 通道,strength=1。

        从 FillerAudioNucleus._add_backchannel 平移。

        硬约束(错一个就翻车):
        - complete=True:incomplete 的 logos 是死字段;
        - logos 非空:空 logos + effort='none' 触发 wait_ready 死锁;
        - strength=1 非 0:0 在 absorb 判定前被短路成 yielded 进不了门;
        - interrupt=False:应和绝不清场。

        Reachy Mini 离线时剥掉 emotion 标签,保留纯语音应和。
        """
        if not self._held_incomplete_id:
            return

        # Reachy Mini 离线 → 去掉表情 CTML,只留 <say> 语音
        if not self._cache.get(_REACHY_MINI_ONLINE_KEY):
            logos = _EMOTION_TAG_RE.sub("", logos)

        if not logos.strip():
            return

        impulse = Impulse(
            id=self._held_incomplete_id,
            source=_ADAPTER_SOURCE,
            priority=Priority.WARNING,
            complete=True,
            interrupt=False,
            strength=1,
            stale_timeout=1.5,
            description="Backchannel cue",
        )
        ImpulsePrimitive.command_only(impulse, logos)

        self._bc_impulse = impulse
        if self._notify_cb:
            self._notify_cb(impulse)
