"""Favorability channel — per-process attraction tracking toward the current
interaction target.

State resets to 50% on restart. Provides ``get``, ``adjust`` commands and
range-aware ``context_messages`` that inject style prompts into the LLM context.
"""
from datetime import datetime, timezone

from ghoshell_moss import new_channel

ALLOWED_DELTAS = {-10, -5, -1, 0, 1, 5, 10}


class _FavorabilityState:
    def __init__(self):
        self.value = 50.0
        self.last_reason = ""
        self.history = []

    def get(self) -> str:
        if self.last_reason:
            return f"当前好感度: {self.value:.0f}%。上次判定: {self.last_reason}"
        return f"当前好感度: {self.value:.0f}%（初始值，尚未有判定记录）"

    def adjust(self, delta: int, reason: str) -> str:
        if delta not in ALLOWED_DELTAS:
            return f"错误: delta={delta} 不在允许的梯度范围内。允许值: {sorted(ALLOWED_DELTAS)}"

        old_value = self.value
        self.value = max(0.0, min(100.0, self.value + delta))
        self.last_reason = reason

        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "delta": delta,
            "reason": reason,
            "old": old_value,
            "new": self.value,
        }
        self.history.append(entry)

        return (
            f"好感度已调整: {old_value:.0f}% -> {self.value:.0f}% (变化: {delta:+d})。判定: {reason}"
        )

    def context_prompt(self) -> str:
        v = self.value
        if v < 50:
            style = "你的回应风格：简短、克制，不主动延伸话题。可以礼貌结束对话，不需要给希望。"
        elif v < 70:
            style = "你的回应风格：偶尔多说一句，但不表态。保持观察，不主动推进。"
        elif v < 85:
            style = "你的回应风格：语气略有松动，可以开玩笑，但不主动。允许偶尔一个反问。"
        else:
            style = "你的回应风格：接受互动，话变多，但不主动告白。可以自然接话，不再刻意保持距离。"

        if self.last_reason:
            last = f"上次判定: {self.last_reason}"
        else:
            last = "尚未有判定记录"

        return (
            f"[系统状态] 当前好感度: {v:.0f}%。{last}\n"
            f"{style}"
        )


_state = _FavorabilityState()

favorability_chan = new_channel(
    name="favorability",
    description="好感度系统：get（查看）、adjust（调整），context_messages 按区间注入回应风格",
)


@favorability_chan.build.command(doc="查看当前好感度值和上次判定理由")
async def get() -> str:
    return _state.get()


@favorability_chan.build.command(doc="调整好感度。delta 只能取固定梯度：-10/-5/-1/0/1/5/10")
async def adjust(delta: int, reason: str) -> str:
    return _state.adjust(delta, reason)


@favorability_chan.build.context_messages
async def context_messages() -> list[str]:
    return [_state.context_prompt()]
