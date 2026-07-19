"""识别契约:流式 ASR 后端 + 判停 TurnPolicy(议题3 定稿,design/turn-policy.md)。

架构支点:**后端 final 降格为 segment,TurnPolicy 拼装 turn**。

现状病(对齐表 #11):判停语义长在每个后端里——volc 靠服务端 700ms 静音强切、
funasr 靠 stable-ticks、qwen 靠能量 VAD。换后端 = 换对话节奏。

从此三个后端只是 segment 供应商,对话节奏完全由 TurnPolicy 决定:判"未完"
则持住 segment 与下一段拼接(volc 强切从病变无害),判"完成"则拼接文本作为
整轮 final 放行。判停参数收归一处,换后端不再换节奏。

策略三档可插拔:S0 统一静音阈值(基线/对照组)→ S1 语义自适应阈值(首选)
→ S2 音频原生 EOU 模型(二期)。评测指标:抢话率 × 尾延迟 p50/p90。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import NamedTuple

from ghoshell_moss.contracts.asr import ASR, ASRResult

__all__ = [
    "ASRResult",
    "StreamingASR",
    "TurnDecision",
    "TurnPolicy",
]


class StreamingASR(ASR, ABC):
    """流式 ASR 后端契约——segment 供应商,不做判停。

    继承 wheel ASR(保留不动的正确决断):音频流入,ASRResult 流出,
    is_final=True 的尾包在本架构中语义为 **segment 结束**,不是轮次结束——
    轮次(turn)由 TurnPolicy 拼装。后端不得内置任何"用户说完了"的策略参数。
    """

    def update_context(self, hotwords: list[str]) -> None:
        """注入识别提示热词(专名/术语,来自 policy 层 asr_hotwords.yml +
        PersonRegistry 人名运行时合并)。不支持热词的后端保持默认空实现。"""


class TurnDecision(NamedTuple):
    """TurnPolicy 的单步裁决。

    :param complete: 轮次是否结束。True 则 text 为拼接后的整轮文本,放行 final;
        False 则 TurnPolicy 持住已收 segment,等待与下一段拼接。
    :param text: complete=True 时的整轮文本;否则空串。
    """

    complete: bool
    text: str = ""


class TurnPolicy(ABC):
    """判停契约——判断用户一轮话说完没有,与 ASR 后端无关。

    判早了抢话,判晚了呆滞。纯静音阈值无正确取值(人停顿≠说完,阈值调大=
    全局呆滞),故判停是策略,可分档实现、可评测对比。

    segment 拼接状态收敛在实现内部;pipeline 只与本契约对话。
    silence_timeout 防丢失兜底(2026-07-17 故障学来)是判停语义,归本契约。
    """

    @abstractmethod
    async def on_segment(self, text: str, ts: float) -> TurnDecision:
        """后端吐出一个 segment(=后端 final)。

        灰区实现可走本地 LLM 判完整性(0.6s 硬超时,超时按"完"处理)。
        """

    @abstractmethod
    async def on_silence(self, seconds: float) -> TurnDecision:
        """持续静音通报(pipeline 周期调用,seconds 为距最后活动的累计静音)。

        实现必须包含防丢失兜底:持有未放行 segment 且静音超限时,
        必须以 complete=True 放行,不得让已转写文本静默丢失。
        """

    @abstractmethod
    def reset(self) -> None:
        """清空持住的 segment 与内部状态(轮次放行后/utterance 作废后调用)。"""
