"""感知层 —— Utterance 事实 → 仲裁意图声明,薄翻译层。

单核 HearingNucleus(一个仲裁域一个核,显式多意图槽)+
arbitration_adapter(ArbitrationPort 的 wheel 实现,所有内部依赖写法的唯一集中文件)。
落地于阶段5(行为一字不变,纯位置收敛)。详见 design/arbitration-nucleus.md。
"""
from framework.hearing.nuclei.arbitration_adapter import ArbitrationAdapter, IntentSlot
from framework.hearing.nuclei.hearing_nucleus import HearingNucleus, HearingNucleusMeta

__all__ = [
    "ArbitrationAdapter",
    "HearingNucleus",
    "HearingNucleusMeta",
    "IntentSlot",
]
