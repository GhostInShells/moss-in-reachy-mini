"""听觉核子包——UtteranceSignal → ArbitrationPort → wheel Impulse 翻译层。

单核 HearingNucleus(一个仲裁域一个核,显式多意图槽)+
arbitration_adapter(ArbitrationPort 的 wheel 实现,所有内部依赖写法的唯一集中文件)。

2026-07-20 hearing-app-migration 步骤5:
- 从 ``framework/hearing/{nuclei/, contracts/{arbitration,signals}.py}`` 迁入。
- 子包内文件:nucleus / arbitration_adapter / arbitration / signal / policy/。
- 顶层 re-export 对外门面类,``policy/`` 子模块不在本 __init__ re-export
  (调用方直引 ``from framework.mindflow.hearing_nucleus.policy import ...``)。
"""
from framework.mindflow.hearing_nucleus.arbitration import ArbitrationPort
from framework.mindflow.hearing_nucleus.arbitration_adapter import (
    ArbitrationAdapter,
    IntentSlot,
)
from framework.mindflow.hearing_nucleus.nucleus import HearingNucleus, HearingNucleusMeta
from framework.mindflow.hearing_nucleus.signal import UtteranceSignal

__all__ = [
    "ArbitrationPort",
    "ArbitrationAdapter",
    "IntentSlot",
    "HearingNucleus",
    "HearingNucleusMeta",
    "UtteranceSignal",
]
