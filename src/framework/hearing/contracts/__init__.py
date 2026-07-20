"""稳定契约区——改这里需评审,其他随便改。

层间只经本包通信(topic + abc.ABC),禁止跨层 import。

asr/speaker/audio 契约已迁出:
- audio → .moss_ws/apps/sensors/audio_capture/contracts/(步骤3,音频采集契约)
- asr → .moss_ws/apps/sensors/listener/contracts/asr.py(步骤4,listener-only)
- speaker → src/framework/identity/attribution/contracts.py(步骤4,声纹归因是 identity 子域)
"""
from framework.hearing.contracts.arbitration import ArbitrationPort
from framework.hearing.contracts.policy import (
    HotwordProvider,
    InterjectDecision,
    InterjectPolicy,
    ReactionPolicy,
    StopWordMatcher,
)
from framework.hearing.contracts.signals import UtteranceSignal

__all__ = [
    "ArbitrationPort",
    "ReactionPolicy",
    "InterjectDecision",
    "InterjectPolicy",
    "StopWordMatcher",
    "HotwordProvider",
    "UtteranceSignal",
]

