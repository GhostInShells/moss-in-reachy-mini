"""listener app 契约区——本 app 内部 ASR 契约。

2026-07-20 hearing-app-migration 步骤4 从 framework/hearing/contracts/asr.py 迁入。
ASR 契约是 listener-only(后端实现 + pipeline 消费都在本 app),
不跨进程共享,故不留在 framework。
"""
from contracts.asr import ASR, ASRResult, TurnDecision, TurnPolicy

__all__ = [
    "ASR",
    "ASRResult",
    "TurnDecision",
    "TurnPolicy",
]
