"""识别层【listener app 内】—— PCM → 事实(文本/说话人/时刻),不含任何策略。

核心是 UtterancePipeline 单状态机:空闲 → 听写中(逐 partial 广播)→ 收尾
(TurnPolicy 判停 + attribution 声纹)→ 双发 UtteranceTopic + UtteranceSignal → 空闲。

2026-07-20 hearing-app-migration 步骤4 从 framework/hearing/recognize/ 迁入 listener app。
attribution/(声纹归因)未随迁——进 framework/identity/attribution/,与 enroll 工具共享。
"""
from recognize.pipeline import ChunkReader, UtterancePipeline
from recognize.turn_policy import AdaptiveThresholdPolicy, SilenceThresholdPolicy

__all__ = [
    "UtterancePipeline",
    "ChunkReader",
    "SilenceThresholdPolicy",
    "AdaptiveThresholdPolicy",
]
