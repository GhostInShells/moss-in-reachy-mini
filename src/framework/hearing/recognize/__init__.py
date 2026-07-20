"""识别层【进程2】—— PCM → 事实(文本/说话人/时刻),不含任何策略。

核心是 UtterancePipeline 单状态机(千行 main 的正确形态,议题6):
空闲 → 听写中(逐 partial 广播)→ 收尾(TurnPolicy 判停 + attribution 声纹)
→ 双发 UtteranceTopic + UtteranceSignal → 空闲。
落地于阶段3(唯一真正的重写,录音 fixture 做迁移等价性验证)。
详见 design/recognize-pipeline.md。
"""
from framework.hearing.recognize.pipeline import ChunkReader, UtterancePipeline
from framework.hearing.recognize.turn_policy import AdaptiveThresholdPolicy, SilenceThresholdPolicy

__all__ = [
    "UtterancePipeline",
    "ChunkReader",
    "SilenceThresholdPolicy",
    "AdaptiveThresholdPolicy",
]
