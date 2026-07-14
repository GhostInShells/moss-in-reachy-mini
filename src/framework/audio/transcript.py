"""契约①: 逐字稿上屏 topic(M1 voice-track 横向接口, 字段冻结稿, 只增不改)。

wheel 的 SpeechTopic 只承载 final 且无 kind 字段(extra=ignore, 加了也会被
丢), 所以 partial 上屏走本独立 topic。发布者为 primary/单实例 listener
(``LISTENER_PUBLISH_PARTIALS=0`` 关闭); 消费方为 GUI 字幕与基5 日志 ——
感知链路仍只认 SpeechTopic, 本 topic 纯表现层。

- ``kind=partial``: 同一 utterance 内 seq 递增, text 为**全量替换**
  (不是增量追加, 消费方直接覆盖上一条);
- ``kind=final``: utterance 定稿, 与 SpeechTopic 同时发出, seq 接着 partial 递增。
"""
import time
from typing import Literal

from pydantic import Field

from ghoshell_moss.core.concepts.topic import TopicModel

__all__ = ["TranscriptTopic"]


class TranscriptTopic(TopicModel):
    """逐字稿(契约①): partial 全量替换 + final 定稿, utterance 内 seq 递增。"""

    kind: Literal["partial", "final"] = Field(description="partial=中间稿(全量替换), final=定稿")
    text: str = Field(description="当前全量文本")
    utterance_id: str = Field(description="utterance ID, 同句 partial/final 共享")
    turn_id: str = Field(default="", description="所属开麦窗口 ID(契约②), 窗口外为空")
    channel: str = Field(default="primary", description="来源 listener 角色")
    seq: int = Field(description="utterance 内序号, 单调递增")
    ts: float = Field(default_factory=time.time, description="发布时刻(epoch 秒)")
    ts_start: float = Field(default=0.0, description="utterance 开口时刻(epoch 秒, SPEECH_STARTED)")

    @classmethod
    def topic_type(cls) -> str:
        return "audio/transcript"

    @classmethod
    def default_topic_name(cls) -> str:
        return "audio/transcript"
