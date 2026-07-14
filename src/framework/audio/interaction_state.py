"""契约③: 交互状态 topic(M1 voice-track 横向接口, 字段冻结稿, 只增不改)。

primary listener 内的状态机是唯一发布者 —— 它同时握有全部输入信号
(契约② mic 按键、ASR SPEECH_STARTED/final、AudioRuntimeTopic TTS 播放态),
在信号源头聚合出一条对表现层友好的单一状态流, 消费方(GUI 聆听态、基5
日志、未来 F1 打断协调)无需各自重演聚合逻辑。

状态集: ``idle`` / ``listening`` / ``thinking`` / ``speaking`` / ``interrupted``。
``interrupted`` 本轮只定义不触发, F1 打断落地时由 ``interrupt`` trigger 接入。

- 状态迁移时发布一条, ``seq`` 递增;
- 心跳(默认 5s, ``INTERACTION_STATE_HEARTBEAT``)重发当前态, **seq 不变** ——
  消费方以 seq 去重, 心跳仅用于迟到订阅者对齐与存活探测。
"""
import time
from typing import Literal

from pydantic import Field

from ghoshell_moss.core.concepts.topic import TopicModel

__all__ = ["InteractionStateTopic"]

InteractionState = Literal["idle", "listening", "thinking", "speaking", "interrupted"]
InteractionTrigger = Literal[
    "mic_open",
    "mic_mute",
    "speech_started",
    "final",
    "tts_started",
    "tts_ended",
    "heartbeat",
    "interrupt",
]


class InteractionStateTopic(TopicModel):
    """交互状态(契约③): 单一状态流 + 迁移触发源 + seq 去重。"""

    state: InteractionState = Field(description="当前交互状态")
    trigger: InteractionTrigger = Field(description="引发本次发布的触发源(heartbeat=同 seq 重发)")
    turn_id: str = Field(default="", description="所属开麦窗口 ID(契约②), 窗口外为空")
    ts: float = Field(default_factory=time.time, description="发布时刻(epoch 秒)")
    seq: int = Field(description="状态迁移序号, 单调递增; 心跳重发保持不变")

    @classmethod
    def topic_type(cls) -> str:
        return "audio/interaction_state"

    @classmethod
    def default_topic_name(cls) -> str:
        return "audio/interaction_state"
