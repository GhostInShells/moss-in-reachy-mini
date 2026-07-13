"""T2-5: primary 说话状态 topic — 压制开放麦的协调信号。

主讲说话会同时进两路麦: Mic Air(primary, 驱动响应)与机载开放麦(ambient,
只进感知)。不压制则主讲每句话在脑内出现两份、一份错标为旁人。粒度 =
**utterance 级**(不是 open→mute 整窗: 对话态内旁人插话必须照常进感知)。

primary listener 每个 utterance 发布一对事件:

- ``started``: SPEECH_STARTED 时发布。``ts`` 是**回溯的开口估计**, 不是发布
  时刻 —— 对话态首句取 mic_open 按键时刻(契约②, ~0ms 零裸奔), 后续句取
  SPEECH_STARTED 时刻减 ``LISTENER_SUPPRESS_LEAD``(默认 1s, 补偿流式 ASR
  首个 partial 的延迟)。
- ``ended``: 该 utterance 识别循环退出时发布(final 落定 / TTS abort /
  mic_mute flush 一律关窗)。

ambient listener 订阅后重建 [started.ts, ended.ts] 区间; 自己的 final 若与
任一区间重叠即整句丢弃(不发 SpeechTopic / SPEECH_FINAL)。结果级丢弃:
ASR 照跑、不动音频流, 窗口一过旁人说话立刻进感知。
"""
import time
from typing import Literal

from pydantic import Field

from ghoshell_moss.core.concepts.topic import TopicModel

__all__ = ["SpeakingStateTopic"]


class SpeakingStateTopic(TopicModel):
    """primary utterance 说话状态(T2-5): started/ended + 回溯 onset 时间戳。"""

    state: Literal["started", "ended"] = Field(description="utterance 状态")
    utterance_id: str = Field(description="utterance ID, started/ended 配对")
    ts: float = Field(
        default_factory=time.time,
        description="started=回溯的开口估计时刻, ended=关窗时刻(epoch 秒)",
    )

    @classmethod
    def topic_type(cls) -> str:
        return "audio/speaking_state"

    @classmethod
    def default_topic_name(cls) -> str:
        return "audio/speaking_state"
