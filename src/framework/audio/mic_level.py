"""契约①: 麦克风能量电平 topic(M1 voice-track 横向接口, 字段冻结稿, 只增不改)。

无声的视觉数据流: primary listener 在采集链路上把每个 AudioChunk 已算好的
``meta.rms_db`` 节流到 ~10Hz 发布(零额外计算), 供 GUI 聆听态微动效随音量
脉动。只在「开麦且未静音」窗口内发布(``LISTENER_MIC_LEVEL=0`` 关闭),
静音/窗口外无消息 —— 消费方以「有消息=在听」兜底判活。
"""
import time

from pydantic import Field

from ghoshell_moss.core.concepts.topic import TopicModel

__all__ = ["MicLevelTopic"]


class MicLevelTopic(TopicModel):
    """麦克风能量电平(契约①): ~10Hz rms_db 脉动流。"""

    rms_db: float = Field(description="当前音频块 RMS 电平(dBFS, 负值, 越大越响)")
    turn_id: str = Field(default="", description="所属开麦窗口 ID(契约②)")
    ts: float = Field(default_factory=time.time, description="发布时刻(epoch 秒)")

    @classmethod
    def topic_type(cls) -> str:
        return "audio/mic_level"

    @classmethod
    def default_topic_name(cls) -> str:
        return "audio/mic_level"
