"""契约②: 私有麦按键事件 topic(M1 voice-track 横向接口, 字段冻结稿, 只增不改)。

私有麦形态 = 源头静音闸门(Mic Air 物理常开, audio_capture 进程内三态状态机,
静音即断流 audio/pcm/primary —— mic-gate-at-source 前移, 原 listener 侧闸门与
静音心跳废除) + 全局热键双键(mic_open/mic_mute 各一键 + 右 Option PTT, 无状态
双键杜绝单键 toggle 失步; 07-14 翻页笔 HID 直读方案撤销, pynput 热键即真机路径)。
按键 = 身份 + "在对它说"意图的双重声明, 事件即信号:

- ``mic_open``  = 主讲开口 / 对话态入口(~0ms, 不走 ASR 链路), 生成 turn_id
- ``mic_mute``  = "我去对观众说了" / 对话态出口, 关闭 turn_id;
  primary listener 收到后 flush 在途 utterance(强制锁 final、照常派发)

消费方: T3 姿态(open)、GUI 聆听态(open)、T2 压制开放麦(open=首句压制起点)、
primary flush(mute)、基5 日志(全部)。丢 PCM 不再依赖本事件 —— 闸门与状态同
进程, 事件仅作下游通知, 只在闸门边沿发布(mic_open.ts 是 T2-5 onset 锚点)。
turn_id 串联三份契约(语音事件携带、状态迁移引用), 是段落分组的天然单位。

发布者: ``sensors/audio_capture`` 的 mic_gate(pynput 全局热键 + stdin)。
``source`` 字段设计上区分 hid/energy/stub(energy = 能量 onset 为按键失灵时的
兜底), 但下游只认 event 不认 source, 当前发布者统一报 "stub"。
"""
import time
from typing import Literal

from pydantic import Field

from ghoshell_moss.core.concepts.topic import TopicModel

__all__ = ["MicKeyTopic"]


class MicKeyTopic(TopicModel):
    """私有麦按键事件(契约②): mic_open/mic_mute + turn_id。"""

    event: Literal["mic_open", "mic_mute"] = Field(description="按键事件类型")
    source: Literal["hid", "energy", "stub"] = Field(
        default="hid", description="事件来源: hid=按键直读, energy=能量 onset 兜底, stub=测试桩"
    )
    turn_id: str = Field(default="", description="开麦窗口 ID: mic_open 生成、mic_mute 关闭(携带同一 ID)")
    ts: float = Field(default_factory=time.time, description="事件时刻(epoch 秒)")

    @classmethod
    def topic_type(cls) -> str:
        return "audio/mic_key"

    @classmethod
    def default_topic_name(cls) -> str:
        return "audio/mic_key"
