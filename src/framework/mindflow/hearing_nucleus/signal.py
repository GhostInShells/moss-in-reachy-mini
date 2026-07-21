"""听觉信号契约(议题4 定稿,design/arbitration-nucleus.md 结论②)。

单信号:耳朵只说一件事——"一句话正在发生什么"。听觉进程零解读。

否决的两个专用信号(用户推演,理由记录在案):

- MetaCommandSignal 不设:热词匹配进核(ghost 进程),partial 反正流到核,
  匹配是一次字符串查找;热词表随之住进 policy 层,改热词不重启音频进程。
- UtteranceBeatSignal 不设:partial 流本身就是"还在说"的物理证据,核自记
  ts_start 观察 partial 即得说话时长;用户沉默思考时 partial 停发,不会在
  安静里"嗯"一声。

对比旧病:一个 "audio" 信号名靠 metadata 自定义标记塞四种事件,每个监听者
要先挡掉别人的信号。本信号镜像 UtteranceTopic,kind 即事件,无标记协议。
"""
from __future__ import annotations

from ghoshell_moss.core.blueprint.mindflow import Priority, SignalMeta

from framework.topics.utterance import UtteranceTopic

__all__ = [
    "UtteranceSignal",
]


class UtteranceSignal(SignalMeta):
    """唯一听觉信号——UtteranceTopic 的信号总线镜像。

    识别层双发(topic + signal)是 pipeline 广播生命周期的本职;
    HearingNucleus 是本信号的唯一预期消费者。
    partial 全量进总线:每秒几个,wheel 信号通路为此量级设计,无碍。
    """

    utterance: UtteranceTopic
    deliberate: bool = True  # 下游路由：true=打断+回应，false=旁听

    @classmethod
    def signal_name(cls) -> str:
        return "utterance"

    @classmethod
    def priority(cls) -> Priority:
        return Priority.WARNING
