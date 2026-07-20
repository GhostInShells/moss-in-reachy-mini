"""跨进程总线消息——TopicModel 子类。

与 nucleus/signal 不是一层概念:Topic 是进程间总线上流转的消息体,
SpeechTopic 已在 ghoshell_moss.topics.audio 验证此分层;本仓库内
进程间共享的 hearing 相关 Topic 收在此处。
"""
from framework.topics.utterance import UtteranceTopic

__all__ = [
    "UtteranceTopic",
]
