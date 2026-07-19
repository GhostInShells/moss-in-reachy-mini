"""说话人归因契约——audio → (speaker_id, embedding, score)。

speaker 域是 identity 扩展点 Recognizer 的声音模态实现者,按"实现归属能力域,
契约归属被扩展方"原则将迁入 recognize/attribution(阶段3)。数据类型
UtteranceAudio / SpeakerAttribution 暂居 framework.speaker.contracts(纯数据,
零框架依赖),随阶段3 迁移搬家至此。
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from framework.speaker.contracts import SpeakerAttribution, UtteranceAudio

__all__ = [
    "SpeakerAttribution",
    "UtteranceAudio",
    "SpeakerAttributor",
]


class SpeakerAttributor(ABC):
    """一段 utterance 音频 → 说话人归属。

    实现约束(保留不动的正确决断):ECAPA 共享+锁串行+超时降级——
    归因不得阻塞 utterance final 放行,超时按 skipped 处理。
    """

    @abstractmethod
    def attribute(self, utterance: UtteranceAudio) -> SpeakerAttribution:
        """归因。质量不足(过短/噪声)返回 SpeakerAttribution.unknown()。"""

    @abstractmethod
    def reset_session(self, session_id: str | None = None) -> None:
        """重开 session:匿名聚类与 cluster 身份绑定不跨 encounter。"""
