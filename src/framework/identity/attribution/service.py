"""声纹身份服务——薄聚合层。

把 backend(embedding 提取)与 SpeakerIndex(聚类 + 识别)串起来，对外只暴露
一句话能力：给一段 utterance，回答「这是谁说的」。

用法(下游 listener signal)::

    attributor = VoiceprintSpeakerAttributor(EcapaEmbeddingBackend(), session_id="enc_01")
    attr = attributor.attribute(UtteranceAudio(pcm, sample_rate))
    signal.sender = attr.speaker_id   # 把"谁在说话"挂到 signal 上

每次新 encounter 调 ``reset_session`` 重建 index(session cluster 不跨 encounter)。
"""
from __future__ import annotations

import uuid
from typing import Callable, Optional

from framework.identity.attribution.contracts import SpeakerAttribution, SpeakerAttributor, UtteranceAudio
from framework.identity.attribution.embedding import SpeakerEmbeddingBackend
from framework.identity.attribution.speaker_index import SpeakerIndex
from framework.identity.attribution.voiceprint_repo import (
    NullVoiceprintRepository,
    VoiceprintRepository,
)


class VoiceprintSpeakerAttributor(SpeakerAttributor):
    """声纹归因实现。线程不安全，假定单消费者按 utterance 顺序调用。"""

    def __init__(
        self,
        backend: SpeakerEmbeddingBackend,
        repo: VoiceprintRepository | None = None,
        *,
        session_id: str | None = None,
        name_resolver: Callable[[str], Optional[str]] | None = None,
    ) -> None:
        self._backend = backend
        self._repo = repo or NullVoiceprintRepository()
        self._session_id = session_id or _new_session_id()
        self._name_resolver = name_resolver
        self._index = SpeakerIndex(self._session_id, self._repo, name_resolver=name_resolver)

    @property
    def session_id(self) -> str:
        return self._session_id

    def attribute(self, utterance: UtteranceAudio) -> SpeakerAttribution:
        """归属一段 utterance；质量不足(过短/噪声)返回 unknown。"""
        embedding = self._backend.embed(utterance)
        if embedding is None:
            return SpeakerAttribution.unknown()
        return self._index.match(embedding)

    def reset_session(self, session_id: str | None = None) -> None:
        """新 encounter:重建 session 索引(已登记声纹库 repo 保留)。"""
        self._session_id = session_id or _new_session_id()
        self._index = SpeakerIndex(self._session_id, self._repo, name_resolver=self._name_resolver)


def _new_session_id() -> str:
    return f"enc_{uuid.uuid4().hex[:8]}"
