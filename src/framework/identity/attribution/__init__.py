"""说话人归因——ECAPA 声纹 embedding + 匿名聚类 + 已登记识别。

原 ``framework.speaker`` 的归因实现层(embedding/speaker_index/service/
voiceprint_repo/ecapa_backend)+ 纯数据契约(SpeakerAttribution/UtteranceAudio),
2026-07-20 hearing-app-migration 步骤4 从 framework/hearing/ 收编进 framework/identity/。
声纹归因是 listener(实时归属)与 enroll 工具(离线注册)的共享领域,不专属 listener。
"""
from framework.identity.attribution.contracts import (
    SpeakerAttribution,
    SpeakerAttributor,
    UtteranceAudio,
    UNKNOWN_SPEAKER_ID,
)
from framework.identity.attribution.embedding import (
    MIN_VOICED_SEC,
    NullEmbeddingBackend,
    SpeakerEmbeddingBackend,
    trim_to_voiced,
)
from framework.identity.attribution.service import SpeakerIdentityService
from framework.identity.attribution.speaker_index import (
    CLUSTER_THRESHOLD,
    VERIFY_THRESHOLD,
    SpeakerIndex,
)
from framework.identity.attribution.voiceprint_repo import (
    InMemoryVoiceprintRepository,
    NullVoiceprintRepository,
    RecognizerVoiceprintRepository,
    VoiceprintProfile,
    VoiceprintRepository,
)

__all__ = [
    "SpeakerAttribution",
    "SpeakerAttributor",
    "UtteranceAudio",
    "UNKNOWN_SPEAKER_ID",
    "MIN_VOICED_SEC",
    "NullEmbeddingBackend",
    "SpeakerEmbeddingBackend",
    "trim_to_voiced",
    "CLUSTER_THRESHOLD",
    "VERIFY_THRESHOLD",
    "SpeakerIndex",
    "SpeakerIdentityService",
    "InMemoryVoiceprintRepository",
    "NullVoiceprintRepository",
    "RecognizerVoiceprintRepository",
    "VoiceprintProfile",
    "VoiceprintRepository",
]
