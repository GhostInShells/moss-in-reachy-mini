"""说话人归因——ECAPA 声纹 embedding + 匿名聚类 + 已登记识别。

阶段3 speaker 搬迁：本包是原 ``framework.speaker`` 的归因实现层
（embedding/speaker_index/service/voiceprint_repo/ecapa_backend），
纯数据契约(SpeakerAttribution/UtteranceAudio)移至 hearing/contracts/speaker，
VoiceRecognizer 移至 framework.identity。
"""
from framework.hearing.recognize.attribution.embedding import (
    MIN_VOICED_SEC,
    NullEmbeddingBackend,
    SpeakerEmbeddingBackend,
    trim_to_voiced,
)
from framework.hearing.recognize.attribution.speaker_index import (
    CLUSTER_THRESHOLD,
    VERIFY_THRESHOLD,
    SpeakerIndex,
)
from framework.hearing.recognize.attribution.service import SpeakerIdentityService
from framework.hearing.recognize.attribution.voiceprint_repo import (
    InMemoryVoiceprintRepository,
    NullVoiceprintRepository,
    RecognizerVoiceprintRepository,
    VoiceprintProfile,
    VoiceprintRepository,
)

__all__ = [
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
