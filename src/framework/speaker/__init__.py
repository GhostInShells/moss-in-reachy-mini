"""声纹身份模块(speaker-identity-fusion)。

与 ReachyMini 硬件、ghoshell 框架无关的纯声纹能力:VAD 切句后的单段音频
→ embedding → session 内匿名聚类 + 已登记识别 → SpeakerAttribution。

**重依赖隔离**:本包顶层不导出 ``EcapaEmbeddingBackend``，避免 ``import
framework.speaker`` 拉起 speechbrain/torch。需要真实 backend 时显式::

    from framework.speaker.ecapa_backend import EcapaEmbeddingBackend
"""
from framework.speaker.contracts import (
    UNKNOWN_SPEAKER_ID,
    SpeakerAttribution,
    UtteranceAudio,
)
from framework.speaker.embedding import (
    MIN_VOICED_SEC,
    NullEmbeddingBackend,
    SpeakerEmbeddingBackend,
    trim_to_voiced,
)
from framework.speaker.recognizer import VoiceRecognizer
from framework.speaker.service import SpeakerIdentityService
from framework.speaker.speaker_index import (
    CLUSTER_THRESHOLD,
    VERIFY_THRESHOLD,
    SpeakerIndex,
)
from framework.speaker.voiceprint_repo import (
    InMemoryVoiceprintRepository,
    NullVoiceprintRepository,
    RecognizerVoiceprintRepository,
    VoiceprintProfile,
    VoiceprintRepository,
)

__all__ = [
    "UNKNOWN_SPEAKER_ID",
    "UtteranceAudio",
    "SpeakerAttribution",
    "SpeakerEmbeddingBackend",
    "NullEmbeddingBackend",
    "trim_to_voiced",
    "MIN_VOICED_SEC",
    "SpeakerIndex",
    "CLUSTER_THRESHOLD",
    "VERIFY_THRESHOLD",
    "VoiceRecognizer",
    "VoiceprintRepository",
    "NullVoiceprintRepository",
    "InMemoryVoiceprintRepository",
    "RecognizerVoiceprintRepository",
    "VoiceprintProfile",
    "SpeakerIdentityService",
]
