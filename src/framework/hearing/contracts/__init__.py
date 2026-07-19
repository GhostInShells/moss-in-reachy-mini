"""稳定契约区——改这里需评审,其他随便改。

层间只经本包通信(topic + abc.ABC),禁止跨层 import。
"""
from framework.hearing.contracts.arbitration import ArbitrationPort
from framework.hearing.contracts.asr import ASRResult, StreamingASR, TurnDecision, TurnPolicy
from framework.hearing.contracts.audio import PcmChunk, PcmFormat, pack_chunk_v2, unpack_chunk_v2
from framework.hearing.contracts.policy import (
    HotwordProvider,
    InterjectDecision,
    InterjectPolicy,
    ReactionPolicy,
    StopWordMatcher,
)
from framework.hearing.contracts.signals import UtteranceSignal
from framework.hearing.contracts.speaker import SpeakerAttribution, SpeakerAttributor, UtteranceAudio
from framework.hearing.contracts.utterance import HearingSpeechTopic, UtteranceTopic

__all__ = [
    "ArbitrationPort",
    "ASRResult",
    "StreamingASR",
    "TurnDecision",
    "TurnPolicy",
    "PcmChunk",
    "PcmFormat",
    "pack_chunk_v2",
    "unpack_chunk_v2",
    "ReactionPolicy",
    "InterjectDecision",
    "InterjectPolicy",
    "StopWordMatcher",
    "HotwordProvider",
    "UtteranceSignal",
    "SpeakerAttribution",
    "SpeakerAttributor",
    "UtteranceAudio",
    "HearingSpeechTopic",
    "UtteranceTopic",
]
