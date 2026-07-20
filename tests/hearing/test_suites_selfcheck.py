"""套件自检:用最小参考实现证明四套契约套件本身可跑、断言有效。

这里的实现是**套件的被测替身**,不是产品代码——真实现(S0/S1 判停、volc 后端、
ECAPA 归因、wheel adapter)落地时各自子类化对应套件,即获得同一组不变式把关。
"""
from __future__ import annotations

from typing import AsyncIterable

import numpy as np

from ghoshell_moss.contracts.asr import ASR, ASRResult

from framework.hearing.contracts.arbitration import ArbitrationPort
from framework.hearing.contracts.asr import TurnDecision, TurnPolicy
from framework.hearing.contracts.speaker import (
    SpeakerAttribution,
    SpeakerAttributor,
    UtteranceAudio,
)
from framework.hearing.contracts.utterance import UtteranceTopic
from framework.hearing.recognize.turn_policy import SilenceThresholdPolicy

from tests.hearing.suites.arbitration_port_suite import ArbitrationPortContractSuite
from tests.hearing.suites.speaker_attributor_suite import SpeakerAttributorContractSuite
from tests.hearing.suites.streaming_asr_suite import StreamingASRContractSuite
from tests.hearing.suites.turn_policy_suite import TurnPolicyContractSuite


# —— TurnPolicy:最小静音阈值参考(即 S0 的骨架形态)——

class _MinimalSilencePolicy(TurnPolicy):
    def __init__(self, silence_threshold: float = 1.0):
        self._threshold = silence_threshold
        self._held: list[str] = []

    async def on_segment(self, text: str, ts: float) -> TurnDecision:
        self._held.append(text)
        return TurnDecision(complete=False)

    async def on_silence(self, seconds: float) -> TurnDecision:
        if self._held and seconds >= self._threshold:
            text = "".join(self._held)
            self._held.clear()
            return TurnDecision(complete=True, text=text)
        return TurnDecision(complete=False)

    def reset(self) -> None:
        self._held.clear()


class TestTurnPolicySuiteSelfCheck(TurnPolicyContractSuite):
    def make_policy(self) -> TurnPolicy:
        return _MinimalSilencePolicy()


# —— StreamingASR:脚本化后端替身 ——

class _ScriptedASR(ASR):
    async def recognize(self, audio_chunks) -> AsyncIterable[ASRResult]:
        async for _ in audio_chunks:
            pass
        yield ASRResult(text="今天天", is_final=False)
        yield ASRResult(text="今天天气", is_final=True)

    async def close(self) -> None:
        pass


class TestStreamingASRSuiteSelfCheck(StreamingASRContractSuite):
    def make_asr(self) -> ASR:
        return _ScriptedASR()

    async def _chunks(self) -> AsyncIterable[np.ndarray]:
        yield np.zeros(800, dtype=np.int16)

    def speech_chunks(self):
        return self._chunks()

    def expected_keywords(self) -> list[str]:
        return ["天气"]


# —— SpeakerAttributor:按波形指纹聚类的替身 ——

class _FingerprintAttributor(SpeakerAttributor):
    def __init__(self):
        self._session = "s0"
        self._clusters: dict[bytes, int] = {}

    def attribute(self, utterance: UtteranceAudio) -> SpeakerAttribution:
        if utterance.duration < 0.5:
            return SpeakerAttribution.unknown()
        key = utterance.pcm.tobytes()
        idx = self._clusters.setdefault(key, len(self._clusters))
        return SpeakerAttribution(speaker_id=f"cluster:{self._session}:{idx:02d}", score=1.0)

    def reset_session(self, session_id: str | None = None) -> None:
        self._session = session_id or f"s{len(self._clusters) + 1}"
        self._clusters.clear()


class TestSpeakerAttributorSuiteSelfCheck(SpeakerAttributorContractSuite):
    def make_attributor(self) -> SpeakerAttributor:
        return _FingerprintAttributor()

    def voice_sample(self) -> UtteranceAudio:
        rng = np.random.default_rng(42)
        return UtteranceAudio(
            pcm=rng.uniform(-0.5, 0.5, 16000).astype(np.float32), sample_rate=16000,
        )


# —— ArbitrationPort:录调用序的替身 ——

class _RecordingPort(ArbitrationPort):
    def __init__(self):
        self.calls: list[str] = []

    async def user_turn_opened(self, utterance_id: str) -> None:
        self.calls.append(f"opened:{utterance_id}")

    async def user_turn_closed(self, utterance: UtteranceTopic, opening_logos: str, context=()) -> None:
        self.calls.append(f"closed:{utterance.utterance_id}")

    async def user_turn_abandoned(self, utterance_id: str, reason: str) -> None:
        self.calls.append(f"abandoned:{utterance_id}:{reason}")

    async def meta_command(self, cmd: str) -> None:
        self.calls.append(f"meta:{cmd}")

    async def interject(self, logos: str) -> None:
        self.calls.append("interject")


class TestArbitrationPortSuiteSelfCheck(ArbitrationPortContractSuite):
    def make_port(self) -> ArbitrationPort:
        return _RecordingPort()


# -- 真 S0 实现过契约套件(非替身,是产品代码) --

class TestSilenceThresholdPolicy(TurnPolicyContractSuite):
    """S0 判停策略通过契约套件——证明基线实现满足全部不变式。"""

    def make_policy(self) -> TurnPolicy:
        return SilenceThresholdPolicy(silence_threshold=0.1)

    def long_silence_seconds(self) -> float:
        return 0.2  # 加速测试
