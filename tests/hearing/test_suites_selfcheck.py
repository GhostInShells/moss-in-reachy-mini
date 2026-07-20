"""套件自检:用最小参考实现证明留在 tests/hearing/suites/ 的两套契约套件可跑、断言有效。

这里的实现是**套件的被测替身**,不是产品代码——真实现(wheel adapter、volc 后端)
落地时各自子类化对应套件,即获得同一组不变式把关。

2026-07-20 hearing-app-migration 步骤4 拆分:
- TurnPolicy 套件 + SilenceThresholdPolicy 真实现自检 → listener app tests/test_suites_selfcheck.py
  (TurnPolicy 契约随 recognize 迁入 listener app)
- SpeakerAttributor 套件自检 → tests/identity/test_suites_selfcheck.py
  (SpeakerAttributor 契约随 attribution 迁入 framework/identity/attribution/)
- 本文件只剩 StreamingASR(wheel-level ASR 契约)+ ArbitrationPort(stays in framework/mindflow/hearing_nucleus/)两套。
"""
from __future__ import annotations

from typing import AsyncIterable

import numpy as np

from ghoshell_moss.contracts.asr import ASR, ASRResult

from framework.mindflow.hearing_nucleus import ArbitrationPort
from framework.topics.utterance import UtteranceTopic

from tests.hearing.suites.arbitration_port_suite import ArbitrationPortContractSuite
from tests.hearing.suites.streaming_asr_suite import StreamingASRContractSuite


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
