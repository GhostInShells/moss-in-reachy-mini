"""SpeakerAttributor 契约套件自检——最小参考实现证明套件可跑、断言有效。

2026-07-20 hearing-app-migration 步骤4 从 tests/hearing/test_suites_selfcheck.py 拆出。
SpeakerAttributor 契约随 attribution 包迁入 framework/identity/attribution/,
套件随之迁入 tests/identity/suites/。
"""
from __future__ import annotations

import numpy as np

from framework.identity.attribution import (
    SpeakerAttribution,
    SpeakerAttributor,
    UtteranceAudio,
)

from tests.identity.suites.speaker_attributor_suite import SpeakerAttributorContractSuite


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
