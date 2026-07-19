"""SpeakerAttributor 契约套件——声纹归因实现必须满足的不变式。"""
from __future__ import annotations

import numpy as np

from framework.hearing.contracts.speaker import SpeakerAttributor, UtteranceAudio


class SpeakerAttributorContractSuite:
    """子类实现 make_attributor() 与 voice_sample() 即挂上全部用例。"""

    def make_attributor(self) -> SpeakerAttributor:
        raise NotImplementedError

    def voice_sample(self) -> UtteranceAudio:
        """一段足以归因的真实人声(float32 [-1,1])。"""
        raise NotImplementedError

    # —— 不变式 ——

    def test_attribution_has_speaker_id(self):
        """任何归因结果必须携非空 speaker_id(三形态之一:cluster:/person:/unknown)。"""
        attributor = self.make_attributor()
        result = attributor.attribute(self.voice_sample())
        assert result.speaker_id

    def test_too_short_audio_is_unknown(self):
        """质量不足(过短)必须返回 unknown,不得硬归因。"""
        attributor = self.make_attributor()
        tiny = UtteranceAudio(pcm=np.zeros(160, dtype=np.float32), sample_rate=16000)
        result = attributor.attribute(tiny)
        assert result.is_unknown

    def test_same_voice_clusters_together_within_session(self):
        """session 内同一人两段语音必须归到同一 speaker_id(聚类稳定性)。"""
        attributor = self.make_attributor()
        first = attributor.attribute(self.voice_sample())
        second = attributor.attribute(self.voice_sample())
        assert first.speaker_id == second.speaker_id

    def test_reset_session_starts_fresh(self):
        """匿名聚类不跨 session:reset 后归因仍工作,匿名 id 不延续旧 session。"""
        attributor = self.make_attributor()
        before = attributor.attribute(self.voice_sample())
        attributor.reset_session("fresh-session")
        after = attributor.attribute(self.voice_sample())
        assert after.speaker_id
        if before.speaker_id.startswith("cluster:") and after.speaker_id.startswith("cluster:"):
            assert before.speaker_id != after.speaker_id
