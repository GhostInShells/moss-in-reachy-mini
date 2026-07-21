"""话语契约测试:HearingTopic 不变式、HearingSignal 信号往返。
真链路:对手方是 wheel 的 SpeechTopic/Signal 本尊。
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from framework.mindflow.hearing_nucleus.signal import HearingSignal
from framework.topics.hearing import HearingTopic


class TestHearingTopic:
    def test_kind_is_closed_set(self):
        with pytest.raises(ValidationError):
            HearingTopic(utterance_id="u1", kind="mumbling")

    def test_speaker_status_defaults_to_skipped(self):
        topic = HearingTopic(utterance_id="u1", kind="started")
        assert topic.speaker_status == "skipped"
        assert topic.text == ""

    def test_json_round_trip(self):
        topic = HearingTopic(
            utterance_id="u1", kind="final", text="你好", source="primary",
            speaker_id="person:leo", speaker_status="matched", ts_start=1.0, ts=2.5,
        )
        restored = HearingTopic.model_validate_json(topic.model_dump_json())
        assert restored == topic


class TestHearingSignal:
    def test_signal_round_trip(self):
        """to_signal → wheel Signal → from_signal:镜像的 HearingTopic 原样归来。"""
        topic = HearingTopic(
            utterance_id="u9", kind="partial", text="今天天", source="primary", ts_start=5.0,
        )
        signal = HearingSignal(hearing=topic).to_signal("今天天")
        assert signal.name == "utterance"
        restored = HearingSignal.from_signal(signal)
        assert restored is not None
        assert restored.hearing.utterance_id == "u9"
        assert restored.hearing.kind == "partial"
        assert restored.hearing.text == "今天天"

    def test_foreign_signal_is_rejected(self):
        """别家信号还原为 None——按信号名扇出,无 metadata 标记协议。"""
        topic = HearingTopic(utterance_id="u1", kind="started")
        signal = HearingSignal(hearing=topic).to_signal()
        signal.name = "audio"
        assert HearingSignal.from_signal(signal) is None
