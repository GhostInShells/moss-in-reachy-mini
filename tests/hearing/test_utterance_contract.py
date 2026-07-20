"""话语契约测试:UtteranceTopic 不变式、HearingSpeechTopic 双向兼容、
UtteranceSignal 信号往返。真链路:对手方是 wheel 的 SpeechTopic/Signal 本尊。
"""
from __future__ import annotations

import pytest
from ghoshell_moss.topics.audio import SpeechTopic
from pydantic import ValidationError

from framework.hearing.contracts.signals import UtteranceSignal
from framework.hearing.contracts.utterance import HearingSpeechTopic, UtteranceTopic


class TestUtteranceTopic:
    def test_kind_is_closed_set(self):
        with pytest.raises(ValidationError):
            UtteranceTopic(utterance_id="u1", kind="mumbling")

    def test_speaker_status_defaults_to_skipped(self):
        topic = UtteranceTopic(utterance_id="u1", kind="started")
        assert topic.speaker_status == "skipped"
        assert topic.text == ""

    def test_json_round_trip(self):
        topic = UtteranceTopic(
            utterance_id="u1", kind="final", text="你好", channel="primary",
            speaker_id="person:leo", speaker_status="matched", ts_start=1.0, ts=2.5,
        )
        restored = UtteranceTopic.model_validate_json(topic.model_dump_json())
        assert restored == topic


class TestHearingSpeechTopic:
    def test_topic_type_stays_speech(self):
        """topic_type 不变是双契约方案的前提:hearing final 仍进 wheel 会话窗口。"""
        assert HearingSpeechTopic.topic_type() == "speech"

    def test_wheel_side_restores_via_base_class(self):
        """wheel 侧用基类还原:新字段被安全忽略,不炸不丢基类字段。"""
        h = HearingSpeechTopic(
            text="你好", role="user", channel="primary",
            speaker_status="matched",
        )
        base = SpeechTopic.model_validate(h.model_dump())
        assert base.text == "你好"
        assert base.role == "user"
        assert not hasattr(base, "channel")

    def test_hearing_side_restores_full_fields(self):
        h = HearingSpeechTopic(text="你好", role="user", channel="ambient", speaker_status="anonymous")
        restored = HearingSpeechTopic.model_validate_json(h.model_dump_json())
        assert restored.channel == "ambient"
        assert restored.speaker_status == "anonymous"


class TestUtteranceSignal:
    def test_signal_round_trip(self):
        """to_signal → wheel Signal → from_signal:镜像的 UtteranceTopic 原样归来。"""
        topic = UtteranceTopic(
            utterance_id="u9", kind="partial", text="今天天", channel="primary", ts_start=5.0,
        )
        signal = UtteranceSignal(utterance=topic).to_signal("今天天")
        assert signal.name == "utterance"
        restored = UtteranceSignal.from_signal(signal)
        assert restored is not None
        assert restored.utterance.utterance_id == "u9"
        assert restored.utterance.kind == "partial"
        assert restored.utterance.text == "今天天"

    def test_foreign_signal_is_rejected(self):
        """别家信号还原为 None——按信号名扇出,无 metadata 标记协议。"""
        topic = UtteranceTopic(utterance_id="u1", kind="started")
        signal = UtteranceSignal(utterance=topic).to_signal()
        signal.name = "audio"
        assert UtteranceSignal.from_signal(signal) is None
