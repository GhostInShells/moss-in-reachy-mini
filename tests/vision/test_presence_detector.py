import time

import pytest

from framework.vision.presence_detector import PresenceDetector, PresenceEvent


class TestPresenceDetector:
    def test_person_appeared_after_confirmation(self):
        """连续出现超过 appear_threshold 才触发 appeared"""
        pd = PresenceDetector(appear_threshold=1.0)
        # 第一次看到，不触发
        assert len(pd.update({"张三"})) == 0
        # 模拟 1.5s 后再次看到，触发 appeared
        pd._first_seen["张三"] = time.monotonic() - 1.5
        events = pd.update({"张三"})
        assert len(events) == 1
        assert events[0].type == "person_appeared"
        assert events[0].name == "张三"

    def test_person_appeared_dedup(self):
        """同一人只触发一次 appeared"""
        pd = PresenceDetector(appear_threshold=1.0)
        pd.update({"张三"})
        pd._first_seen["张三"] = time.monotonic() - 1.5
        assert len(pd.update({"张三"})) == 1
        # 再次调用不触发
        assert len(pd.update({"张三"})) == 0

    def test_appear_requires_continuous_presence(self):
        """中间断了一帧，出现确认计时器重置"""
        pd = PresenceDetector(appear_threshold=1.0)
        pd.update({"张三"})
        # 下一帧没人了 → 重置 first_seen
        pd.update(set())
        # 再次出现，计时器重新开始
        assert len(pd.update({"张三"})) == 0  # 还没到阈值

    def test_multiple_people(self):
        pd = PresenceDetector(appear_threshold=1.0)
        pd.update({"Alice", "Bob"})
        pd._first_seen["Alice"] = time.monotonic() - 1.5
        pd._first_seen["Bob"] = time.monotonic() - 1.5
        events = pd.update({"Alice", "Bob"})
        assert len(events) == 2
        names = {e.name for e in events}
        assert names == {"Alice", "Bob"}
        for e in events:
            assert e.type == "person_appeared"

    def test_person_left_after_disappear(self):
        pd = PresenceDetector(disappear_threshold=5.0, appear_threshold=1.0)
        # 出现确认
        pd.update({"张三"})
        pd._first_seen["张三"] = time.monotonic() - 1.5
        pd.update({"张三"})
        # 立即消失 — 不触发 left（还在阈值内）
        assert len(pd.update(set())) == 0
        # 模拟过去了 6 秒
        pd._seen["张三"] = time.monotonic() - 6.0
        events = pd.update(set())
        assert len(events) == 1
        assert events[0].type == "person_left"
        assert events[0].name == "张三"

    def test_person_left_dedup(self):
        """离开只触发一次"""
        pd = PresenceDetector(disappear_threshold=5.0, appear_threshold=1.0)
        pd.update({"张三"})
        pd._first_seen["张三"] = time.monotonic() - 1.5
        pd.update({"张三"})
        pd._seen["张三"] = time.monotonic() - 6.0
        assert len(pd.update(set())) == 1
        assert len(pd.update(set())) == 0

    def test_reappear_after_left(self):
        """离开后再出现应该触发新的 appeared"""
        pd = PresenceDetector(disappear_threshold=5.0, appear_threshold=1.0)
        # 出现 → 离开
        pd.update({"张三"})
        pd._first_seen["张三"] = time.monotonic() - 1.5
        pd.update({"张三"})
        pd._seen["张三"] = time.monotonic() - 6.0
        pd.update(set())
        # 再次出现，需要重新确认
        pd.update({"张三"})
        pd._first_seen["张三"] = time.monotonic() - 1.5
        events = pd.update({"张三"})
        assert len(events) == 1
        assert events[0].type == "person_appeared"

    def test_unknown_person_not_tracked(self):
        pd = PresenceDetector()
        assert len(pd.update(set())) == 0

    def test_disappear_threshold_not_exceeded(self):
        """消失时间没超过阈值不触发 left"""
        pd = PresenceDetector(disappear_threshold=3.0)
        pd.update({"张三"})
        pd._first_seen["张三"] = time.monotonic() - 1.5
        pd.update({"张三"})
        events = pd.update(set())
        assert len(events) == 0


class TestPresenceEvent:
    def test_dataclass_fields(self):
        evt = PresenceEvent("person_appeared", "张三", 123.0)
        assert evt.type == "person_appeared"
        assert evt.name == "张三"
        assert evt.timestamp == 123.0
