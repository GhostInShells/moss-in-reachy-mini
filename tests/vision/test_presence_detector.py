import time

import pytest

from framework.vision.presence_detector import PresenceDetector, PresenceEvent


class TestPresenceDetector:
    def test_person_appeared(self):
        pd = PresenceDetector()
        events = pd.update({"张三"})
        assert len(events) == 1
        assert events[0].type == "person_appeared"
        assert events[0].name == "张三"

    def test_person_appeared_dedup(self):
        """同一人只触发一次 appeared"""
        pd = PresenceDetector()
        assert len(pd.update({"张三"})) == 1
        # 第二次调用不应再触发
        assert len(pd.update({"张三"})) == 0

    def test_multiple_people(self):
        pd = PresenceDetector()
        events = pd.update({"Alice", "Bob"})
        assert len(events) == 2
        names = {e.name for e in events}
        assert names == {"Alice", "Bob"}
        for e in events:
            assert e.type == "person_appeared"

    def test_person_left_after_disappear(self):
        pd = PresenceDetector()
        # 先出现
        pd.update({"张三"})
        # 立即消失 — 不应该触发 left（还在阈值内）
        assert len(pd.update(set())) == 0
        # 模拟过去了 5 秒
        pd._seen["张三"] = time.monotonic() - 5.0
        events = pd.update(set())
        assert len(events) == 1
        assert events[0].type == "person_left"
        assert events[0].name == "张三"

    def test_person_left_dedup(self):
        """离开只触发一次"""
        pd = PresenceDetector()
        pd.update({"张三"})
        pd._seen["张三"] = time.monotonic() - 5.0
        assert len(pd.update(set())) == 1
        # 再次调用不应再触发
        assert len(pd.update(set())) == 0

    def test_reappear_after_left(self):
        """离开后再出现应该触发新的 appeared"""
        pd = PresenceDetector()
        # 出现 → 离开
        pd.update({"张三"})
        pd._seen["张三"] = time.monotonic() - 5.0
        pd.update(set())
        # 再次出现
        events = pd.update({"张三"})
        assert len(events) == 1
        assert events[0].type == "person_appeared"

    def test_unknown_person_not_tracked(self):
        """未识别的人（name=None）不触发 presence 事件"""
        pd = PresenceDetector()
        # FacePerceiver 传递的 recognized_names 是 {p.name for p in positions if p.is_recognized}
        # 未识别的人不会出现在这个 set 里，所以传空 set 不触发任何事
        assert len(pd.update(set())) == 0

    def test_disappear_threshold_not_exceeded(self):
        """消失时间没超过阈值不触发 left"""
        pd = PresenceDetector(disappear_threshold=3.0)
        pd.update({"张三"})
        # 现在时间就是 now，所以消失不到 3s
        events = pd.update(set())
        assert len(events) == 0


class TestPresenceEvent:
    def test_dataclass_fields(self):
        evt = PresenceEvent("person_appeared", "张三", 123.0)
        assert evt.type == "person_appeared"
        assert evt.name == "张三"
        assert evt.timestamp == 123.0
