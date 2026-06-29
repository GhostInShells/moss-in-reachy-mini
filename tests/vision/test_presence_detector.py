import time

from framework.vision.presence_detector import PresenceDetector, PresenceEvent


# tracks 输入格式：{track_id: (display_label, is_known)}

class TestPresenceDetector:
    def test_person_appeared_after_confirmation(self):
        """连续出现超过 appear_threshold 才触发 appeared"""
        pd = PresenceDetector(appear_threshold=1.0)
        # 第一次看到，不触发
        assert len(pd.update({"t1": ("张三", True)})) == 0
        # 模拟 1.5s 后再次看到，触发 appeared
        pd._first_seen["t1"] = time.monotonic() - 1.5
        events = pd.update({"t1": ("张三", True)})
        assert len(events) == 1
        assert events[0].type == "person_appeared"
        assert events[0].name == "张三"
        assert events[0].track_id == "t1"

    def test_person_appeared_dedup(self):
        """同一 track 只触发一次 appeared"""
        pd = PresenceDetector(appear_threshold=1.0)
        pd.update({"t1": ("张三", True)})
        pd._first_seen["t1"] = time.monotonic() - 1.5
        assert len(pd.update({"t1": ("张三", True)})) == 1
        # 再次调用不触发
        assert len(pd.update({"t1": ("张三", True)})) == 0

    def test_appear_requires_continuous_presence(self):
        """中间断了一帧，出现确认计时器重置"""
        pd = PresenceDetector(appear_threshold=1.0)
        pd.update({"t1": ("张三", True)})
        # 下一帧没人了 → 重置 first_seen
        pd.update({})
        # 再次出现，计时器重新开始
        assert len(pd.update({"t1": ("张三", True)})) == 0  # 还没到阈值

    def test_multiple_people(self):
        pd = PresenceDetector(appear_threshold=1.0)
        pd.update({"t1": ("Alice", True), "t2": ("Bob", True)})
        pd._first_seen["t1"] = time.monotonic() - 1.5
        pd._first_seen["t2"] = time.monotonic() - 1.5
        events = pd.update({"t1": ("Alice", True), "t2": ("Bob", True)})
        assert len(events) == 2
        names = {e.name for e in events}
        assert names == {"Alice", "Bob"}
        track_ids = {e.track_id for e in events}
        assert track_ids == {"t1", "t2"}
        for e in events:
            assert e.type == "person_appeared"

    def test_person_left_after_disappear(self):
        pd = PresenceDetector(disappear_threshold=5.0, appear_threshold=1.0)
        # 出现确认
        pd.update({"t1": ("张三", True)})
        pd._first_seen["t1"] = time.monotonic() - 1.5
        pd.update({"t1": ("张三", True)})
        # 立即消失 — 不触发 left（还在阈值内）
        assert len(pd.update({})) == 0
        # 模拟过去了 6 秒
        pd._seen["t1"] = time.monotonic() - 6.0
        events = pd.update({})
        assert len(events) == 1
        assert events[0].type == "person_left"
        assert events[0].name == "张三"
        assert events[0].track_id == "t1"

    def test_person_left_dedup(self):
        """离开只触发一次"""
        pd = PresenceDetector(disappear_threshold=5.0, appear_threshold=1.0)
        pd.update({"t1": ("张三", True)})
        pd._first_seen["t1"] = time.monotonic() - 1.5
        pd.update({"t1": ("张三", True)})
        pd._seen["t1"] = time.monotonic() - 6.0
        assert len(pd.update({})) == 1
        assert len(pd.update({})) == 0

    def test_reappear_after_left(self):
        """离开后再出现应该触发新的 appeared"""
        pd = PresenceDetector(disappear_threshold=5.0, appear_threshold=1.0)
        # 出现 → 离开
        pd.update({"t1": ("张三", True)})
        pd._first_seen["t1"] = time.monotonic() - 1.5
        pd.update({"t1": ("张三", True)})
        pd._seen["t1"] = time.monotonic() - 6.0
        pd.update({})
        # 再次出现，需要重新确认
        pd.update({"t1": ("张三", True)})
        pd._first_seen["t1"] = time.monotonic() - 1.5
        events = pd.update({"t1": ("张三", True)})
        assert len(events) == 1
        assert events[0].type == "person_appeared"

    def test_no_tracks_no_events(self):
        pd = PresenceDetector()
        assert len(pd.update({})) == 0

    def test_disappear_threshold_not_exceeded(self):
        """消失时间没超过阈值不触发 left"""
        pd = PresenceDetector(disappear_threshold=3.0)
        pd.update({"t1": ("张三", True)})
        pd._first_seen["t1"] = time.monotonic() - 1.5
        pd.update({"t1": ("张三", True)})
        events = pd.update({})
        assert len(events) == 0

    def test_visitor_becoming_known_keeps_presence_state(self):
        """陌生人被识别为已知人：track_id 不变 → 不重新 appeared，仅显示名更新。

        这是 Phase 2 删除 replace_id 的核心动机：以 track_id 为 key 后，
        visitor→known 不再换 key，presence 状态天然延续。
        """
        pd = PresenceDetector(appear_threshold=1.0)
        # 陌生人出现并确认
        pd.update({"t1": ("visitor_0", False)})
        pd._first_seen["t1"] = time.monotonic() - 1.5
        events = pd.update({"t1": ("visitor_0", False)})
        assert len(events) == 1 and events[0].name == "visitor_0"
        # 同一 track_id 被识别为 Alice：不再触发新的 appeared
        events2 = pd.update({"t1": ("Alice", True)})
        assert len(events2) == 0
        # 之后离开时，事件携带最新显示名 Alice 与 is_known
        pd._seen["t1"] = time.monotonic() - 100.0
        left = pd.update({})
        assert len(left) == 1
        assert left[0].type == "person_left"
        assert left[0].name == "Alice"
        assert left[0].is_known is True
        assert left[0].track_id == "t1"


class TestPresenceEvent:
    def test_dataclass_fields(self):
        evt = PresenceEvent("person_appeared", "张三", 123.0, is_known=True, track_id="t1")
        assert evt.type == "person_appeared"
        assert evt.name == "张三"
        assert evt.timestamp == 123.0
        assert evt.is_known is True
        assert evt.track_id == "t1"

    def test_track_id_defaults_empty(self):
        evt = PresenceEvent("gesture_open_palm", "", 1.0)
        assert evt.track_id == ""
