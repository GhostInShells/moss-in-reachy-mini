"""单元测试 — ResourceBucket LRU 桶。"""

import pytest

from src.bucket import ResourceBucket, BucketEntry, bucket_context


class TestResourceBucket:
    """ResourceBucket 基本行为测试。"""

    def test_add_and_retrieve(self):
        bucket = ResourceBucket(capacity=20)
        entry = bucket.add(
            "pil-image://ws/moon.jpg", "月夜图", "pil-image", source="search"
        )
        assert bucket.get("pil-image://ws/moon.jpg") is not None
        assert entry.locator == "pil-image://ws/moon.jpg"
        assert entry.description == "月夜图"

    def test_duplicate_add_moves_to_end(self):
        bucket = ResourceBucket(capacity=5)
        bucket.add("a://1", "first", "a")
        bucket.add("b://2", "second", "b")
        # Touch 'first' — should move to end
        bucket.add("a://1", "first-updated", "a")
        entries = bucket.entries()
        assert entries[0].locator == "b://2"  # oldest
        assert entries[1].locator == "a://1"  # newest (was touched)

    def test_lru_eviction(self):
        bucket = ResourceBucket(capacity=3)
        bucket.add("a://1", "one", "a")
        bucket.add("b://2", "two", "b")
        bucket.add("c://3", "three", "c")
        # 桶满，再添加应淘汰最旧的
        bucket.add("d://4", "four", "d")
        assert len(bucket) == 3
        assert bucket.get("a://1") is None  # 最旧的被淘汰
        assert bucket.get("b://2") is not None
        assert bucket.get("c://3") is not None
        assert bucket.get("d://4") is not None

    def test_get_touches_lru(self):
        bucket = ResourceBucket(capacity=3)
        bucket.add("a://1", "one", "a")
        bucket.add("b://2", "two", "b")
        bucket.add("c://3", "three", "c")
        # Touch 'a' → b 变成最旧
        bucket.get("a://1")
        bucket.add("d://4", "four", "d")
        assert bucket.get("b://2") is None  # b 被淘汰
        assert bucket.get("a://1") is not None

    def test_remove(self):
        bucket = ResourceBucket(capacity=5)
        bucket.add("a://1", "one", "a")
        assert bucket.remove("a://1") is True
        assert bucket.remove("a://1") is False
        assert len(bucket) == 0

    def test_flush(self):
        bucket = ResourceBucket(capacity=5)
        bucket.add("a://1", "one", "a")
        bucket.add("b://2", "two", "b")
        bucket.flush()
        assert len(bucket) == 0
        assert not bucket

    def test_entries_order(self):
        bucket = ResourceBucket(capacity=10)
        bucket.add("a://1", "one", "a")
        bucket.add("b://2", "two", "b")
        bucket.add("c://3", "three", "c")
        entries = bucket.entries()
        assert [e.locator for e in entries] == ["a://1", "b://2", "c://3"]

    def test_summaries(self):
        bucket = ResourceBucket(capacity=5)
        bucket.add("pil-image://ws/moon.jpg", "月夜图", "pil-image", source="generated")
        summaries = bucket.summaries()
        assert len(summaries) == 1
        assert "月夜图" in summaries[0]
        assert "pil-image" in summaries[0]
        assert "生成" in summaries[0]

    def test_source_labels(self):
        bucket = ResourceBucket(capacity=5)
        e1 = bucket.add("a://1", "desc", "a", source="search")
        e2 = bucket.add("b://2", "desc", "b", source="generated")
        e3 = bucket.add("c://3", "desc", "c", source="topic")
        assert "搜索匹配" in e1.summary()
        assert "生成" in e2.summary()
        assert "推送" in e3.summary()

    def test_empty_bucket_bool(self):
        assert not ResourceBucket(capacity=5)
        bucket = ResourceBucket(capacity=5)
        bucket.add("a://1", "one", "a")
        assert bucket

    def test_capacity_never_negative(self):
        bucket = ResourceBucket(capacity=2)
        for i in range(10):
            bucket.add(f"a://{i}", f"item {i}", "a")
        assert len(bucket) <= 2


class TestBucketContext:
    """bucket_context 的完整 locator 列表渲染。"""

    def test_lists_full_locators(self):
        bucket = ResourceBucket(capacity=5)
        bucket.add("pil-image://ws/moon.jpg", "月夜图", "pil-image", source="search")
        bucket.add("pil-image://ws/spring.jpg", "", "pil-image", source="discovery")
        text = bucket_context(bucket)
        assert "【最近使用资源】（2/5）" in text
        assert "· pil-image://ws/moon.jpg — 月夜图" in text
        assert "· pil-image://ws/spring.jpg" in text  # 空描述省略

    def test_truncates_long_desc(self):
        long_desc = "一个简洁的未来感科技桌面展示，柔和光线照在白色台面上，左边放着几本书。"
        bucket = ResourceBucket(capacity=5)
        bucket.add("pil-image://ws/f72521ee615b", long_desc, "pil-image", source="search")
        text = bucket_context(bucket, max_desc=10)
        assert "· pil-image://ws/f72521ee615b — " in text
        assert "…" in text

    def test_caps_to_recent_entries(self):
        bucket = ResourceBucket(capacity=20)
        for i in range(15):
            bucket.add(f"pil-image://ws/f{i}.jpg", "", "pil-image", source="discovery")
        text = bucket_context(bucket, max_shown=12)
        assert "共 15 条，仅列最近 12 条" in text
        assert "pil-image://ws/f14.jpg" in text  # 最近的在尾部，最旧的 f0 被截断
        assert "pil-image://ws/f0.jpg" not in text

    def test_empty_bucket(self):
        assert bucket_context(ResourceBucket(capacity=5)) == "【最近使用资源】空"
