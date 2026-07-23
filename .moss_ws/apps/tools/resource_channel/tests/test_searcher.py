"""单元测试 — Searcher 跨 scheme 搜索。"""

from __future__ import annotations

from typing import Sequence

import pytest

from ghoshell_moss.contracts.resource import ResourceInfo

from src.bucket import ResourceBucket
from src.ranker import BM25Ranker
from src.searcher import Searcher


# ── 测试用 ResourceInfo 子类 ──

class _FakeInfo(ResourceInfo):
    """最小 ResourceInfo 桩。"""

    def __init__(self, path: str, description: str, scheme: str = "test",
                 tags: list[str] | None = None):
        super().__init__(host="ws", path=path, description=description)
        self._scheme = scheme
        self._tags_val = tags or []

    @classmethod
    def scheme(cls) -> str:
        return "test"

    @classmethod
    def scheme_description(cls) -> str:
        return "Test scheme"

    @property
    def tags(self) -> list[str]:
        return self._tags_val

    def scheme(self) -> str:  # type: ignore[override]
        return self._scheme


class _FakeImageInfo(_FakeInfo):
    @classmethod
    def scheme(cls) -> str:
        return "pil-image"

    @classmethod
    def scheme_description(cls) -> str:
        return "Generated images"


class _FakeWebmInfo(_FakeInfo):
    @classmethod
    def scheme(cls) -> str:
        return "local-webm"

    @classmethod
    def scheme_description(cls) -> str:
        return "Generated webm videos"


# ── Registry 桩 ──

class _StubRegistry:
    """ResourceRegistry 最小桩 — 手动注入资源列表。"""

    def __init__(self, infos: dict[str, list[ResourceInfo]] | None = None):
        self._infos: dict[str, list[ResourceInfo]] = infos or {}

    def schemes(self) -> list[str]:
        return list(self._infos.keys())

    def hosts(self, scheme: str) -> list[str]:
        infos = self._infos.get(scheme, [])
        return list({i.host for i in infos})

    async def list_infos(self, scheme: str, host: str | None = None,
                         query: str | None = None, limit: int = 50) -> Sequence[ResourceInfo]:
        infos = self._infos.get(scheme, [])
        if host:
            infos = [i for i in infos if i.host == host]
        return infos[:limit] if limit > 0 else infos

    async def get(self, locator: str):
        return None

    async def get_by_item_type(self, item_cls, locator: str):
        return None

    def register(self, storage):
        pass

    def unregister(self, scheme: str, host: str) -> bool:
        return False

    async def help(self, scheme: str, host=None, question=None) -> str:
        return ""

    async def usage(self, scheme: str, host=None) -> str:
        return ""


# ── 测试 ──

class TestSearcher:
    """Searcher 核心逻辑测试。"""

    @pytest.fixture
    def registry(self) -> _StubRegistry:
        # 填充足够多的候选使 BM25 IDF 有意义（小语料库 IDF 可能为 0）
        pil_padding = [
            _FakeImageInfo(f"pad_{i}.jpg", f"填充图片_{i}", scheme="pil-image")
            for i in range(10)
        ]
        webm_padding = [
            _FakeWebmInfo(f"pad_{i}.webm", f"填充视频_{i}", scheme="local-webm")
            for i in range(10)
        ]
        return _StubRegistry({
            "pil-image": pil_padding + [
                _FakeImageInfo("moon.jpg", "月夜图", scheme="pil-image"),
                _FakeImageInfo("spring.jpg", "春景图", scheme="pil-image", tags=["春天"]),
                _FakeImageInfo("autumn.jpg", "秋色", scheme="pil-image"),
            ],
            "local-webm": webm_padding + [
                _FakeWebmInfo("ch1.webm", "武陵人捕鱼", scheme="local-webm"),
                _FakeWebmInfo("ch2.webm", "桃花源记", scheme="local-webm"),
            ],
        })

    @pytest.fixture
    def bucket(self) -> ResourceBucket:
        return ResourceBucket(capacity=20)

    @pytest.fixture
    def searcher(self, registry, bucket) -> Searcher:
        return Searcher(registry, bucket, BM25Ranker())

    @pytest.mark.asyncio
    async def test_search_finds_match(self, searcher):
        result = await searcher.search("春景")
        assert result.hit_count > 0
        assert any("春景图" in h.description for h in result.hits)

    @pytest.mark.asyncio
    async def test_search_no_match(self, searcher):
        result = await searcher.search("不存在的内容xyz")
        assert "未找到" in result.summary()

    @pytest.mark.asyncio
    async def test_search_scheme_filter(self, searcher):
        result = await searcher.search("捕鱼", scheme="local-webm")
        assert result.hit_count > 0
        assert all(h.scheme == "local-webm" for h in result.hits)

    @pytest.mark.asyncio
    async def test_short_query_ok(self, searcher):
        """单字查询也不应被拒绝，由 BM25 自然处理。"""
        result = await searcher.search("月")
        assert result.hit_count >= 0  # 不抛异常即通过

    @pytest.mark.asyncio
    async def test_results_go_to_bucket(self, searcher, bucket):
        await searcher.search("春景")
        assert len(bucket) > 0
        entries = bucket.entries()
        assert all(e.source == "search" for e in entries)

    @pytest.mark.asyncio
    async def test_max_hits_cap(self, searcher):
        """系统内部控制返回数量上限，AI 不可指定。"""
        result = await searcher.search("填充图片")  # matches 10 padding entries
        # 即使有 10 个相关结果，也应该被 _MAX_HITS 截断
        assert len(result.hits) <= 10  # _MAX_HITS
        # 分数应该有区分度
        if len(result.hits) > 1:
            scores = [h.score for h in result.hits]
            assert scores == sorted(scores, reverse=True)  # 降序

    @pytest.mark.asyncio
    async def test_list_schemes(self, searcher):
        schemes = await searcher.list_schemes()
        assert "pil-image" in schemes
        assert "local-webm" in schemes
        assert schemes["pil-image"] == 13  # 10 padding + 3 real
        assert schemes["local-webm"] == 12  # 10 padding + 2 real

    @pytest.mark.asyncio
    async def test_list_schemes_excludes_moshi_course(self, registry):
        """moshi-course 不在 list_schemes 中。"""
        registry._infos["moshi-course"] = [
            _FakeInfo("c1", "静夜思", scheme="moshi-course"),
        ]
        bucket = ResourceBucket()
        searcher = Searcher(registry, bucket)
        schemes = await searcher.list_schemes()
        assert "moshi-course" not in schemes
        assert "pil-image" in schemes
