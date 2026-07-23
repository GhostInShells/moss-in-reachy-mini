"""单元测试 — Ranker 接口 + BM25Ranker。"""

import pytest

from src.ranker import (
    BM25Ranker,
    ResourceCandidate,
    ScoredResource,
)

# 填充候选集使 BM25 IDF 有意义（小语料库 IDF 可能为负）
def _padding(n: int = 10) -> list[ResourceCandidate]:
    return [
        ResourceCandidate(f"pad://{i}", f"填充文档_{i}", "pad")
        for i in range(n)
    ]


class TestBM25Ranker:
    """BM25 + jieba 排序器测试。"""

    def test_empty_candidates(self):
        ranker = BM25Ranker()
        results = ranker.rank("春景图", [])
        assert results == []

    def test_exact_match_scores_highest(self):
        """精确匹配应得分最高，零分项保持输入顺序。"""
        ranker = BM25Ranker()
        candidates = _padding(10) + [
            ResourceCandidate("a://1", "春景图", "pil-image"),
            ResourceCandidate("a://2", "武陵人捕鱼", "local-webm"),
            ResourceCandidate("a://3", "秋天的落叶", "pil-image"),
        ]
        results = ranker.rank("春景图", candidates)
        # 过滤出测试候选项
        test_locs = {r.locator for r in results if r.locator in {"a://1", "a://2", "a://3"}}
        assert test_locs == {"a://1", "a://2", "a://3"}
        # "春景图" 应得分最高
        test_hits = [r for r in results if r.locator in {"a://1", "a://2", "a://3"}]
        assert test_hits[0].locator == "a://1"
        assert test_hits[0].score > 0

    def test_partial_match_scores_less_than_exact(self):
        """部分匹配得分应低于完全匹配。"""
        ranker = BM25Ranker()
        candidates = _padding(10) + [
            ResourceCandidate("a://1", "春景图", "pil-image"),
            ResourceCandidate("a://2", "春日景色图", "pil-image"),
        ]
        results = ranker.rank("春景图", candidates)
        test_hits = [r for r in results if r.locator in {"a://1", "a://2"}]
        assert len(test_hits) == 2
        # "春景图" 精确命中，排第一
        assert test_hits[0].locator == "a://1"
        assert test_hits[0].score > test_hits[1].score

    def test_sorted_descending(self):
        """结果应按分数降序排列。"""
        ranker = BM25Ranker()
        candidates = _padding(20) + [
            ResourceCandidate(f"a://{i}", f"item_{i}_unique", "test")
            for i in range(10)
        ]
        results = ranker.rank("无关查询", candidates)
        for i in range(len(results) - 1):
            assert results[i].score >= results[i + 1].score

    def test_match_type_is_bm25(self):
        ranker = BM25Ranker()
        candidates = _padding(10) + [ResourceCandidate("a://1", "test", "test")]
        results = ranker.rank("test", candidates)
        hit = [r for r in results if r.locator == "a://1"][0]
        assert hit.match_type == "bm25"

    def test_empty_query_returns_zero_scores(self):
        """空的 query 分词后无 token，所有候选给 0 分。"""
        ranker = BM25Ranker()
        candidates = _padding(5) + [
            ResourceCandidate("a://1", "春景图", "pil-image"),
        ]
        results = ranker.rank("", candidates)
        for r in results:
            assert r.score == 0.0

    def test_tags_contribute_to_search(self):
        """tags 应参与分词和 BM25 计算。带匹配 tag 的候选得分更高。"""
        ranker = BM25Ranker()
        candidates = _padding(10) + [
            ResourceCandidate("a://1", "风景", "pil-image", tags=["春天", "桃花"]),
            ResourceCandidate("a://2", "动物", "pil-image", tags=["猫"]),
        ]
        results = ranker.rank("桃花", candidates)
        test_hits = [r for r in results if r.locator in {"a://1", "a://2"}]
        # 带有 "桃花" tag 的候选得分更高
        assert test_hits[0].locator == "a://1"
        assert test_hits[0].score > 0

    def test_long_document_dilutes_score(self):
        """长文档 BM25 分数应被文档长度稀释。短文档中 query token 占比更高。"""
        ranker = BM25Ranker()
        short = "春天景色"
        long = (
            "春天来了万物复苏大地回春景色变得格外美丽"
            "山青了水绿了花开了到处是生机勃勃的景象"
        )
        candidates = _padding(10) + [
            ResourceCandidate("a://1", short, "pil-image"),
            ResourceCandidate("a://2", long, "pil-image"),
        ]
        results = ranker.rank("春天", candidates)
        test_hits = [r for r in results if r.locator in {"a://1", "a://2"}]
        # 短文档中 "春天" 占比高 → 分数更高
        assert test_hits[0].locator == "a://1"
        assert test_hits[0].score > test_hits[1].score

    def test_custom_parameters(self):
        """自定义 k1/b 参数不应报错。"""
        ranker = BM25Ranker(k1=1.2, b=0.5)
        candidates = _padding(5) + [ResourceCandidate("a://1", "test", "test")]
        results = ranker.rank("test", candidates)
        assert len(results) >= 1
