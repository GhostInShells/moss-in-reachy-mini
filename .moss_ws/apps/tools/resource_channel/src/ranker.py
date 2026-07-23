"""资源搜索排序器。

Searcher/Ranker 分离架构：
  - Ranker 是可插拔的策略接口，负责对候选集打分排序
  - 一期 BM25Ranker（BM25 + jieba 分词）
  - 未来换 embedding 只写新 Ranker，Searcher 和 Channel 接口完全不动
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import jieba
from rank_bm25 import BM25Okapi


@dataclass(slots=True)
class ResourceCandidate:
    """搜索候选 — Ranker 的输入单元。"""

    locator: str
    description: str
    scheme: str
    tags: list[str] = field(default_factory=list)

    @property
    def searchable_text(self) -> str:
        """拼接所有可搜索字段，供分词使用。"""
        parts = [self.description]
        parts.extend(self.tags)
        return " ".join(parts)


@dataclass(slots=True)
class ScoredResource:
    """Ranker 输出 — 带分数的资源。"""

    locator: str
    description: str
    scheme: str
    score: float          # BM25 分数（连续值，0~N），或向量相似度
    match_type: str = "bm25"  # "bm25" | "weighted" | "semantic"


class Ranker(ABC):
    """排序器抽象接口。

    实现 rank(query, candidates) → list[ScoredResource]。
    一期 BM25Ranker，二期 WeightedRanker，三期 EmbeddingRanker。
    """

    @abstractmethod
    def rank(self, query: str, candidates: list[ResourceCandidate]) -> list[ScoredResource]:
        """对候选集打分并降序排列。"""
        ...


# ── 一期：BM25 + jieba ──────────────────────────────────────

class BM25Ranker(Ranker):
    """BM25 + jieba 分词排序器。

    纯统计检索，不依赖模型或 GPU：
      - jieba 对中文 query 和候选 description 分词
      - BM25 计算连续分数（非 0/1 二分）
      - IDF 自动压低高频词权重

    参数（可调）：
      - k1=1.5：词频饱和参数，控制一个词出现多次的边际贡献
      - b=0.75：文档长度归一化（b=1 长文档不受优待，b=0 长度不影响分数）
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self._k1 = k1
        self._b = b

    # ── 公开接口 ──────────────────────────────────────────

    def rank(self, query: str, candidates: list[ResourceCandidate]) -> list[ScoredResource]:
        """对候选集打分，返回降序排列的 ScoredResource 列表。"""
        if not candidates:
            return []

        # 1. 分词
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return self._zero_score_all(candidates)

        # 2. 构建语料库并计算 BM25
        corpus = [self._tokenize(c.searchable_text) for c in candidates]
        bm25 = BM25Okapi(corpus, k1=self._k1, b=self._b)

        # 3. 打分
        scores = bm25.get_scores(query_tokens)

        # 4. 组装结果，降序排列
        results = [
            ScoredResource(
                locator=c.locator,
                description=c.description,
                scheme=c.scheme,
                score=float(scores[i]),
                match_type="bm25",
            )
            for i, c in enumerate(candidates)
        ]
        results.sort(key=lambda r: r.score, reverse=True)
        return results

    # ── 内部 ───────────────────────────────────────────────

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """jieba 分词，默认精确模式。"""
        if not text:
            return []
        return [w.strip() for w in jieba.cut(text) if w.strip()]

    @staticmethod
    def _zero_score_all(candidates: list[ResourceCandidate]) -> list[ScoredResource]:
        """query 分词为空时，所有候选返回 0 分。"""
        return [
            ScoredResource(
                locator=c.locator,
                description=c.description,
                scheme=c.scheme,
                score=0.0,
                match_type="bm25",
            )
            for c in candidates
        ]
