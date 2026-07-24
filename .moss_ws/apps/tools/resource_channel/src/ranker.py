"""资源搜索排序器。

Searcher/Ranker 分离架构：
  - Ranker 是可插拔的策略接口，负责对候选集打分排序
  - BM25Ranker：BM25 + jieba 分词（一期）
  - EmbeddingRanker：BAAI/bge-small-zh-v1.5 语义向量（二期）
  - HybridRanker：BM25 + Embedding 并行打分混合排序（二期主力）
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import jieba
import numpy as np
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)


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
    match_type: str = "bm25"  # "bm25" | "weighted" | "semantic" | "hybrid"
    stochastic: bool = False  # True = 尾部长尾随机采样，不入桶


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


# ── 二期：Embedding 语义向量排序器 ─────────────────────────────

class EmbeddingRanker(Ranker):
    """语义向量排序器 — BAAI/bge-small-zh-v1.5。

    build(candidates) 预编码全量 description 为归一化向量；
    rank(query, candidates) 对 query 向量化后做 cosine 相似度（dot product）。

    分数范围 0~1（cosine），MIN_COSINE_SCORE=0.3 以下视为不相关。
    模型首次加载需下载 ~100MB，之后常驻内存。
    """

    _MODEL_NAME = "BAAI/bge-small-zh-v1.5"
    _MIN_COSINE_SCORE = 0.3

    def __init__(self, model_name: str = "") -> None:
        self._model_name = model_name or self._MODEL_NAME
        self._model: object | None = None
        self._vectors: dict[str, np.ndarray] = {}  # locator → normalized embedding
        self._ready = False

    @property
    def is_ready(self) -> bool:
        return self._ready

    # ── 公开接口 ──────────────────────────────────────────────

    def build(self, candidates: list[ResourceCandidate]) -> None:
        """预编码全量候选 description。

        启动时调用一次，后续 rank() 直接用缓存向量。
        失败不抛异常，标记 _ready=False，HybridRanker 自动降级。
        """
        if not candidates:
            self._ready = True
            return

        try:
            model = self._load_model()
            texts = [c.searchable_text for c in candidates]
            embeddings = model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            self._vectors = {
                c.locator: np.array(vec, dtype=np.float32)
                for c, vec in zip(candidates, embeddings)
            }
            self._ready = True
            logger.info(
                "EmbeddingRanker: built %d vectors, dim=%d, model=%s",
                len(self._vectors),
                embeddings.shape[1] if len(embeddings.shape) > 1 else 0,
                self._model_name,
            )
        except Exception:
            logger.warning(
                "EmbeddingRanker: failed to build embeddings, will stay inactive",
                exc_info=True,
            )
            self._ready = False
            self._vectors.clear()

    def rank(
        self, query: str, candidates: list[ResourceCandidate]
    ) -> list[ScoredResource]:
        """语义排序 — 只对 build() 已知的 locator 有效。

        不在 _vectors 中的候选返回 score=0.0。
        """
        if not candidates:
            return []

        if not self._ready:
            return [
                ScoredResource(
                    locator=c.locator,
                    description=c.description,
                    scheme=c.scheme,
                    score=0.0,
                    match_type="semantic",
                )
                for c in candidates
            ]

        try:
            model = self._load_model()
            q_vec = np.array(
                model.encode(
                    [query],
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )[0],
                dtype=np.float32,
            )

            results: list[ScoredResource] = []
            for c in candidates:
                vec = self._vectors.get(c.locator)
                score = float(np.dot(q_vec, vec)) if vec is not None else 0.0
                results.append(
                    ScoredResource(
                        locator=c.locator,
                        description=c.description,
                        scheme=c.scheme,
                        score=score,
                        match_type="semantic",
                    )
                )
            results.sort(key=lambda r: r.score, reverse=True)
            return results
        except Exception:
            logger.warning("EmbeddingRanker: rank failed", exc_info=True)
            return [
                ScoredResource(
                    locator=c.locator,
                    description=c.description,
                    scheme=c.scheme,
                    score=0.0,
                    match_type="semantic",
                )
                for c in candidates
            ]

    # ── 内部 ───────────────────────────────────────────────────

    def _load_model(self) -> object:
        """懒加载 sentence-transformers 模型。"""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name)
        return self._model


# ── 混合排序器：BM25 + Embedding ──────────────────────────────

class HybridRanker(Ranker):
    """BM25 + Embedding 并行打分混合排序器。

    对同一批候选并行跑 BM25 和 Embedding，按 locator 对齐后加权合并：
      bm25_cal = clamp(bm25_raw / bm25_scale, 0, 1)
      hybrid   = alpha * bm25_cal + (1-alpha) * emb_raw

    两段式输出：
      - 头部（确定性）：Top head_k 保持纯分数排序
      - 尾部（随机性）：从剩余池 softmax 加权随机采样 tail_k 条
      冷门素材偶尔曝光，但高分仍比低分更可能被选中。

    EmbeddingRanker 未就绪时自动降级为纯 BM25（alpha=1.0）。

    参数（来自 116 条测试用例 × 100 参数组合网格扫描）：
      - alpha=0.6：BM25 占 60% 保精确率，Embedding 占 40% 保召回率
      - bm25_scale=12：BM25≥12 视为"置信匹配"
      - min_score=0.30：hybrid < 0.30 不进入确定性头部
      - head_k=5：确定性头部保留 5 条
      - tail_k=5：随机尾部最多采样 5 条
      - tau=1.0：softmax 温度，越高越均匀
    """

    def __init__(
        self,
        bm25: BM25Ranker | None = None,
        embed: EmbeddingRanker | None = None,
        alpha: float = 0.6,
        bm25_scale: float = 12.0,
        min_score: float = 0.30,
        max_hits: int = 10,
        head_k: int = 5,
        tail_k: int = 5,
        tau: float = 1.0,
    ) -> None:
        self._bm25 = bm25 or BM25Ranker()
        self._embed = embed or EmbeddingRanker()
        self._alpha = alpha
        self._bm25_scale = bm25_scale
        self._min_score = min_score
        self._max_hits = max_hits
        self._head_k = head_k
        self._tail_k = tail_k
        self._tau = tau

    @property
    def embed_ranker(self) -> EmbeddingRanker:
        return self._embed

    def rank(
        self, query: str, candidates: list[ResourceCandidate]
    ) -> list[ScoredResource]:
        """并行打分 + 两段式输出：确定性头部 + 随机尾部。"""
        if not candidates:
            return []

        # 并行打分
        bm25_results = self._bm25.rank(query, candidates)
        embed_results = self._embed.rank(query, candidates)

        # 按 locator 对齐
        bm25_map: dict[str, float] = {r.locator: r.score for r in bm25_results}
        embed_map: dict[str, float] = {r.locator: r.score for r in embed_results}

        # Embedding 未就绪 → 自动降级为纯 BM25
        embed_active = self._embed.is_ready

        merged: list[ScoredResource] = []
        for c in candidates:
            bm25_raw = bm25_map.get(c.locator, 0.0)
            emb_raw = embed_map.get(c.locator, 0.0)

            bm25_cal = min(max(bm25_raw / self._bm25_scale, 0.0), 1.0)
            if embed_active:
                hybrid = self._alpha * bm25_cal + (1 - self._alpha) * emb_raw
                match_type = "hybrid"
            else:
                hybrid = bm25_cal
                match_type = "bm25"

            merged.append(
                ScoredResource(
                    locator=c.locator,
                    description=c.description,
                    scheme=c.scheme,
                    score=round(hybrid, 4),
                    match_type=match_type,
                )
            )

        merged.sort(key=lambda r: r.score, reverse=True)

        # ── 两段式输出 ──
        # 头部：top head_k 中 score >= min_score 的（确定性排序）
        head = [r for r in merged[: self._head_k] if r.score >= self._min_score]
        head_locators = {r.locator for r in head}

        # 尾部：从剩余池中 softmax 加权随机采样
        tail_pool = [r for r in merged if r.locator not in head_locators]
        tail: list[ScoredResource] = []
        if tail_pool and self._tail_k > 0:
            scores = np.array([max(r.score, 0.0) for r in tail_pool])
            if scores.sum() > 0:
                # softmax with temperature
                exp_scores = np.exp(scores / self._tau)
                probs = exp_scores / exp_scores.sum()
                n_sample = min(self._tail_k, len(tail_pool))
                indices = np.random.choice(
                    len(tail_pool), size=n_sample, replace=False, p=probs
                )
                for i in sorted(indices, key=lambda i: tail_pool[i].score, reverse=True):
                    r = tail_pool[i]
                    r.stochastic = True
                    tail.append(r)

        return (head + tail)[: self._max_hits]
