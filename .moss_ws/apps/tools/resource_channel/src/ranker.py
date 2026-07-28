"""资源搜索排序器。

Searcher/Ranker 分离架构：
  - Ranker 是可插拔的策略接口，负责对候选集打分排序
  - BM25Ranker：BM25 + jieba 分词（一期）
  - EmbeddingRanker：BAAI/bge-small-zh-v1.5 语义向量（二期）
  - HybridRanker：BM25 + Embedding 并行打分混合排序（二期主力）
"""

from __future__ import annotations

import logging
import os
import time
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

    # 本地路径模式下必须存在的文件（用于校验和解压后完整性自查）
    _REQUIRED_FILES = (
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "modules.json",
        "sentence_bert_config.json",
        "1_Pooling/config.json",
    )

    def __init__(self, model_name: str = "", model_path: str = "") -> None:
        self._model_name = model_name or self._MODEL_NAME
        # 优先级：构造参数 > 环境变量 BGE_MODEL_PATH > 空（走 HF 自动发现）
        self._model_path = model_path or os.environ.get("BGE_MODEL_PATH", "")
        self._model: object | None = None
        self._vectors: dict[str, np.ndarray] = {}  # locator → normalized embedding
        self._ready = False

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def model_source(self) -> str:
        """模型加载来源，供启动日志使用。"""
        if not self._model:
            return "not_loaded"
        if self._model_path:
            return f"local_path ({self._model_path})"
        if self._is_cached():
            return "hf_cache (offline)"
        return "hf_download"

    # ── 公开接口 ──────────────────────────────────────────────

    def build(self, candidates: list[ResourceCandidate]) -> None:
        """预编码全量候选 description。

        启动时调用一次，后续 rank() 直接用缓存向量。
        失败不抛异常，标记 _ready=False，HybridRanker 自动降级。
        """
        if not candidates:
            self._ready = True
            return

        t0 = time.monotonic()
        try:
            t1 = time.monotonic()
            model = self._load_model()
            load_sec = time.monotonic() - t1

            texts = [c.searchable_text for c in candidates]
            t2 = time.monotonic()
            embeddings = model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            encode_sec = time.monotonic() - t2

            self._vectors = {
                c.locator: np.array(vec, dtype=np.float32)
                for c, vec in zip(candidates, embeddings)
            }
            self._ready = True
            logger.info(
                "EmbeddingRanker.build: OK — %d vectors, dim=%d, "
                "load=%.1fs encode=%.1fs total=%.1fs, model=%s",
                len(self._vectors),
                embeddings.shape[1] if len(embeddings.shape) > 1 else 0,
                load_sec,
                encode_sec,
                time.monotonic() - t0,
                self._model_name,
            )
        except Exception:
            logger.warning(
                "EmbeddingRanker.build: FAILED after %.1fs, will stay inactive",
                time.monotonic() - t0,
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

    # ── 公开工具 ───────────────────────────────────────────────

    @staticmethod
    def validate_model_dir(path: str) -> tuple[bool, list[str]]:
        """检查本地模型目录是否完整。

        :return: (是否完整, 缺失文件列表)
        """
        missing: list[str] = []
        for fname in EmbeddingRanker._REQUIRED_FILES:
            fp = os.path.join(path, fname)
            if not os.path.isfile(fp):
                missing.append(fname)
        if missing:
            logger.warning(
                "validate_model_dir '%s': %d/%d files MISSING: %s",
                path,
                len(missing),
                len(EmbeddingRanker._REQUIRED_FILES),
                ", ".join(missing),
            )
        else:
            logger.info(
                "validate_model_dir '%s': all %d files present",
                path,
                len(EmbeddingRanker._REQUIRED_FILES),
            )
        return len(missing) == 0, missing

    @staticmethod
    def discover_cache_path(model_name: str = "") -> str | None:
        """发现 HF 缓存中模型的 snapshot 路径，供打包分享使用。

        返回 snapshot 目录的绝对路径，未缓存则返回 None。
        """
        name = model_name or EmbeddingRanker._MODEL_NAME
        try:
            from huggingface_hub import try_to_load_from_cache
        except ImportError:
            logger.warning("discover_cache_path: huggingface_hub not installed")
            return None

        # try_to_load_from_cache 返回某个关键文件的缓存路径
        path = try_to_load_from_cache(name, "config.json")
        if path is None:
            logger.info("discover_cache_path: '%s' not cached", name)
            return None

        # path 形如 .../snapshots/<hash>/config.json，取其父目录
        snap_dir = os.path.dirname(path)
        logger.info("discover_cache_path: '%s' → %s", name, snap_dir)
        return snap_dir

    # ── 内部 ───────────────────────────────────────────────────

    def _load_model(self) -> object:
        """懒加载 sentence-transformers 模型。

        加载策略（按优先级）：
          1. 本地路径（构造参数 model_path / 环境变量 BGE_MODEL_PATH）
             → 离线加载，跳过所有 HF 网络检查，适用于同事间离线传递模型
          2. HF 缓存命中 → 离线加载（local_files_only=True），零网络开销
          3. HF 缓存缺失 → 在线下载（首次使用 / 模型升级时）
          4. 任何路径失败 → 抛异常，由 build() 捕获并降级为 BM25-only
        """
        if self._model is not None:
            return self._model

        from sentence_transformers import SentenceTransformer

        t_start = time.monotonic()

        # ── 路径 1：本地模型目录 ──
        if self._model_path:
            logger.info(
                "EmbeddingRanker._load_model: local_path='%s'",
                self._model_path,
            )
            ok, missing = self.validate_model_dir(self._model_path)
            if not ok:
                raise FileNotFoundError(
                    f"Model directory '{self._model_path}' is incomplete: "
                    f"missing {missing}"
                )

            t_load = time.monotonic()
            self._model = SentenceTransformer(
                self._model_path,
                local_files_only=True,
            )
            elapsed = time.monotonic() - t_load
            logger.info(
                "EmbeddingRanker._load_model: local_path load OK "
                "(%.1fs, total %.1fs, path=%s)",
                elapsed,
                time.monotonic() - t_start,
                self._model_path,
            )
            return self._model

        # ── 路径 2/3：HF 自动发现 ──
        if self._is_cached():
            # ── 离线路径：模型已缓存 ──
            logger.info(
                "EmbeddingRanker._load_model: cache HIT for %s → OFFLINE path",
                self._model_name,
            )
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

            t_load = time.monotonic()
            try:
                self._model = SentenceTransformer(
                    self._model_name,
                    local_files_only=True,
                )
                elapsed = time.monotonic() - t_load
                logger.info(
                    "EmbeddingRanker._load_model: offline load OK (%.1fs, total %.1fs)",
                    elapsed,
                    time.monotonic() - t_start,
                )
            except Exception:
                elapsed = time.monotonic() - t_load
                logger.error(
                    "EmbeddingRanker._load_model: offline load FAILED after %.1fs "
                    "(cache may be corrupt or incomplete)",
                    elapsed,
                    exc_info=True,
                )
                raise
        else:
            # ── 在线路径：模型未缓存，尝试下载 ──
            logger.info(
                "EmbeddingRanker._load_model: cache MISS for %s → ONLINE download",
                self._model_name,
            )
            t_load = time.monotonic()
            try:
                self._model = SentenceTransformer(self._model_name)
                elapsed = time.monotonic() - t_load
                logger.info(
                    "EmbeddingRanker._load_model: online download OK (%.1fs, total %.1fs)",
                    elapsed,
                    time.monotonic() - t_start,
                )
            except Exception:
                elapsed = time.monotonic() - t_load
                logger.error(
                    "EmbeddingRanker._load_model: online download FAILED after %.1fs",
                    elapsed,
                    exc_info=True,
                )
                raise

        return self._model

    @staticmethod
    def _is_cached() -> bool:
        """检查模型是否已在本地缓存（不触发网络请求）。

        同时记录缓存详情便于排查"不同电脑不同表现"的问题。
        """
        try:
            from huggingface_hub import try_to_load_from_cache
        except ImportError:
            logger.warning("EmbeddingRanker._is_cached: huggingface_hub not installed")
            return False

        model = EmbeddingRanker._MODEL_NAME
        critical_files = [
            "config.json",
            "tokenizer.json",
            "model.safetensors",
        ]
        status: dict[str, bool] = {}
        for fname in critical_files:
            path = try_to_load_from_cache(model, fname)
            status[fname] = path is not None

        cached = all(status.values())
        if cached:
            logger.debug(
                "EmbeddingRanker._is_cached: all %d files present", len(critical_files)
            )
        else:
            missing = [f for f, ok in status.items() if not ok]
            logger.warning(
                "EmbeddingRanker._is_cached: %d/%d files MISSING: %s",
                len(missing),
                len(critical_files),
                ", ".join(missing),
            )
        return cached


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

        logger.info(
            "HybridRanker.rank: query='%s' candidates=%d embed_active=%s",
            query,
            len(candidates),
            embed_active,
        )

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

        result = (head + tail)[: self._max_hits]

        # 诊断日志：前 5 名分数 + 头尾分布
        top5 = merged[:5]
        top5_str = ", ".join(
            f"#{i} {r.description[:30]!r} bm25={bm25_map.get(r.locator, 0):.1f} "
            f"emb={embed_map.get(r.locator, 0):.2f} hybrid={r.score:.3f}"
            for i, r in enumerate(top5, 1)
        )
        logger.info(
            "HybridRanker result: head=%d tail=%d/%d total=%d min_score=%.2f | top5: %s",
            len(head),
            len(tail),
            min(self._tail_k, len(tail_pool)) if tail_pool else 0,
            len(result),
            self._min_score,
            top5_str,
        )

        return result
