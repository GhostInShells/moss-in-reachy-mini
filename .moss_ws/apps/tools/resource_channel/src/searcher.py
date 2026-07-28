"""跨 scheme 资源搜索器。

架构：Searcher（候选拉取 + 入桶）+ Ranker（打分排序）。
Searcher 不关心 Ranker 内部实现，只调 rank() 接口。
AI 用一句话描述想要的素材主题即可模糊搜索。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from ghoshell_moss.contracts.resource import ResourceRegistry, ResourceInfo

from .bucket import ResourceBucket
from .ranker import Ranker, BM25Ranker, ResourceCandidate, ScoredResource

logger = logging.getLogger(__name__)


# moshi-course 不在本 channel 管理范围
_EXCLUDED_SCHEMES = frozenset({"moshi-course"})

# 搜索结果安全上限 — 过滤由 Ranker 负责，此处只做硬截断
_MAX_HITS = 10


@dataclass
class SearchResult:
    """一次搜索的完整结果。"""

    query: str
    scheme_filter: str  # "" = 全搜
    hits: list[ScoredResource] = field(default_factory=list)
    searched_schemes: list[str] = field(default_factory=list)

    @property
    def hit_count(self) -> int:
        return len(self.hits)

    def summary(self) -> str:
        """生成给 AI 的搜索摘要。"""
        if not self.hits:
            schemes_str = ", ".join(self.searched_schemes)
            return f"未找到匹配 '{self.query}' 的资源（已搜: {schemes_str}）。"

        lines = [f"搜索 '{self.query}' 找到 {len(self.hits)} 个结果："]
        for i, hit in enumerate(self.hits, 1):
            note = " [探索]" if hit.stochastic else ""
            lines.append(
                f"  {i}. [{hit.scheme}] {hit.locator} "
                f"\"{hit.description[:80]}\" (score={hit.score:.2f}){note}"
            )
        return "\n".join(lines)


class Searcher:
    """跨 scheme 资源搜索器。

    职责：
      1. 从 ResourceRegistry 拉取候选资源列表
      2. 交给 Ranker 打分
      3. 截断 top-N，返回结果
      4. 结果自动入桶

    Usage:
        searcher = Searcher(registry, bucket, ranker=BM25Ranker())
        result = await searcher.search("月夜的江景", scheme="pil-image")
    """

    def __init__(
        self,
        registry: ResourceRegistry,
        bucket: ResourceBucket,
        ranker: Ranker | None = None,
    ) -> None:
        self._registry = registry
        self._bucket = bucket
        self._ranker = ranker or BM25Ranker()

    # ── 公开接口 ──────────────────────────────────────────

    async def search(
        self,
        query: str,
        scheme: str = "",
    ) -> SearchResult:
        """执行搜索。

        只返回相关性足够高的结果，数量和阈值由系统控制，AI 无需指定。
        :param query: 一句描述素材主题的话
        :param scheme: 限定 scheme（"" = 搜所有除 moshi-course 外的 scheme）
        :return: SearchResult（结果已自动入桶）
        """
        query = query.strip()

        # 1. 确定搜索范围
        if scheme:
            target_schemes = [scheme]
        else:
            target_schemes = self._list_searchable_schemes()

        if not target_schemes:
            return SearchResult(
                query=query,
                scheme_filter=scheme,
                searched_schemes=[],
            )

        # 2. 拉取候选
        candidates = await self._fetch_candidates(query, target_schemes)

        # 3. 排序
        ranked = self._ranker.rank(query, candidates)

        # 4. 截断 top-N（Ranker 已负责打分和阈值过滤）
        # 只取确定性命中：非 stochastic 且分数有意义（>0）。
        # BM25Ranker：stochastic 始终为 False，分数 0 = 无命中
        # HybridRanker：头部命中 stochastic=False 且分数 >= 0.30，
        #   尾部随机采样 stochastic=True 用于探索，不作确定性结果
        homeinistic = [r for r in ranked if not r.stochastic and r.score > 0.0]
        if homeinistic:
            hits = ranked[:_MAX_HITS]
        else:
            hits = []

        # 5. 入桶（跳过尾部长尾随机采样结果，防止低分素材污染桶）
        for hit in hits:
            if not hit.stochastic:
                self._bucket.add(
                    locator=hit.locator,
                    description=hit.description,
                    scheme=hit.scheme,
                    source="search",
                )

        logger.info(
            "Searcher: query=%r scheme=%r → %d hits (head=%d stochastic=%d)",
            query,
            scheme,
            len(hits),
            sum(1 for h in hits if not h.stochastic),
            sum(1 for h in hits if h.stochastic),
        )

        return SearchResult(
            query=query,
            scheme_filter=scheme,
            hits=hits,
            searched_schemes=target_schemes,
        )

    async def list_schemes(self) -> dict[str, int]:
        """列出所有可搜索 scheme 及其资源数量。

        :return: {scheme: count}，不含 moshi-course
        """
        result: dict[str, int] = {}
        for s in self._list_searchable_schemes():
            # 用大 limit 表示"不限制"——MOSS 的 list_infos 用 limit>=0 做截断判断，
            # limit=0 会被立即截为 0 条，必须用正数表示"全部"
            infos = await self._registry.list_infos(scheme=s, limit=9999)
            result[s] = len(infos)
        return result

    # ── 内部 ───────────────────────────────────────────────

    def _list_searchable_schemes(self) -> list[str]:
        """返回可搜索的 scheme 列表（排除 moshi-course）。"""
        return [s for s in self._registry.schemes() if s not in _EXCLUDED_SCHEMES]

    async def _fetch_candidates(
        self, _query: str, schemes: list[str]
    ) -> list[ResourceCandidate]:
        """从各 scheme 拉取全量候选。

        一期不做 query 预过滤——交给 BM25 打分。各 scheme 独立分页。
        """
        candidates: list[ResourceCandidate] = []
        for s in schemes:
            infos = await self._registry.list_infos(scheme=s, limit=9999)
            for info in infos:
                candidates.append(_to_candidate(info))
        return candidates


# ── 工具 ────────────────────────────────────────────────────


def _to_candidate(info: ResourceInfo) -> ResourceCandidate:
    """ResourceInfo → ResourceCandidate 转换。"""
    tags: list[str] = getattr(info, "tags", []) or []
    return ResourceCandidate(
        locator=info.locator,
        description=info.description or "",
        scheme=info.scheme(),
        tags=tags,
    )
