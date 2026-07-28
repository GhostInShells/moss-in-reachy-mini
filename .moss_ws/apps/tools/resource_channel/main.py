"""Resource Channel — 跨 scheme 资源搜索 + 统一 LRU 桶 + AssetGenerated Topic 自动入桶。

独立的 MOSS App，将资源暴露从"被注入的 context 背景"转变为"可交互的 Channel 能力"：
  - AI 用一句话描述想要的素材主题，调 search_resources 模糊搜索
  - 搜索结果自动入桶，在后续轮次 context 中可见
  - genkits 生成素材通过 AssetGenerated Topic 自动入桶
  - 桶内统一 LRU 淘汰，无需手动 pin
"""

from __future__ import annotations

import asyncio
import random

from pydantic import Field

from ghoshell_moss.contracts.resource import ResourceRegistry
from ghoshell_moss.core.blueprint.channel_builder import (
    new_channel,
    CommandUtil,
    Message,
)
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.session import Session
from ghoshell_moss.core.concepts.topic import (
    TopicModel,
    TopicClosedError,
)

from src.bucket import ResourceBucket
from src.searcher import Searcher
from src.ranker import BM25Ranker, HybridRanker, EmbeddingRanker, ResourceCandidate


# ── AssetGenerated TopicModel ───────────────────────────

class AssetGenerated(TopicModel):
    """素材生成完成事件。生成器发布，resource_channel 消费入桶。

    genkits/image 在 generate() 完成时 publish，
    genkits/video 在 _watch_completion() 的 COMPLETED 分支 publish。
    未来任何生成器只需 publish 此 topic 就能接入。
    """

    locator: str = Field(description="资源 locator（pil-image://... / local-webm://...）")
    scheme: str = Field(description="资源 scheme（pil-image / local-webm / local-audio）")
    prompt: str = Field(default="", description="生成时的 prompt，作为桶内 description")
    tag: str = Field(default="", description="生成时的 tag")
    source_app: str = Field(default="", description="来源 app（genkits/image, genkits/video）")

    @classmethod
    def topic_type(cls) -> str:
        return "resource/asset_generated"

    @classmethod
    def default_topic_name(cls) -> str:
        return "resource/asset_generated"


# ── 桶（会话级，贯穿 Channel 生命周期）─────────────────

bucket = ResourceBucket(capacity=20)

# 混合排序器 — main() 中初始化，Embedding 不可用时自动降级为纯 BM25
_hybrid_ranker: HybridRanker | None = None

# ── Channel ─────────────────────────────────────────────

channel = new_channel(
    name="resource_channel",
    description="素材查询：search_resources 跨 scheme 模糊搜索，结果自动入桶。",
)


@channel.build.instruction
def resource_discipline() -> str:
    return """【最近使用资源与搜索】

此处展示的是近期访问过的资源缓存，不是全部可用资源。
需要更多素材时尝试换描述词搜索。可用资源类型见下方列表。"""


@channel.build.context_messages
async def resource_context() -> list[Message]:
    """生成 context 注入：资源桶摘要 + 可用资源类型一览。"""
    messages: list[Message] = []

    # ── 桶内容，按 scheme 分组 ──
    if bucket:
        grouped = bucket.entries_by_scheme()
        lines: list[str] = []
        for scheme, entries in sorted(grouped.items()):
            lines.append(f"  {scheme}")
            for e in entries:
                lines.append(f"    {e.summary()}")
        messages.append(
            Message.new(tag="resource_bucket").with_content(
                f"【最近使用资源】（{len(bucket)}/{bucket.capacity}）\n" + "\n".join(lines)
            )
        )
    else:
        messages.append(
            Message.new(tag="resource_bucket").with_content(
                "【最近使用资源】空"
            )
        )

    # ── 可用资源类型 ──
    try:
        registry = CommandUtil.force_get_contract(ResourceRegistry)
        searcher = Searcher(registry, bucket)
        scheme_counts = await searcher.list_schemes()
    except Exception:
        scheme_counts = {}

    if scheme_counts:
        parts = [f"{scheme} ({count})" for scheme, count in sorted(scheme_counts.items())]
        messages.append(
            Message.new(tag="resource_schemes").with_content(
                f"【可用资源】{' | '.join(parts)}"
            )
        )
    else:
        messages.append(
            Message.new(tag="resource_schemes").with_content(
                "【可用资源】暂无"
            )
        )

    return messages


@channel.build.command(
    name="search_resources",
    timeout=10.0,
)
async def search_resources(query: str, scheme: str = ""):
    """跨 scheme 模糊搜索素材。用自然语言描述你想要的，比如"小猫站在窗台上 小狗走在马路上"。

    scheme 留空则搜所有类型，结果自动入桶。系统自动过滤低相关度结果，只返回最相关的 top-N。
    搜索结果作为观察（Observe）返回，触发 Ghost 的 Re-Act 循环。

    :param query: 自然语言描述想要的素材
    :param scheme: 限定类型（pil-image / local-webm / local-audio 等），"" = 全搜
    """
    registry = CommandUtil.force_get_contract(ResourceRegistry)
    ranker = _hybrid_ranker if _hybrid_ranker is not None else BM25Ranker()
    searcher = Searcher(registry, bucket, ranker)
    result = await searcher.search(query=query, scheme=scheme)
    return CommandUtil.observe(result.summary())


# ── main ────────────────────────────────────────────────

async def main(matrix: Matrix) -> None:
    """启动 Resource Channel App。

    1. 订阅 AssetGenerated topic（genkits 等生成器发布）
    2. 随机采样资源入桶（启动种子，让 AI 第一轮就能看到素材样本）
    3. 提供 channel 给 Matrix
    4. 维持事件循环直到取消
    """
    matrix.logger.info("resource_channel starting")

    # ── 订阅 AssetGenerated topic ──
    asset_consumer: asyncio.Task | None = None

    try:
        session = matrix.container.force_fetch(Session)
        topic_service = session.topics
    except Exception:
        matrix.logger.warning(
            "resource_channel: cannot access TopicService, "
            "AssetGenerated topic will not be consumed"
        )
        topic_service = None

    if topic_service is not None:
        async def _consume_assets() -> None:
            subscriber = topic_service.subscribe_model(AssetGenerated)
            async with subscriber:
                while subscriber.is_running():
                    try:
                        event = await subscriber.poll_model(timeout=1.0)
                        if event is not None:
                            bucket.add(
                                locator=event.locator,
                                description=event.prompt or event.tag or "",
                                scheme=event.scheme,
                                source="generated",
                            )
                    except asyncio.TimeoutError:
                        continue
                    except TopicClosedError:
                        break
                    except Exception:
                        matrix.logger.exception(
                            "resource_channel: error consuming AssetGenerated topic"
                        )

        asset_consumer = asyncio.create_task(_consume_assets())
        matrix.logger.info("resource_channel: subscribed to resource/asset_generated")

    # ── 种子：启动时随机采样资源入桶，让 AI 第一轮就能看到素材样本 ──
    _SEED_COUNT = 5
    try:
        registry = matrix.container.force_fetch(ResourceRegistry)
        searchable = [s for s in registry.schemes() if s != "moshi-course"]
        all_infos = []
        for s in searchable:
            # limit=0 在 MOSS 实现中会被截为 0 条，用大值表示"全部"
            infos = await registry.list_infos(scheme=s, limit=9999)
            all_infos.extend(infos)
        if all_infos:
            n = min(_SEED_COUNT, len(all_infos))
            for info in random.sample(list(all_infos), n):
                bucket.add(
                    locator=info.locator,
                    description=info.description or "",
                    scheme=info.scheme(),
                    source="discovery",
                )
            matrix.logger.info(
                f"resource_channel: seeded bucket with {n} discovery resources"
            )
    except Exception:
        matrix.logger.warning(
            "resource_channel: failed to seed discovery resources"
        )

    # ── 混合排序器：Embedding + BM25，嵌入不可用时自动降级为纯 BM25 ──
    global _hybrid_ranker
    try:
        embed_ranker = EmbeddingRanker()
        # 从 ResourceRegistry 拉取全量候选，预编码向量
        registry = matrix.container.force_fetch(ResourceRegistry)
        searchable = [s for s in registry.schemes() if s != "moshi-course"]
        all_candidates: list[ResourceCandidate] = []
        for s in searchable:
            infos = await registry.list_infos(scheme=s, limit=9999)
            for info in infos:
                all_candidates.append(ResourceCandidate(
                    locator=info.locator,
                    description=info.description or "",
                    scheme=info.scheme(),
                    tags=getattr(info, "tags", []) or [],
                ))
        embed_ranker.build(all_candidates)
        _hybrid_ranker = HybridRanker(embed=embed_ranker)
        matrix.logger.info(
            "resource_channel: HybridRanker ready "
            f"(embed={'active' if embed_ranker.is_ready else 'inactive, bm25-only'}, "
            f"model={embed_ranker.model_source}, "
            f"{len(all_candidates)} candidates)"
        )
    except Exception:
        matrix.logger.warning(
            "resource_channel: HybridRanker init failed, falling back to BM25-only"
        )
        try:
            _hybrid_ranker = HybridRanker(embed=EmbeddingRanker())
        except Exception:
            _hybrid_ranker = None

    # ── 提供 channel ──
    await matrix.provide_channel(channel)

    # ── 维持运行 ──
    quit_event = asyncio.Event()
    try:
        await quit_event.wait()
    except asyncio.CancelledError:
        pass
    finally:
        if asset_consumer is not None:
            asset_consumer.cancel()
            try:
                await asset_consumer
            except asyncio.CancelledError:
                pass


if __name__ == "__main__":
    Matrix.discover().run(main)
