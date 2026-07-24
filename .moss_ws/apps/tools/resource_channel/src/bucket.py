"""统一 LRU 资源桶。

搜索命中 + AssetGenerated Topic 推送的资源统一管理，LRU 淘汰。
容量 20，不持久化（会话重启桶清空）。
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Sequence


@dataclass(slots=True)
class BucketEntry:
    """桶中单条资源记录。"""

    locator: str
    description: str
    scheme: str
    source: str  # "search" | "generated" | "topic"

    def summary(self) -> str:
        """生成 context 中展示的一行摘要。"""
        suffix = ""
        if self.source == "generated":
            suffix = f"（由 {self.scheme} 生成）"
        elif self.source == "search":
            suffix = "（搜索匹配）"
        elif self.source == "topic":
            suffix = "（Topic 推送）"
        elif self.source == "discovery":
            suffix = "（启动发现）"
        return f"[{self.scheme}] {self.locator} \"{self.description}\"{suffix}"


class ResourceBucket:
    """统一 LRU 资源桶。

    容量 20，最近访问/添加的排在队尾，淘汰时从队头移除。
    线程安全：所有操作同步执行，适用于 asyncio 单线程上下文。
    """

    _CAPACITY = 20

    def __init__(self, capacity: int = _CAPACITY) -> None:
        self._capacity = capacity
        self._store: OrderedDict[str, BucketEntry] = OrderedDict()

    # ── 容量 ──────────────────────────────────────────────

    @property
    def capacity(self) -> int:
        return self._capacity

    def __len__(self) -> int:
        return len(self._store)

    def __bool__(self) -> bool:
        return len(self._store) > 0

    # ── 核心操作 ───────────────────────────────────────────

    def add(self, locator: str, description: str, scheme: str, *,
            source: str = "search") -> BucketEntry:
        """添加或更新一条资源。已存在的 locator 会被移到队尾（LRU touch）。

        :param locator: 资源定位符（scheme://host/path）
        :param description: 资源描述文本
        :param scheme: 资源 scheme（pil-image, local-webm 等）
        :param source: 来源标记（"search" | "generated" | "topic"）
        :return: 创建的 BucketEntry
        """
        entry = BucketEntry(
            locator=locator,
            description=description,
            scheme=scheme,
            source=source,
        )
        if locator in self._store:
            # 已存在：移到队尾，更新字段
            self._store.move_to_end(locator)
        self._store[locator] = entry
        self._maybe_evict()
        return entry

    def get(self, locator: str) -> BucketEntry | None:
        """按 locator 查找并 touch（移到队尾）。"""
        entry = self._store.get(locator)
        if entry is not None:
            self._store.move_to_end(locator)
        return entry

    def remove(self, locator: str) -> bool:
        """按 locator 移除。返回 True 表示存在并被移除。"""
        if locator in self._store:
            del self._store[locator]
            return True
        return False

    def flush(self) -> None:
        """清空桶。"""
        self._store.clear()

    def entries(self) -> Sequence[BucketEntry]:
        """返回当前桶中所有条目（LRU 序：最早在前）。"""
        return list(self._store.values())

    def entries_by_scheme(self) -> dict[str, list[BucketEntry]]:
        """按 scheme 分组返回条目，组内保持 LRU 序。"""
        grouped: dict[str, list[BucketEntry]] = {}
        for entry in self._store.values():
            grouped.setdefault(entry.scheme, []).append(entry)
        return grouped

    def summaries(self) -> list[str]:
        """返回所有条目的 context 摘要行列表（LRU 序：最早在前）。"""
        return [e.summary() for e in self._store.values()]

    # ── 内部 ───────────────────────────────────────────────

    def _maybe_evict(self) -> None:
        """容量超限时从队头（最旧）淘汰。"""
        while len(self._store) > self._capacity:
            self._store.popitem(last=False)  # FIFO: 移除最早添加的
