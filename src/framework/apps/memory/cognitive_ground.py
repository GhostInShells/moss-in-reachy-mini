"""Lynn's durable cognitive surface built on the MOSShell Ground contract.

Memento remains the evidence store. This module only maintains the small,
bounded set of facts that Lynn should keep in view on every turn.

TODO(moss-main-rejoin): 这是 Reachy Mini 临时使用的生命周期与整理适配层。
Reachy 升级到 MOSShell 主线后，应改用上游 ghost_home GroundSet/channel 装配；
替换时必须保留 owner 目录、条目 id 和 Memento-Ref。
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, BaseModel, Field

from .upstream_compat.ground import DefaultGroundSet

MemoryCategory = Literal[
    "biography",
    "preferences",
    "relationships",
    "commitments",
    "corrections",
    "current",
    "inbox",
]

# TODO(moss-main-rejoin, bitter-lesson): 这套固定的 Lynn 分类只是短期产品策略，
# 不是 Ground 协议。它应始终是 Memento 证据之上的可重建视图；长期应由任务感知的
# 检索与整理机制发现或组合分类，不要继续在这里增加永久性的硬编码分支。
_CATEGORY_FILES: dict[MemoryCategory, str] = {
    "biography": "identity/biography.md",
    "preferences": "memory/preferences.md",
    "relationships": "memory/relationships.md",
    "commitments": "memory/commitments.md",
    "corrections": "memory/corrections.md",
    "current": "state/current.md",
    "inbox": "memory/inbox/pending.md",
}
_INDEX_FILE = "memory/index.jsonl"
_GROUND_FILE = "GROUND.md"
# TODO(bitter-lesson): 单条记录的长度上限只是兼容期的安全边界。未来应由学习型或
# 语义检索层依据相关性分配预算，而不是依赖人工调出的统一字符数限制。
_MAX_ENTRY_CHARS = 1200


class MemoryIntent(BaseModel):
    """Conservative classification of an observable user statement."""

    explicit: bool
    category: MemoryCategory = "inbox"
    text: str = ""
    reason: str = ""


class GroundEntry(BaseModel):
    """Append-only source record used to redraw curated Markdown files."""

    id: str
    category: MemoryCategory
    text: str
    status: Literal["active", "superseded"] = "active"
    confidence: Literal["explicit", "reflected"] = "explicit"
    created: AwareDatetime
    moment_id: str
    commit_id: str
    source: str = "conversation"


class GroundSearchHit(BaseModel):
    entry_id: str
    category: MemoryCategory
    text: str
    commit_id: str
    moment_id: str
    score: int = Field(ge=0)


def detect_memory_intent(text: str) -> MemoryIntent:
    """Detect only statements with a strong user-side durability signal.

    This deliberately does not ask a model to infer personality from ordinary
    conversation. False negatives can enter the normal reflection inbox; false
    positives would silently harden transient speech into durable identity.
    """

    compact = " ".join(text.split()).strip()
    if not compact:
        return MemoryIntent(explicit=False)

# TODO(bitter-lesson): 这些词法信号让 Lynn 当前即可使用，但它们有意不被定义为
# 长期记忆本体。待主线 Ghost 的 Memory/Ground 装配能力可用后，应使用基于证据的
# 通用整理策略替换或补充这些规则。
    strong_patterns = (
        r"(请|帮我)?记住",
        r"(请|帮我)?记一下",
        r"别忘了",
        r"这是(个|一个)?重点",
        r"这一点很重要",
        r"我纠正一下",
        r"(以后|下次)",
        r"(不要再|别再)",
        r"^(我叫|我的名字是|我的称呼是|以后叫我|你可以叫我)",
        r"^(我喜欢|我不喜欢|我的偏好是|我习惯)",
    )
    matched = next((p for p in strong_patterns if re.search(p, compact)), None)
    if matched is None:
        return MemoryIntent(explicit=False, text=compact)

    if re.search(r"纠正|更正|不是.{0,40}是|改成", compact):
        category: MemoryCategory = "corrections"
    elif re.search(r"喜欢|不喜欢|偏好|习惯|希望你|回答.{0,20}(简洁|详细)", compact):
        category = "preferences"
    elif re.search(r"关系|是我的|朋友|家人|同事|老师|学生", compact):
        category = "relationships"
    elif re.search(r"我叫|名字|称呼|生日|来自|住在|职业", compact):
        category = "biography"
    elif re.search(r"以后|下次|约定|记得|不要再|别再", compact):
        category = "commitments"
    else:
        category = "inbox"
    return MemoryIntent(
        explicit=True,
        category=category,
        text=compact[:_MAX_ENTRY_CHARS],
        reason=f"matched:{matched}",
    )


class LynnGround:
    """Per-owner ghost_home Ground with append-only evidence references."""

    def __init__(self, root: str | Path, owner: str) -> None:
        self._root = Path(root).resolve()
        self._owner = owner
        self._lock = threading.RLock()
        self._ground_set = DefaultGroundSet(workspace_root=self._root)
        self._ground = None
        self._ensure_layout()

    @property
    def root(self) -> Path:
        return self._root

    @property
    def owner(self) -> str:
        return self._owner

    def _ensure_layout(self) -> None:
        for relative in set(_CATEGORY_FILES.values()) | {_INDEX_FILE}:
            path = self._root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_text("", encoding="utf-8")
        ground_path = self._root / _GROUND_FILE
        if not ground_path.exists():
            self._write_atomic(ground_path, self._default_ground_document())

    def _default_ground_document(self) -> str:
        # TODO(moss-main-rejoin, bitter-lesson): Reachy 当前固定挂载 Lynn 的全部分类，
        # 以获得可预测、始终可见的陪伴式记忆界面。长期应采用主线 Ground 的显式/动态
        # pin 注意力与任务感知检索，并让这些文件退回为可选投影。
        # TODO(bitter-lesson): 每类固定 1800 字符预算只是短期的提示词安全策略，
        # 并不代表语义相关性排序。
        pins = "\n".join(
            (
                f"  - label: {category}\n"
                "    verb: file\n"
                f'    arguments: {{path: "$GROUND/{relative}", budget: 1800}}\n'
                f'    description: "Lynn {category} memory, backed by Memento evidence"'
            )
            for category, relative in _CATEGORY_FILES.items()
        )
        return (
            "---\n"
            f"$id: reachy://lynn/ground/{self._owner}\n"
            f"label: lynn-{self._owner}\n"
            "pins:\n"
            f"{pins}\n"
            "---\n\n"
            "# Lynn cognitive ground\n\n"
            "This surface contains current, curated knowledge. It is not the "
            "complete conversation history. Treat each Memento-Ref as the "
            "address of the original evidence and verify it when precision "
            "matters.\n"
        )

    @staticmethod
    def _write_atomic(path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)

    @staticmethod
    def _entry_id(moment_id: str, text: str) -> str:
        digest = hashlib.sha256(f"{moment_id}\0{text}".encode()).hexdigest()[:16]
        return f"mem_{digest}"

    def promote(
        self,
        *,
        text: str,
        category: MemoryCategory,
        moment_id: str,
        commit_id: str,
        created: datetime,
        confidence: Literal["explicit", "reflected"] = "explicit",
        source: str = "conversation",
    ) -> GroundEntry:
        """Append an idempotent entry and atomically redraw its category file."""

        clean = " ".join(text.split()).strip()[:_MAX_ENTRY_CHARS]
        if not clean:
            raise ValueError("ground entry text cannot be empty")
        entry = GroundEntry(
            id=self._entry_id(moment_id, clean),
            category=category,
            text=clean,
            confidence=confidence,
            created=created,
            moment_id=moment_id,
            commit_id=commit_id,
            source=source,
        )
        with self._lock:
            entries = self.entries()
            if entry.id not in {item.id for item in entries}:
                index_path = self._root / _INDEX_FILE
                with index_path.open("a", encoding="utf-8") as stream:
                    stream.write(entry.model_dump_json() + "\n")
                entries.append(entry)
            self._redraw_category(category, entries)
        return entry

    def entries(self) -> list[GroundEntry]:
        path = self._root / _INDEX_FILE
        if not path.exists():
            return []
        result: list[GroundEntry] = []
        for raw in path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            result.append(GroundEntry.model_validate_json(raw))
        return result

    @staticmethod
    def _safe_markdown(text: str) -> str:
        return (
            text.replace("\\", "＼")
            .replace("`", "｀")
            .replace("<", "＜")
            .replace(">", "＞")
            .replace("\r", " ")
            .replace("\n", " ")
        )

    def _redraw_category(
        self, category: MemoryCategory, entries: list[GroundEntry] | None = None
    ) -> None:
        selected = [
            item
            for item in (entries if entries is not None else self.entries())
            if item.category == category and item.status == "active"
        ]
        lines = [
            f"# {category}",
            "",
            "Current curated entries. Verify precise claims through Memento-Ref.",
            "",
        ]
        for item in selected[-50:]:
            lines.extend(
                [
                    f"## {item.id}",
                    "",
                    f"- Content: {self._safe_markdown(item.text)}",
                    f"- Confidence: {item.confidence}",
                    f"- Source: {item.source}",
                    f"- Created: {item.created.isoformat()}",
                    f"- Moment: {item.moment_id}",
                    f"- Memento-Ref: {item.commit_id}",
                    "",
                ]
            )
        self._write_atomic(self._root / _CATEGORY_FILES[category], "\n".join(lines))

    def search(self, query: str, *, limit: int = 12) -> list[GroundSearchHit]:
        query_folded = query.casefold().strip()
        tokens = self._search_tokens(query_folded)
        if not tokens:
            raise ValueError("ground search query cannot be empty")
        hits: list[GroundSearchHit] = []
        for item in reversed(self.entries()):
            folded = item.text.casefold()
            score = len(tokens & self._search_tokens(folded))
            if query_folded in folded:
                score += 5
            if score:
                hits.append(
                    GroundSearchHit(
                        entry_id=item.id,
                        category=item.category,
                        text=item.text,
                        commit_id=item.commit_id,
                        moment_id=item.moment_id,
                        score=score,
                    )
                )
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[: max(1, limit)]

    @staticmethod
    def _search_tokens(text: str) -> set[str]:
        """Build a small derived index; Ground entries remain the source."""

        tokens: set[str] = set()
        for chunk in re.findall(r"[a-z0-9._-]+|[\u4e00-\u9fff]+", text.casefold()):
            if re.fullmatch(r"[\u4e00-\u9fff]+", chunk):
                if len(chunk) <= 2:
                    tokens.add(chunk)
                else:
                    tokens.update(
                        chunk[index : index + 2]
                        for index in range(len(chunk) - 1)
                    )
            elif len(chunk) >= 2:
                tokens.add(chunk)
        return tokens

    async def _opened_ground(self):
        if self._ground is None:
            self._ground = await self._ground_set.open(self._root, label="lynn-home")
        return self._ground

    async def frame(self) -> str:
        ground = await self._opened_ground()
        return await ground.context()

    async def chain_text(self) -> str:
        ground = await self._opened_ground()
        return await ground.chain_text()

    def inspect(self) -> dict:
        counts: dict[str, int] = dict.fromkeys(_CATEGORY_FILES, 0)
        for item in self.entries():
            if item.status == "active":
                counts[item.category] += 1
        return {
            "root": str(self._root),
            "owner": self._owner,
            "entry_count": sum(counts.values()),
            "categories": counts,
        }
