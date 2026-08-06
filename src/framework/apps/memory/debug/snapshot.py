"""Lynn 调试快照: 每轮 LLM 请求/响应的完整自包含记录.

通过环境变量 LYNN_DEBUG_SNAPSHOT=1 启用.
主链路 (lynn.py) 只传原始对象, 所有序列化在模块内完成.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ghoshell_moss.contracts.workspace import Storage
from ghoshell_moss.core.blueprint.mindflow import Moment
from ghoshell_moss.message import Message
from pydantic_ai import TextContent
from pydantic_ai.messages import (
    ImageUrl,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
)
from pydantic_ai.usage import RunUsage

_ENV = "LYNN_DEBUG_SNAPSHOT"
_DEFAULT_MAX = 200


def snapshots_enabled() -> bool:
    # Full request/response snapshots may contain private conversation data
    # and require a Workspace storage binding. Keep the documented opt-in
    # contract: only an explicit `LYNN_DEBUG_SNAPSHOT=1` enables persistence.
    return os.environ.get(_ENV, "0").strip() == "1"


# ── pydantic-ai 消息序列化 ──────────────────────────────


def _part_dict(part: object) -> dict:
    if isinstance(part, (TextPart, TextContent)):
        return {"kind": "text", "content": part.content}
    if isinstance(part, ThinkingPart):
        return {"kind": "thinking", "content": part.content}
    if isinstance(part, ToolCallPart):
        return {
            "kind": "tool_call",
            "name": part.tool_name,
            "args": str(part.args) if part.args else "",
            "id": part.tool_call_id or "",
        }
    if isinstance(part, ImageUrl):
        url = part.url or ""
        return {"kind": "image", "url": url[:80] + "..." if len(url) > 80 else url}
    return {"kind": type(part).__name__, "str": str(part)[:200]}


def _extract_memento_preamble(history: list[ModelMessage]) -> tuple[str | None, list[ModelMessage]]:
    """Extract memento preamble from the first request's first text part.

    Returns (preamble_text, cleaned_history). If no preamble found, returns (None, original).
    """
    if not history:
        return None, history
    first = history[0]
    if not isinstance(first, ModelRequest) or not first.parts:
        return None, history
    p0 = first.parts[0]
    content = p0.content if isinstance(p0, (TextPart, TextContent)) else ""
    if content.startswith("<memento"):
        cleaned_first = ModelRequest(parts=list(first.parts[1:]))
        return content, [cleaned_first] + list(history[1:])
    return None, history


def _serialize_history(history: list[ModelMessage]) -> list[dict]:
    result: list[dict] = []
    for msg in history:
        if isinstance(msg, ModelRequest):
            result.append({
                "role": "request",
                "parts": [_part_dict(p) for p in msg.parts],
            })
        elif isinstance(msg, ModelResponse):
            result.append({
                "role": "response",
                "parts": [_part_dict(p) for p in msg.parts],
            })
        else:
            result.append({
                "role": "unknown",
                "parts": [_part_dict(p) for p in msg.parts],
            })
    return result


def _serialize_request(request: ModelRequest) -> dict:
    return {"parts": [_part_dict(p) for p in request.parts]}


# ── Moment 序列化 ────────────────────────────────────────


def _msg_text(msg: Message) -> str:
    return msg.to_content_string()


def _serialize_moment(moment: Moment) -> dict:
    percepts: dict[str, list[str]] = {}
    for source, msgs in moment.percepts.items():
        percepts[source] = [_msg_text(m) for m in msgs]

    perspectives: dict[str, list[str]] = {}
    for source, msgs in moment.perspectives.items():
        perspectives[source] = [_msg_text(m) for m in msgs]

    previous: dict | None = None
    if moment.previous is not None:
        previous = {
            "moment_id": moment.previous.moment_id,
            "executed_logos": moment.previous.executed_logos,
            "messages": [_msg_text(m) for m in moment.previous.messages],
            "stop_reason": moment.previous.stop_reason,
        }

    return {
        "percepts": percepts,
        "perspectives": perspectives,
        "previous_reaction": previous,
        "hint": moment.hint or "",
        "command_logos": moment.command_logos or "",
    }


# ── 快照模型 ─────────────────────────────────────────────


@dataclass
class TurnSnapshot:
    moment_id: str
    turn_index: int
    timestamp: str
    ghost_name: str

    effort: str = ""
    model_name: str = ""

    usage: dict | None = None

    system_prompt: str = ""
    memento_preamble: str | None = None
    history: list[dict] = field(default_factory=list)
    shell_report: str | None = None
    current_request: dict = field(default_factory=dict)

    thinking: str = ""
    tool_calls: list[str] = field(default_factory=list)
    response: str = ""

    error: str | None = None
    interrupted: bool = False

    @classmethod
    def from_context(
        cls,
        *,
        moment: Moment,
        history: list[ModelMessage],
        request: ModelRequest,
        system_prompt: str,
        ghost_name: str,
        turn_index: int,
        effort: str = "",
        model_name: str = "",
        shell_report: str | None = None,
    ) -> "TurnSnapshot":
        ts = ""
        if moment.created is not None:
            ts = moment.created.isoformat()
        preamble, cleaned_history = _extract_memento_preamble(history)
        return cls(
            moment_id=moment.id,
            turn_index=turn_index,
            timestamp=ts,
            ghost_name=ghost_name,
            effort=effort,
            model_name=model_name,
            system_prompt=system_prompt,
            memento_preamble=preamble,
            history=_serialize_history(cleaned_history),
            shell_report=shell_report,
            current_request={
                "moment": _serialize_moment(moment),
                "request": _serialize_request(request),
            },
        )

    def finalize(
        self,
        *,
        response: ModelResponse | None = None,
        response_text: str | None = None,
        tool_calls: list[str] | None = None,
        usage: RunUsage | None = None,
        error: str | None = None,
        interrupted: bool = False,
    ) -> None:
        self.error = error
        self.interrupted = interrupted
        self.tool_calls = tool_calls or []
        if response is not None:
            self.response = "".join(
                p.content for p in response.parts if isinstance(p, TextPart)
            )
            self.thinking = "\n".join(
                p.content for p in response.parts if isinstance(p, ThinkingPart)
            )
        elif response_text is not None:
            self.response = response_text
        if usage is not None:
            self.usage = {
                "requests": usage.requests,
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "cache_read_tokens": usage.cache_read_tokens,
                "cache_write_tokens": usage.cache_write_tokens,
                "cache_hit_ratio": usage.cache_hit_ratio,
                "total_tokens": usage.input_tokens + usage.output_tokens,
            }

    def to_dict(self) -> dict:
        return {
            "moment_id": self.moment_id,
            "turn_index": self.turn_index,
            "timestamp": self.timestamp,
            "ghost_name": self.ghost_name,
            "effort": self.effort,
            "model_name": self.model_name,
            "usage": self.usage,
            "system_prompt": self.system_prompt,
            "memento_preamble": self.memento_preamble,
            "history": self.history,
            "shell_report": self.shell_report,
            "current_request": self.current_request,
            "thinking": self.thinking,
            "tool_calls": self.tool_calls,
            "response": self.response,
            "error": self.error,
            "interrupted": self.interrupted,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)


# ── 快照存储 ─────────────────────────────────────────────


class SnapshotStore:
    """基于 Storage 的快照落盘，自动轮转."""

    _COUNTER_KEY = "_counter"

    def __init__(
        self,
        storage_factory: Callable[[], Storage],
        max_snapshots: int = _DEFAULT_MAX,
    ):
        self._storage_factory = storage_factory
        self._max = max_snapshots
        self._storage: Storage | None = None

    def _get_storage(self) -> Storage:
        if self._storage is None:
            self._storage = self._storage_factory()
        return self._storage

    def _read_counter(self, s: Storage) -> int:
        if s.exists(self._COUNTER_KEY):
            return int(s.get(self._COUNTER_KEY).decode("utf-8").strip())
        return 0

    def _inc_counter(self, s: Storage, current: int) -> None:
        s.put(self._COUNTER_KEY, str(current + 1).encode("utf-8"))

    def _list_snapshots(self, s: Storage) -> list[int]:
        """按索引升序扫描 abspath 下所有 .json 文件."""
        root = s.abspath()
        indices: list[int] = []
        for f in root.glob("*.json"):
            if f.stem == self._COUNTER_KEY:
                continue
            try:
                indices.append(int(f.stem))
            except ValueError:
                pass
        indices.sort()
        return indices

    def _next_index(self) -> int:
        s = self._get_storage()
        return self._read_counter(s)

    def save(self, snapshot: TurnSnapshot) -> None:
        s = self._get_storage()
        idx = self._read_counter(s)
        self._inc_counter(s, idx)
        name = f"{idx:06d}.json"
        s.put(name, snapshot.to_json().encode("utf-8"))
        self._rotate()

    def _rotate(self) -> None:
        s = self._get_storage()
        indices = self._list_snapshots(s)
        excess = len(indices) - self._max
        for i in indices[:excess]:
            s.remove(f"{i:06d}.json")

    def load_all(self) -> list[dict]:
        s = self._get_storage()
        snapshots: list[dict] = []
        for i in self._list_snapshots(s):
            name = f"{i:06d}.json"
            try:
                raw = s.get(name)
                snapshots.append(json.loads(raw.decode("utf-8")))
            except (json.JSONDecodeError, OSError):
                pass
        return snapshots

    # ── class-level helpers (for viewer, no storage factory needed) ──

    @staticmethod
    def _default_storage() -> Storage:
        from ghoshell_moss.contracts.workspace import LocalStorage
        return LocalStorage(
            Path.cwd() / ".moss_ws" / "runtime" / "debug_snapshots"
        )

    @classmethod
    def ghosts_with_snapshots(cls) -> list[str]:
        s = cls._default_storage()
        root = s.abspath()
        result: list[str] = []
        for p in root.iterdir():
            if p.is_dir() and any(p.glob("*.json")):
                result.append(p.name)
        result.sort()
        return result

    @classmethod
    def load_all_from_dir(cls, ghost_name: str) -> list[dict]:
        s = cls._default_storage().sub_storage(ghost_name)
        snapshots: list[dict] = []
        for f in sorted(s.abspath().glob("*.json")):
            try:
                raw = s.get(f.name)
                snapshots.append(json.loads(raw.decode("utf-8")))
            except (json.JSONDecodeError, OSError):
                pass
        return snapshots
