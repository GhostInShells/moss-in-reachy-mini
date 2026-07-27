"""Lynn cognitive memory adapter on MOSShell Memento v2 and Ground.

设计参照 `Docs/Lynn-Aurelius-Memory集成技术评审.md` 与上游
`ghoshell_moss.ghosts.aurelius._memory`（feat/aurelius-memory, 2026-07-19），
The adapter preserves Reachy's recent-detail history contract while adopting
the mainline filesystem format, stable Memento-Ref, and semantic/mechanical
commit boundary:

- remember：完成/失败帧写入 staging，按阈值 mechanical commit（保真摘录索引）；
- model_history：近 detail_n 帧全量 + 早期 commit 折叠为带 note_seq 打戳的
  ``<memento>`` 摘要，附着到下一条真实用户回合，不伪造模型轮次；
- search / describe_commit：grep 式字面检索 + 缺页展开——记忆的查询语言；
- reflection 候选与 reinterpret：为异步反思旁路提供追加式释义。

TODO(moss-main-rejoin): 这是 Reachy Mini 临时使用的产品适配层。完整升级 MOSShell
后，应改用上游 Ghost 的 Memory/Ground 装配；替换时必须保留 owner/line 名称、
Moment id、commit id 和 Memento-Ref。

单写者纪律：一个 (root, owner) 只允许一个写者。进程内以 RLock 串行化
（articulate 落盘在事件循环，CTML 命令在 to_thread 工作线程）。
"""

import json
import re
import threading
from pathlib import Path

from ghoshell_moss.core.blueprint.mindflow import Moment
from pydantic import BaseModel

from .cognitive_ground import LynnGround, MemoryIntent, detect_memory_intent
from .upstream_compat.memento_v2 import (
    CommitView,
    Line,
    Memento,
    MomentRecord,
    join_trailers,
    new_filesystem_memento,
)

__all__ = ["LynnCommitView", "LynnMemory", "SearchHit", "sanitize_owner"]

MOSS_MOMENT_TYPE = "moss.moment/v1"
REFLECTION_BY = "memento-reflection"

_OWNER_SAFE = re.compile(r"[^A-Za-z0-9._\-]")
_MECHANICAL_SUMMARY_MAX_CHARS = 600
_MECHANICAL_INPUT_MAX_CHARS = 140
_MECHANICAL_REPLY_MAX_CHARS = 140
_INTENT_INPUT_MAX_CHARS = 4000
_PAIRED_COMMAND_RE = re.compile(
    r"<(?P<name>[A-Za-z_][\w.-]*:[\w.-]+)\b[^>]*>.*?</(?P=name)\s*>",
    re.DOTALL,
)
_TAG_RE = re.compile(r"<[^>]+>", re.DOTALL)


def sanitize_owner(*segments: str) -> str:
    """把任意 scope/id 段拼成合法 Memento owner（FORMAT.md §1 字符集，<=64 字符）。"""
    cleaned = [_OWNER_SAFE.sub("-", seg).strip("-.") for seg in segments if seg]
    owner = ".".join(part for part in cleaned if part) or "lynn"
    if len(owner) > 64:
        # 截断 + 尾部短指纹，保持稳定且不超长。
        import hashlib

        digest = hashlib.sha256(owner.encode("utf-8")).hexdigest()[:8]
        owner = f"{owner[:55]}.{digest}"
    return owner


def _compact_visible_text(text: str, limit: int) -> str:
    visible = text
    previous = None
    while visible != previous:
        previous = visible
        visible = _PAIRED_COMMAND_RE.sub("", visible)
    visible = _TAG_RE.sub("", visible)
    return " ".join(visible.split())[:limit]


def _escape_memento_body(text: str) -> str:
    """摘要正文来自反思/用户衍生文本，不允许伪造 </memento> 边界。"""
    return text.replace("<", "‹").replace(">", "›")


def _moment_to_record(moment: Moment, *, threads: tuple[str, ...] = ()) -> MomentRecord:
    import json

    payload = json.loads(moment.to_json(exclude_perspectives=True, exclude_hint=True))
    return MomentRecord(
        id=moment.id,
        created=moment.created,
        type=MOSS_MOMENT_TYPE,
        payload=payload,
        threads=list(threads),
    )


def _record_to_moment(record: MomentRecord) -> Moment:
    if record.type != MOSS_MOMENT_TYPE:
        raise ValueError(
            f"record {record.id!r} has payload type {record.type!r}, not {MOSS_MOMENT_TYPE!r}"
        )
    return Moment.model_validate(record.payload)


class SearchHit(BaseModel):
    """轨迹中的一次字面命中——返回稳定地址，不是摘要。"""

    moment_id: str
    commit_id: str | None = None
    commit_seq: int | None = None
    frozen: bool
    role: str
    snippet: str


class LynnCommitView(CommitView):
    """Memento v2 view with Reachy's stable, line-local display sequence."""

    seq: int


class LynnMemory:
    """单 owner 的持久对话记忆（Aurelius 方案在旧 wheel 上的等价实现）。"""

    def __init__(
        self,
        root: str | Path,
        owner: str,
        *,
        detail_n: int = 8,
        summary_m: int = 12,
        auto_commit_every: int = 3,
        ground: LynnGround | None = None,
        index_user_sources: tuple[str, ...] = ("input_signal_nucleus", "input", "user"),
    ) -> None:
        if detail_n <= 0:
            raise ValueError("detail_n must be greater than zero")
        if summary_m < -1:
            raise ValueError("summary_m must be -1 or greater")
        if auto_commit_every < 0:
            raise ValueError("auto_commit_every must be zero or greater")
        self._root = Path(root)
        self._owner = owner
        self._detail_n = detail_n
        self._summary_m = summary_m
        self._auto_commit_every = auto_commit_every
        self._ground = ground
        self._index_user_sources = tuple(index_user_sources)
        self._memento: Memento = new_filesystem_memento(self._root, owner)
        if "main" in self._memento.list_lines():
            self._branch = self._memento.get_line("main")
        else:
            self._branch = self._memento.create_line("main")
        self._closed = False
        self._last_intent = MemoryIntent(explicit=False)
        self._last_promotion: dict | None = None
        self._ground_errors: list[str] = []
        # 进程内两个写者域（事件循环的 remember/reflection、to_thread 的 CTML 命令）
        # 全部经此锁串行化；读 branch 指针的渲染也在锁内。
        self._lock = threading.RLock()

    # ── 属性 ────────────────────────────────────────

    @property
    def root(self) -> Path:
        return self._root

    @property
    def owner(self) -> str:
        return self._owner

    @property
    def branch(self) -> Line:
        return self._branch

    @property
    def detail_n(self) -> int:
        return self._detail_n

    # ── 写入 ────────────────────────────────────────

    def remember(self, moment: Moment, *, threads: tuple[str, ...] = ()) -> LynnCommitView | None:
        """Persist one frame and commit explicit user memory immediately.

        ``threads=("failed",)`` 用于被打断/出错的帧："看见 X、尝试、被打断"
        本身是轨迹事件，如实记录但永远不渲染为已完成回合。
        """
        with self._lock:
            record = _moment_to_record(moment, threads=threads)
            self._branch.record(record)
            intent = self._intent_for(moment) if "failed" not in threads else MemoryIntent(
                explicit=False, reason="failed-frame"
            )
            self._last_intent = intent
            if intent.explicit:
                view = self._branch.commit(
                    intent.text,
                    kind="semantic",
                    threads=("user-asserted-memory", intent.category),
                    boundary_moment_id=record.id,
                    by=self._owner,
                )
                sequenced = self._sequence_view(view)
                if self._ground is not None:
                    try:
                        entry = self._ground.promote(
                            text=intent.text,
                            category=intent.category,
                            moment_id=record.id,
                            commit_id=view.id,
                            created=record.created,
                        )
                        self._last_promotion = entry.model_dump(mode="json")
                    except Exception as exc:
                        # Memento 是证据事务。派生 Ground 写入失败不能把已完成的
                        # 对话变成失败回合，也不能回滚其不可变 commit。
                        self._record_ground_error(exc)
                return sequenced
            if (
                self._auto_commit_every > 0
                and len(self._branch.staging()) >= self._auto_commit_every
            ):
                return self._sequence_view(self._branch.commit(
                    self._mechanical_summary(), kind="mechanical", by=self._owner
                ))
            return None

    def semantic_commit(self, summary: str) -> LynnCommitView:
        if not summary.strip():
            raise ValueError("semantic commit summary cannot be empty")
        with self._lock:
            if not self._branch.staging():
                raise ValueError("semantic commit requires at least one staged Moment")
            return self._sequence_view(
                self._branch.commit(summary.strip(), kind="semantic", by=self._owner)
            )

    def reinterpret(
        self, token: str, summary: str, *, by: str | None = None
    ) -> LynnCommitView:
        if not summary.strip():
            raise ValueError("reinterpret summary cannot be empty")
        with self._lock:
            view = self.find_commit(token)
            if view is None:
                raise ValueError(f"commit not found or ambiguous: {token!r}")
            body = join_trailers(summary.strip(), [("Kind", view.note.kind())])
            updated = self._memento.annotate(
                view.id, title=summary.strip(), body=body, by=by or self._owner
            )
            return self._sequence_view(updated)

    def _intent_for(self, moment: Moment) -> MemoryIntent:
        # TODO(bitter-lesson): 这些输入来源名称和 4000 字符观察上限是 Reachy
        # 兼容期的选择。长期应由主线记忆装配机制依据通用、可学习的相关性选择证据，
        # 不要继续扩张另一套人工维护的来源白名单。
        inputs = " ".join(
            _compact_visible_text(
                message.to_content_string(), _INTENT_INPUT_MAX_CHARS
            )
            for source in self._index_user_sources
            for message in moment.percepts.get(source, [])
        )
        if not inputs.strip():
            inputs = _compact_visible_text(
                " ".join(moment.percepts_texts()), _INTENT_INPUT_MAX_CHARS
            )
        return detect_memory_intent(inputs)

    # ── 渲染（历史回合）───────────────────────────────

    def history_turns(
        self,
        *,
        detail_n: int | None = None,
        summary_m: int | None = None,
    ) -> tuple[str, list[tuple[list, str | None]]]:
        """渲染当前 branch 为 (折叠摘要 preamble, [(messages, logos), ...])。

        - preamble：早期 commit 的 ``<memento commit=.. note_seq=..>`` 打戳摘要块，
          调用方应把它附着在第一条真实用户回合前（不伪造模型轮次）；
        - turns：`Moment.to_history_turns` 的原始输出，交由调用方做 pydantic-ai
          适配（Lynn 保有自己的 messages_to_parts）。

        failed 帧参与渲染但其 logos 为已流出的部分文本——与 Lynn 旧
        "打断轮部分输出也入史" 语义一致。
        """
        with self._lock:
            keep_details = self._detail_n if detail_n is None else detail_n
            keep_summaries = self._summary_m if summary_m is None else summary_m
            views = self._sequenced_log()
            committed: list[tuple[MomentRecord, LynnCommitView]] = []
            records_by_commit: dict[str, list[MomentRecord]] = {}
            for view in views:
                records = self._memento.show(view.id).moments
                records_by_commit[view.id] = records
                committed.extend((record, view) for record in records)
            staged = [(record, None) for record in self._branch.staging()]
            ordered = committed + staged
            selected = ordered[-keep_details:] if keep_details > 0 else []
            selected_ids = {record.id for record, _ in selected}
            summary_views = [
                view
                for view in views
                if not any(
                    record.id in selected_ids
                    for record in records_by_commit.get(view.id, [])
                )
            ]
            if keep_summaries == 0:
                summary_views = []
            elif keep_summaries > 0:
                summary_views = summary_views[-keep_summaries:]
            preamble = ""
            if summary_views:
                lines = [
                    f'<memento commit="{view.id}" seq="{view.seq}" '
                    f'note_seq="{view.note_seq}" kind="{view.note.kind()}">'
                    f"{_escape_memento_body(view.summary() or '[mechanical checkpoint]')}"
                    "</memento>"
                    for view in summary_views
                ]
                preamble = "\n".join(lines)
            moments = [_record_to_moment(record) for record, _ in selected]
            turns = list(Moment.to_history_turns(moments))
            return preamble, turns

    # ── 检索（grep 即查询语言）─────────────────────────

    def search(self, keyword: str, *, limit: int = 20, window: int = 80) -> list[SearchHit]:
        """大小写不敏感的原文子串扫描：冻结 commit（新→旧）+ 当前 staging。

        不做语义解析、不建 canonical key——命中返回稳定地址，供
        ``memory_show`` 展开核对；语义判断留给读到证据的模型。
        """
        needle = keyword.strip()
        if not needle:
            raise ValueError("search keyword cannot be empty")
        folded = needle.casefold()
        hits: list[SearchHit] = []
        for record, view in self._records_newest_first():
            if len(hits) >= limit:
                break
            if record.type == MOSS_MOMENT_TYPE:
                moment = _record_to_moment(record)
                searchable = (
                    ("input", " ".join(moment.percepts_texts())),
                    ("logos", moment.logos),
                )
            else:
                searchable = (
                    (
                        "payload",
                        json.dumps(record.payload, ensure_ascii=False, sort_keys=True),
                    ),
                )
            for role, text in searchable:
                index = text.casefold().find(folded)
                if index < 0:
                    continue
                start = max(0, index - window)
                snippet = " ".join(text[start : index + len(needle) + window].split())
                hits.append(
                    SearchHit(
                        moment_id=(
                            moment.id if record.type == MOSS_MOMENT_TYPE else record.id
                        ),
                        commit_id=view.id if view is not None else None,
                        commit_seq=view.seq if view is not None else None,
                        frozen=view is not None,
                        role=role,
                        snippet=snippet,
                    )
                )
                if len(hits) >= limit:
                    break
        return hits

    def find_commit(self, token: str) -> LynnCommitView | None:
        main_matched = [
            view
            for view in self._sequenced_log()
            if token == str(view.seq) or view.id.startswith(token)
        ]
        if len(main_matched) == 1:
            return main_matched[0]
        owner_matched = [
            view for view in self._owner_views() if view.id.startswith(token)
        ]
        return owner_matched[0] if len(owner_matched) == 1 else None

    def describe_commit(self, token: str) -> str:
        with self._lock:
            view = self.find_commit(token)
            if view is None:
                raise ValueError(f"commit not found or ambiguous: {token!r}")
            lines = [
                f"commit seq={view.seq} id={view.id} kind={view.note.kind()}",
                f"summary: {view.summary()}",
            ]
            for record in self._memento.show(view.id).moments:
                if record.type == MOSS_MOMENT_TYPE:
                    moment = _record_to_moment(record)
                    inputs = " | ".join(moment.percepts_texts())
                    lines.append(
                        f"moment={moment.id} input={inputs} logos={moment.logos}"
                    )
                else:
                    payload = json.dumps(record.payload, ensure_ascii=False)
                    lines.append(
                        f"moment={record.id} type={record.type} payload={payload}"
                    )
            return "\n".join(lines)

    def commit_log(self) -> str:
        with self._lock:
            views = self._sequenced_log()
            lines = [f"commits={len(views)} staging={len(self._branch.staging())}"]
            lines.extend(
                f"seq={view.seq} id={view.id} kind={view.note.kind()} "
                f"summary={view.summary() or '[empty]'}"
                for view in views
            )
            return "\n".join(lines)

    def commit_notes(self, token: str) -> list:
        """Return append-only notes for diagnostics without exposing storage internals."""
        with self._lock:
            view = self.find_commit(token)
            if view is None:
                raise ValueError(f"commit not found or ambiguous: {token!r}")
            return self._memento.notes(view.id)

    # ── 反思旁路支持 ─────────────────────────────────

    def reflection_candidates(self) -> list[LynnCommitView]:
        """本 owner 尚无 reflection note 的 mechanical commit（含空正文 legacy）。"""
        with self._lock:
            candidates: list[LynnCommitView] = []
            for view in self._sequenced_log():
                is_legacy_empty = not view.summary().strip()
                if view.note.kind() != "mechanical" and not is_legacy_empty:
                    continue
                if any(note.by == REFLECTION_BY for note in self._memento.notes(view.id)):
                    continue
                candidates.append(view)
            return candidates

    def apply_reflection(self, commit_id: str, summary: str) -> LynnCommitView:
        """追加 LLM 释义 note——不触碰冻结 Moment，原机械索引仍可审计。"""
        with self._lock:
            view = self.find_commit(commit_id)
            if view is None:
                raise ValueError(f"commit not found or ambiguous: {commit_id!r}")
            body = join_trailers(
                summary.strip(), [("Kind", view.note.kind()), ("Reflection", "llm")]
            )
            updated = self._memento.annotate(
                commit_id, title=summary.strip(), body=body, by=REFLECTION_BY
            )
            if self._ground is not None:
                records = self._memento.show(commit_id).moments
                if records:
                    # Reflection 是整理器提出的候选结论，不是用户明确陈述的事实。
                    # 先放入 inbox 并保留稳定证据引用，供未来整理器接纳、迁移或覆盖。
                    try:
                        entry = self._ground.promote(
                            text=summary.strip(),
                            category="inbox",
                            moment_id=records[-1].id,
                            commit_id=commit_id,
                            created=records[-1].created,
                            confidence="reflected",
                            source=REFLECTION_BY,
                        )
                        self._last_promotion = entry.model_dump(mode="json")
                    except Exception as exc:
                        self._record_ground_error(exc)
            return self._sequence_view(updated)

    def commit_transcript(self, commit_id: str, *, max_chars: int) -> str:
        """反思器的有界可见原文——只含 percepts 与 logos，永不含隐藏思维链。"""
        lines: list[str] = []
        with self._lock:
            for record in self._memento.show(commit_id).moments:
                moment = _record_to_moment(record)
                for messages in moment.percepts.values():
                    for message in messages:
                        text = message.to_content_string().strip()
                        if text:
                            lines.append(f"input: {text}")
                if moment.logos.strip():
                    lines.append(f"logos: {moment.logos.strip()}")
        return "\n".join(lines)[:max_chars]

    # ── 内部 ────────────────────────────────────────

    def _records_newest_first(self) -> list[tuple[MomentRecord, CommitView | None]]:
        pairs: list[tuple[MomentRecord, CommitView | None]] = []
        seen: set[str] = set()
        with self._lock:
            for line_name in reversed(self._memento.list_lines()):
                for record in reversed(self._memento.get_line(line_name).staging()):
                    key = f"{line_name}:{record.id}"
                    if key not in seen:
                        pairs.append((record, None))
                        seen.add(key)
            for view in reversed(self._owner_views()):
                for record in reversed(self._memento.show(view.id).moments):
                    key = f"{view.id}:{record.id}"
                    if key not in seen:
                        pairs.append((record, view))
                        seen.add(key)
        return pairs

    def _sequenced_log(self) -> list[LynnCommitView]:
        return [
            LynnCommitView.model_validate({**view.model_dump(), "seq": seq})
            for seq, view in enumerate(self._branch.log(), start=1)
        ]

    def _sequence_view(self, view: CommitView) -> LynnCommitView:
        for candidate in self._sequenced_log():
            if candidate.id == view.id:
                return candidate
        raise ValueError(f"commit {view.id!r} is not reachable from line main")

    def _owner_views(self) -> list[LynnCommitView]:
        result: list[LynnCommitView] = []
        for seq, ref in enumerate(self._memento.log(), start=1):
            line = self._memento.get_line(ref.branch)
            view = next((item for item in line.log() if item.id == ref.commit_id), None)
            if view is not None:
                result.append(
                    LynnCommitView.model_validate({**view.model_dump(), "seq": seq})
                )
        return result

    def _mechanical_summary(self) -> str:
        records = self._branch.staging()
        extracts: list[str] = []
        for record in records:
            moment = _record_to_moment(record)
            inputs = " ".join(
                message.to_content_string()
                for source in self._index_user_sources
                for message in moment.percepts.get(source, [])
            )
            user_text = _compact_visible_text(inputs, _MECHANICAL_INPUT_MAX_CHARS)
            if not user_text:
                continue
            reply_text = _compact_visible_text(moment.logos, _MECHANICAL_REPLY_MAX_CHARS)
            line = f"- user={user_text}"
            if reply_text:
                line += f" reply={reply_text}"
            extracts.append(line)
        # CommitView.summary() 会优先采用首行标题，因此把有界摘录放在首行，
        # 让折叠历史仍有实际信息，而不是只暴露通用的 "moments=N" 标签。
        title_bits = [item.removeprefix("- ") for item in extracts]
        title = " | ".join(title_bits)[:240]
        if not title:
            title = f"[extractive mechanical index] moments={len(records)}"
        lines = [title, f"[extractive mechanical index] moments={len(records)}", *extracts]
        body = "\n".join(lines)
        if len(body) <= _MECHANICAL_SUMMARY_MAX_CHARS:
            return body
        suffix = "\n[truncated]"
        return body[: _MECHANICAL_SUMMARY_MAX_CHARS - len(suffix)].rstrip() + suffix

    def _record_ground_error(self, exc: Exception) -> None:
        self._ground_errors.append(f"{type(exc).__name__}: {exc}")
        del self._ground_errors[:-10]

    def inspect(self) -> dict:
        with self._lock:
            commits = self._sequenced_log()
            head = commits[-1] if commits else None
            return {
                "root": str(self._root),
                "owner": self._owner,
                "line": self._branch.name,
                "staging_count": len(self._branch.staging()),
                "commit_count": len(commits),
                "head_commit_id": head.id if head else None,
                "detail_n": self._detail_n,
                "summary_m": self._summary_m,
                "auto_commit_every": self._auto_commit_every,
                "reflection_pending": len(self.reflection_candidates()),
                "last_intent": self._last_intent.model_dump(mode="json"),
                "last_promotion": self._last_promotion,
                "ground_errors": list(self._ground_errors),
                "ground": self._ground.inspect() if self._ground is not None else None,
            }

    def close(self) -> None:
        if not self._closed:
            self._closed = True
