import asyncio
from abc import ABC, abstractmethod
from typing import Optional

import yaml
from ghoshell_common.helpers import uuid
from ghoshell_moss.contracts import ConfigType, YamlConfigStore, Workspace, Storage
from ghoshell_moss.core.blueprint.memento import Moment
from ghoshell_moss.core.blueprint.session import Session
from ghoshell_moss.message import Message
from pydantic import BaseModel, Field

from framework.inject import Inject, inject_from


# ── 兼容定义：moss upgrade 后 ghoshell_moss.core.blueprint.conversation 已删除 ──

class ConversationMeta(BaseModel):
    """对话元数据（替代旧版 ghoshell_moss.core.blueprint.conversation.ConversationMeta）。"""
    id: str = Field(default_factory=uuid, description="对话 ID")
    namespace: str = Field(default="", description="所属 scope")


class Conversation(ABC):
    """对话 ABC（替代旧版 ghoshell_moss.core.blueprint.conversation.Conversation）。"""

    @abstractmethod
    def meta(self) -> ConversationMeta:
        pass

    @abstractmethod
    def append(self, moment: Moment) -> None:
        pass

    def history(self, reverse_order: bool = True) -> list[Moment]:
        raise NotImplementedError

    def save(self, compact: bool | None = None) -> asyncio.Future[ConversationMeta]:
        raise NotImplementedError

_INDEX_FILENAME = ".convo_index.yml"
_JSONL_FILENAME = "conversations.jsonl"


class ConversationConfig(ConfigType):
    """Conversation 全局配置，存储在 .moss_ws/configs/conversation/conversation.yml。"""

    @classmethod
    def conf_name(cls) -> str:
        return "conversation"

    max_turns: int = Field(
        default=20,
        description="保留的最大对话轮次数，超过部分被截断。",
    )


class _TurnRecord(BaseModel):
    """单轮记录：用户输入文本 + Moment 完整 JSON + 模型输出的 logos 文本。"""

    user_input: str = Field(default="")
    moment_json: str = Field(default="")
    logos: str = Field(default="")


class _FileData(BaseModel):
    """对话文件的顶层结构。"""

    meta: ConversationMeta = Field(default_factory=ConversationMeta)
    turns: list[_TurnRecord] = Field(default_factory=list)


class LocalConversation(Conversation):
    """本地文件存储的 Conversation 实现。

    每个 conversation 对应一个 JSON 文件：
    .moss_ws/runtime/conversations/{scope}/{conversation_id}.convo.json
    """

    def __init__(
        self,
        meta: ConversationMeta,
        turns: list[_TurnRecord],
        config: ConversationConfig,
        storage: Storage,
        filename: str,
    ) -> None:
        self._meta = meta
        self._turns = turns
        self._config = config
        self._storage = storage
        self._filename = filename
        self._dirty = False

    # ── Conversation ABC ────────────────────────────

    def meta(self) -> ConversationMeta:
        return self._meta

    @staticmethod
    def _extract_user_input(moment: Moment) -> str:
        parts: list[str] = []
        for msg in moment.percepts_messages():
            if msg.meta.tag == "system":
                continue
            text = msg.to_content_string().strip()
            if text:
                parts.append(text)
        return "\n".join(parts)

    def append(self, moment: Moment) -> None:
        logos = moment.previous_executed_logos()
        record = _TurnRecord(
            user_input=self._extract_user_input(moment),
            moment_json=moment.to_json(exclude_perspectives=True),
            logos=logos,
        )
        self._turns.append(record)
        self._dirty = True

    def history(self, reverse_order: bool = True) -> list[Moment]:
        turns = reversed(self._turns) if reverse_order else self._turns
        result = []
        for record in turns:
            if record.moment_json:
                result.append(Moment.model_validate_json(record.moment_json))
        return result

    def get_effective_messages(self) -> list[Message]:
        max_turns = self._config.max_turns
        effective = self._turns[-max_turns:] if max_turns > 0 else self._turns
        skipped = len(self._turns) - len(effective)
        messages = []
        if skipped > 0:
            messages.append(
                Message.new(tag="system", name="__history_truncation__").with_content(
                    f"<history_truncated>{skipped} earlier turns omitted</history_truncated>"
                )
            )
        for record in effective:
            if record.moment_json:
                moment = Moment.model_validate_json(record.moment_json)
                messages.extend(moment.as_request_messages())
        return messages

    def save(self, compact: bool | None = None) -> asyncio.Future[ConversationMeta]:
        loop = asyncio.get_event_loop()
        return loop.run_in_executor(None, self._sync_save)

    def _sync_save(self) -> ConversationMeta:
        if not self._dirty and self._storage.exists(self._filename):
            return self._meta
        data = _FileData(meta=self._meta, turns=self._turns)
        content = data.model_dump_json(indent=2, exclude_none=True, ensure_ascii=False)
        self._storage.put(self._filename, content.encode("utf-8"))
        self._dirty = False
        return self._meta

    # ── helpers ─────────────────────────────────────

    def append_with_logos(self, moment: Moment, logos: str) -> None:
        record = _TurnRecord(
            user_input=self._extract_user_input(moment),
            moment_json=moment.to_json(exclude_perspectives=True),
            logos=logos,
        )
        self._turns.append(record)
        self._dirty = True

    def flush(self) -> ConversationMeta:
        return self._sync_save()

    @property
    def turns(self) -> list[_TurnRecord]:
        return self._turns

    @property
    def turn_count(self) -> int:
        return len(self._turns)

    @property
    def config(self) -> ConversationConfig:
        return self._config


class LocalConversationStore:
    """本地文件 ConversationStore。

    通过 IoC 容器注入 Workspace + Session，自动推导存储路径。

    目录结构：
    .moss_ws/runtime/conversations/{scope}/
    ├── .convo_index.yml         # current_id 指针
    ├── conversations.jsonl       # 全量索引（ConversationMeta 列表）
    └── {id}.convo.json           # 对话文件
    """

    _ws = Inject(Workspace)
    _session = Inject(Session)

    def __init__(self) -> None:
        self._config_store: Optional[YamlConfigStore] = None

    def bootstrap(self, container) -> None:
        inject_from(self, container)

    def _storage(self) -> Storage:
        scope = self._session.session_scope
        return self._ws.runtime().sub_storage("conversations").sub_storage(scope)

    def _config(self) -> ConversationConfig:
        if self._config_store is None:
            config_storage = self._ws.configs().sub_storage("conversation")
            self._config_store = YamlConfigStore(config_storage)
        return self._config_store.get_or_create(ConversationConfig())

    def _filename(self, conversation_id: str) -> str:
        return f"{conversation_id}.convo.json"

    # ── index 读写 ──────────────────────────────────

    def _read_index(self) -> str | None:
        """读取 .convo_index.yml 中的 current_id，不存在返回 None。"""
        storage = self._storage()
        if not storage.exists(_INDEX_FILENAME):
            return None
        raw = storage.get(_INDEX_FILENAME).decode("utf-8")
        data = yaml.safe_load(raw) or {}
        return data.get("current_id") or None

    def _write_index(self, conversation_id: str) -> None:
        """写入 .convo_index.yml。"""
        content = yaml.dump({"current_id": conversation_id}, allow_unicode=True)
        self._storage().put(_INDEX_FILENAME, content.encode("utf-8"))

    # ── jsonl 索引 ──────────────────────────────────

    def _append_jsonl(self, meta: ConversationMeta) -> None:
        """向 conversations.jsonl 追加一行 ConversationMeta。"""
        line = meta.model_dump_json(exclude_none=True, ensure_ascii=False) + "\n"
        storage = self._storage()
        if storage.exists(_JSONL_FILENAME):
            existing = storage.get(_JSONL_FILENAME).decode("utf-8")
            content = existing + line
        else:
            content = line
        storage.put(_JSONL_FILENAME, content.encode("utf-8"))

    def list_all(self) -> list[ConversationMeta]:
        """列出当前 scope 下所有对话。"""
        storage = self._storage()
        if not storage.exists(_JSONL_FILENAME):
            return []
        raw = storage.get(_JSONL_FILENAME).decode("utf-8")
        metas = []
        for line in raw.strip().split("\n"):
            if line.strip():
                metas.append(ConversationMeta.model_validate_json(line))
        return metas

    # ── 主要操作 ────────────────────────────────────

    def get_current(self) -> LocalConversation:
        """加载当前对话（从 .convo_index.yml 读取 current_id）。不存在则自动创建。"""
        current_id = self._read_index()
        if current_id is not None:
            storage = self._storage()
            filename = self._filename(current_id)
            if storage.exists(filename):
                return self._load(current_id, storage, filename)
        return self.create()

    def get(self, conversation_id: str) -> LocalConversation:
        """按 ID 加载指定对话。"""
        storage = self._storage()
        filename = self._filename(conversation_id)
        if not storage.exists(filename):
            raise FileNotFoundError(f"conversation {conversation_id} not found")
        return self._load(conversation_id, storage, filename)

    def create(self, conversation_id: str | None = None) -> LocalConversation:
        """创建新对话，更新 index 和 jsonl，设为 current。"""
        cid = conversation_id or uuid()
        storage = self._storage()
        filename = self._filename(cid)
        convo = self._create(cid, storage, filename)
        self._write_index(cid)
        self._append_jsonl(convo.meta())
        return convo

    def switch(self, conversation_id: str) -> LocalConversation:
        """切换到指定对话，更新 index。"""
        convo = self.get(conversation_id)
        self._write_index(conversation_id)
        return convo

    def _create(
        self, conversation_id: str, storage: Storage, filename: str
    ) -> LocalConversation:
        meta = ConversationMeta(
            id=conversation_id,
            namespace=self._session.session_scope,
        )
        return LocalConversation(
            meta=meta,
            turns=[],
            config=self._config(),
            storage=storage,
            filename=filename,
        )

    def _load(
        self, conversation_id: str, storage: Storage, filename: str
    ) -> LocalConversation:
        raw = storage.get(filename).decode("utf-8")
        data = _FileData.model_validate_json(raw)
        return LocalConversation(
            meta=data.meta,
            turns=data.turns,
            config=self._config(),
            storage=storage,
            filename=filename,
        )

    @property
    def config(self) -> ConversationConfig:
        return self._config()
