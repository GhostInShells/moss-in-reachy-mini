"""Legacy Reachy Mini Storage Memory implementation.

This module is intentionally retained as orphaned historical code. It is not
imported by the channel or provider manifests, so Reachy Mini cannot construct
``SimpleMemory`` or mount this module's overwrite-style ``memory`` channel.

TODO(moss-main-rejoin): Reachy Mini 回合 MOSShell 主线后删除这份兼容期孤岛实现。
在此之前禁止重新装配；Lynn 当前唯一生效的记忆入口是
``lynn_memento_channel.memory_chan``。
"""

from ghoshell_container import IoCContainer, Provider, INSTANCE
from ghoshell_moss import Message, Text, new_channel
from ghoshell_moss.contracts import ConfigType, YamlConfigStore, Workspace, Storage
from ghoshell_moss.core import CommandUtil
from ghoshell_moss.core.blueprint.session import Session
from pydantic import Field


class MetaConfig(ConfigType):
    @classmethod
    def conf_name(cls) -> str:
        return ".memory_meta"

    personality_md: str = Field(default="personality.md")
    behavior_preference_md: str = Field(default="behavior_preference.md")
    mood_base_md: str = Field(default="mood_base.md")

    autobiographical_memory_md: str = Field(default="autobiographical_memory.md")
    summary_memory_md: str = Field(default="summary_memory.md")
    consciousness_memory_md: str = Field(default="consciousness_memory.md")


def _read_md(storage: Storage, filename: str) -> str:
    if not storage.exists(filename):
        return ""
    return storage.get(filename).decode()


class SimpleMemory:
    """Memory channel — session_scope 隔离的文件持久化记忆。

    路径约定: .moss_ws/runtime/memory/<session_scope>/
    """
    def __init__(
        self,
        ws: Workspace,
        session: Session,
    ):
        self._ws = ws
        self._session = session

        self._meta_config: MetaConfig | None = None

    def storage(self) -> Storage:
        scope = self._session.session_scope
        return self._ws.runtime().sub_storage("memory").sub_storage(scope)

    def meta(self) -> MetaConfig:
        if self._meta_config is None:
            store = YamlConfigStore(self.storage())
            self._meta_config = store.get_or_create(MetaConfig())
        return self._meta_config

    async def refresh(self, text__: str, part: str):
        self.storage().put(f"{part}.md", text__.encode())


class SimpleMemoryProvider(Provider[SimpleMemory]):
    def singleton(self) -> bool:
        return True

    def factory(self, con: IoCContainer) -> INSTANCE:
        ws = con.force_fetch(Workspace)
        session = con.force_fetch(Session)
        return SimpleMemory(ws, session)


# 仅保留历史 channel 定义；运行时 manifest 不导入该对象。
memory_chan = new_channel(name="memory", description="Memory channel")


@memory_chan.build.command()
async def refresh(text__: str, part: str):
    """
    更新指定记忆分区的持久化内容。

    :param text__: 要写入记忆的 Markdown 文本内容
    :param part: 记忆分区名称（如 personality, autobiographical_memory 等），写入为 {part}.md
    """
    memory = CommandUtil.get_contract(SimpleMemory)
    return await memory.refresh(text__, part)


@memory_chan.build.instruction
async def instruction() -> str:
    memory = CommandUtil.get_contract(SimpleMemory)
    storage = memory.storage()
    meta = memory.meta()
    msgs = [f"Config: {meta.model_dump_json()}"]

    # 人格
    personality = _read_md(storage, meta.personality_md)
    behavior_preference = _read_md(storage, meta.behavior_preference_md)
    mood_base = _read_md(storage, meta.mood_base_md)
    if personality:
        msgs.append(f"personality: {personality}")
    if behavior_preference:
        msgs.append(f"behavior_preference: {behavior_preference}")
    if mood_base:
        msgs.append(f"mood_base: {mood_base}")

    # 记忆
    autobiographical_memory = _read_md(storage, meta.autobiographical_memory_md)
    summary_memory = _read_md(storage, meta.summary_memory_md)
    consciousness_memory = _read_md(storage, meta.consciousness_memory_md)
    if autobiographical_memory:
        msgs.append(f"autobiographical_memory: {autobiographical_memory}")
    if summary_memory:
        msgs.append(f"summary_memory: {summary_memory}")
    if consciousness_memory:
        msgs.append(f"consciousness_memory: {consciousness_memory}")

    return "\n".join(msgs)
