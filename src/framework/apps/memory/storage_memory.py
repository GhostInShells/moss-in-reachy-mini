from typing import Optional

from ghoshell_container import IoCContainer
from ghoshell_moss import Message, Text, PyChannel
from ghoshell_moss.contracts import ConfigType, YamlConfigStore, Workspace, Storage
from ghoshell_moss.core.blueprint.session import Session
from ghoshell_moss.core.concepts.channel import ChannelRuntime
from pydantic import Field

from framework.inject import Inject, inject_from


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


class SimpleMemoryChannel(PyChannel):
    """Memory channel — session_scope 隔离的文件持久化记忆。

    路径约定: .moss_ws/runtime/<session_scope>/simple_memory/
    """

    _ws = Inject(Workspace)
    _session = Inject(Session)

    def __init__(
        self,
        name: str = "memory",
        description: str = "你的记忆存储和读取通道",
    ):
        super().__init__(name=name, description=description)
        self._meta_config: MetaConfig | None = None

    def bootstrap(self, container: Optional[IoCContainer] = None) -> ChannelRuntime:
        inject_from(self, container)
        self.build.command()(self.refresh)
        self.build.context_messages(self.context_messages)
        return super().bootstrap(container)

    def _storage(self) -> Storage:
        scope = self._session.session_scope
        return self._ws.runtime().sub_storage("sessions").sub_storage(scope).sub_storage("simple_memory")

    def _meta(self) -> MetaConfig:
        if self._meta_config is None:
            store = YamlConfigStore(self._storage())
            self._meta_config = store.get_or_create(MetaConfig())
        return self._meta_config

    async def refresh(self, text__: str, part: str):
        self._storage().put(f"{part}.md", text__.encode())

    async def context_messages(self):
        storage = self._storage()
        meta = self._meta()
        msgs = []

        # 人格
        personality = _read_md(storage, meta.personality_md)
        behavior_preference = _read_md(storage, meta.behavior_preference_md)
        mood_base = _read_md(storage, meta.mood_base_md)
        personality_contents = []
        if personality:
            personality_contents.append(Text(text=f"personality: {personality}"))
        if behavior_preference:
            personality_contents.append(Text(text=f"behavior_preference: {behavior_preference}"))
        if mood_base:
            personality_contents.append(Text(text=f"mood_base: {mood_base}"))
        msgs.append(Message.new(tag="system", name="__personality__").with_content(
            *personality_contents
        ))

        # 记忆
        autobiographical_memory = _read_md(storage, meta.autobiographical_memory_md)
        summary_memory = _read_md(storage, meta.summary_memory_md)
        consciousness_memory = _read_md(storage, meta.consciousness_memory_md)
        memory_contents = []
        if autobiographical_memory:
            memory_contents.append(Text(text=f"autobiographical_memory: {autobiographical_memory}"))
        if summary_memory:
            memory_contents.append(Text(text=f"summary_memory: {summary_memory}"))
        if consciousness_memory:
            memory_contents.append(Text(text=f"consciousness_memory: {consciousness_memory}"))
        msgs.append(Message.new(tag="system", name="__memory__").with_content(
            *memory_contents
        ))

        msgs.append(Message.new(tag="system", name="__memory_settings__").with_content(
            Text(text=f"Config: {meta.model_dump_json()}"),
        ))
        return msgs
