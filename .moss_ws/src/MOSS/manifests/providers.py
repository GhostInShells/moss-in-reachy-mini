# MOSS IoC Provider manifest.
#
# 声明依赖注入的工厂：每个 Provider 实例声明"这个接口由这个工厂生产"。
# Matrix 启动时通过 scan_package 自动发现 → isinstance(obj, Provider) 过滤
# → 以 contract() 返回值（接口的 Python import path）为键注入 IoC 容器。
#
# 模式约定：定义一个模块级 Provider 实例，变量名自解释。
# mode 的 providers 叠加在全局之上（list.extend），不会覆盖全局的绑定。

from ghoshell_moss.host.providers import (
    HostSessionProvider,
    ZenohTopicServiceProvider,
    HostLoggerProvider,
    HostEnvZenohProvider,
    HostEnvConfigStoreProvider,
)
from ghoshell_moss.host.providers.tts_service_provider import TTSServiceProvider
from ghoshell_moss.host.providers.audio_player_provider import AudioPlayerProvider
from ghoshell_moss.core.resources.memory_registry import InMemoryResourceRegistryProvider
from ghoshell_moss.host.fractal.zenoh_fractal import ZenohFractalHubProvider, ZenohFractalCellContractProvider

from framework.apps.memory.lynn_memento_channel import (
    LynnGroundProvider,
    LynnMemoryProvider,
)
from framework.audio import PatchedTTSSpeechProvider
from framework.apps.volc_websearch import VolcWebsearchProvider
from framework.macro.repository import MacroRepositoryProvider
from framework.identity import IdentityServiceProvider, PersonBinderProvider

moss_session_provider = HostSessionProvider()

config_store_provider = HostEnvConfigStoreProvider()

zenoh_session_provider = HostEnvZenohProvider()

logger_provider = HostLoggerProvider()

topic_service_provider = ZenohTopicServiceProvider()

# audio player and speech

player_service_provider = AudioPlayerProvider()

tts_service_provider = TTSServiceProvider()

# 打断安全替换 wheel 的 TTSSpeechServiceProvider: clear 传导到 tts.clear(),
# 否则打断前已 commit 的僵尸 batch 队头阻塞打断后的新语音 (见该模块 docstring)。
speech_service_provider = PatchedTTSSpeechProvider()

resources_provider = InMemoryResourceRegistryProvider()

fractal_hub_provider = ZenohFractalHubProvider()

fractal_node_provider = ZenohFractalCellContractProvider()

# ===== project
# 旧 Storage Memory 源码有意作为历史孤岛保留。本 manifest 既不导入也不声明
# SimpleMemoryProvider，因此运行时无法构造或读取它。若在 Memento 旁重新暴露其
# 覆盖式 API，会让模型同时面对两套相互矛盾的记忆语义。
#
# TODO(moss-main-rejoin): Reachy 升级到 MOSShell 主线后，使用上游 ghost_home
# Ground/Memento 正式装配替换这两个临时 Provider。
lynn_ground_provider = LynnGroundProvider()
lynn_memory_provider = LynnMemoryProvider()
websearch_provider = VolcWebsearchProvider()
macro_repository_provider = MacroRepositoryProvider()
identity_service_provider = IdentityServiceProvider()
person_binder_provider = PersonBinderProvider()
