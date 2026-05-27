from ghoshell_moss.host.providers import (
    WorkspaceSessionProvider,
    ZenohTopicServiceProvider,
    WorkspaceLoggerProvider,
    HostEnvZenohProvider,
    HostEnvConfigStoreProvider,
)
from ghoshell_moss.host.providers.tts_service_provider import TTSServiceProvider
from ghoshell_moss.host.providers.speech_service_provider import TTSSpeechServiceProvider
from moss_in_reachy_mini.audio.player import ReachyMiniStreamPlayerProvider
from ghoshell_moss.core.resources.memory_registry import InMemoryResourceRegistryProvider
from ghoshell_moss.host.fractal.zenoh_fractal import ZenohFractalHubProvider, ZenohFractalCellContractProvider

from framework.apps.memory.storage_memory import SimpleMemoryProvider
from framework.apps.volc_websearch import VolcWebsearchProvider
from framework.apps.agent_task import AgentTaskProvider

moss_session_provider = WorkspaceSessionProvider()

config_store_provider = HostEnvConfigStoreProvider()

zenoh_session_provider = HostEnvZenohProvider()

logger_provider = WorkspaceLoggerProvider()

topic_service_provider = ZenohTopicServiceProvider()

# audio player and speech

player_service_provider = ReachyMiniStreamPlayerProvider()

tts_service_provider = TTSServiceProvider()

speech_service_provider = TTSSpeechServiceProvider()

resources_provider = InMemoryResourceRegistryProvider()

fractal_hub_provider = ZenohFractalHubProvider()

fractal_node_provider = ZenohFractalCellContractProvider()

# ...
simple_memory_provider = SimpleMemoryProvider()

volc_websearch_provider = VolcWebsearchProvider()

agent_task_provider = AgentTaskProvider()
