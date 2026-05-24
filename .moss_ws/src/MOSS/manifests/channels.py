from ghoshell_moss.host.app_store_channel import AppStoreChannel

from framework.apps.memory.storage_memory import SimpleMemoryChannel

apps = AppStoreChannel(name='apps')
memory = SimpleMemoryChannel()
