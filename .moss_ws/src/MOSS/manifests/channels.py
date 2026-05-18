import os
from ghoshell_moss import PyChannel
from ghoshell_moss.host.app_store_channel import AppStoreChannel

from framework.apps.volc_websearch import VolcWebsearchChannel

# 定义环境发现的 apps.
apps = AppStoreChannel(name='apps')

websearch = VolcWebsearchChannel(
    name="websearch",
    description="A channel for web search",
    api_key=os.environ["VOLC_WEBSEARCH_API_KEY"],
)

foo = PyChannel(name='foo')

@foo.build.command()
async def add(a: int, b: int):
    return a + b