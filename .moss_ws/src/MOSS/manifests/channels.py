import os
from ghoshell_moss.host.app_store_channel import AppStoreChannel

from framework.apps.live.douyin_live import DouyinLiveChannel
from framework.apps.volc_websearch import VolcWebsearchChannel

# 定义环境发现的 apps.
apps = AppStoreChannel(name='apps')

websearch = VolcWebsearchChannel(
    name="websearch",
    description="A channel for web search",
    api_key=os.environ["VOLC_WEBSEARCH_API_KEY"],
)


douyin_live = DouyinLiveChannel()