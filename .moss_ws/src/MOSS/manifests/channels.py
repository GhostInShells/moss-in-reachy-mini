import os
from ghoshell_moss.host.app_store_channel import AppStoreChannel

from framework.apps.agent_task import AgentTaskChannel
from framework.apps.live.douyin_live import DouyinLiveChannel
from framework.apps.volc_websearch import VolcWebsearchChannel

# 定义环境发现的 apps.
apps = AppStoreChannel(name='apps')

# websearch = VolcWebsearchChannel(
#     name="websearch",
#     description="A channel for web search",
#     api_key=os.environ["VOLC_WEBSEARCH_API_KEY"],
# )


# douyin_live = DouyinLiveChannel()

# agent_task = AgentTaskChannel(
#     name="task",
#     description="擅长处理复杂任务，所有复杂任务都可以代理给这个channel来异步完成",
#     instructions="你是一个任务助手，你需要通过给你的目标，规划路径并拆解子任务，最终完成这个目标，你的每个任务内容都需要用文件存储起来",
#     agent_id="main_agent",
# )