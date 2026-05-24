import os

from ghoshell_moss.host.app_store_channel import AppStoreChannel

from framework.apps.memory.storage_memory import SimpleMemoryChannel
from framework.apps.volc_websearch import VolcWebsearchChannel
from framework.apps.agent_task import AgentTaskChannel

apps = AppStoreChannel(name='apps')
memory = SimpleMemoryChannel()
websearch = VolcWebsearchChannel(
    name="websearch",
    description="搜索互联网获取最新信息，返回标题、内容摘要、发布时间和来源",
    api_key=os.environ.get("VOLC_WEBSEARCH_API_KEY", ""),
)
agent_task = AgentTaskChannel(
    name="agent_task",
    description="启动后台任务执行复杂研究、分析和文件操作。任务完成后通过 context 自动通知结果。",
    instructions="你是一个研究助手，负责执行用户分配的后台任务。使用可用工具完成工作，并将结果保存到文件。",
    agent_id="lynn",
)
