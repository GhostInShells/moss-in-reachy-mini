# MOSS Main Channel manifest.
#
# FastAPI-like entry point: 创建 CTML shell 的主 channel (__main__)。
# 在这里可以 import_channels（树挂载）、with_module（能力叠加）、with_state（排他切换）。
# 所有组合显式可见，零隐式逻辑。
#
# 如果这个文件没有定义 name == "__main__" 的 channel，MossRuntime 会使用默认空白 main。
#
# Mode 复用全局 main 的最简方式：
#     from MOSS.manifests.channels import main
#     然后继续 inject_system_primitives(main, extended=True) 或 import_channels 等。
#     MergedManifests 合并时 mode 的 __main__ 完全覆盖全局 (K5)。

from ghoshell_moss import new_shell_main_channel
from ghoshell_moss.channels.app_store_channel import AppStoreChannel
from ghoshell_moss.channels.fractal_hub import matrix_fractal_hub_channel_factory
from ghoshell_moss.channels.mcp_hub import MCPHubChannel
from ghoshell_moss.core.blueprint.channel_builder import new_command
from ghoshell_moss.core.ctml.shell.ctml_main import inject_system_primitives
from ghoshell_moss.core.speech import SpeechChannelModule

from framework.apps.agent_task import agent_task_chan
from framework.apps.memory.storage_memory import memory_chan
from framework.apps.volc_websearch import websearch_chan
from framework.macro.commands import run_macro, save_macro

main = new_shell_main_channel()

# -- 系统原语 --------------------------------------------------
inject_system_primitives(main, extended=True)

# -- macro --------------------------------------------------
main.build.add_command(new_command(save_macro, name="save_macro", always_observe=True))
main.build.add_command(new_command(run_macro, name="run_macro", always_observe=True))

# -- Speech --------------------------------------------------
main.with_module(SpeechChannelModule())

# -- fractal hub ---------------------------------------------
main.import_channels(matrix_fractal_hub_channel_factory())

# -- app store ---------------------------------------------
main.import_channels(AppStoreChannel())

# -- MCP Hub -------------------------------------------------
main.import_channels(MCPHubChannel(name='mcp', scopes=['ghost', 'mode']))

# -- Channels ----------------------------------------------------
main.import_channels(memory_chan)
main.import_channels(websearch_chan)
main.import_channels(agent_task_chan)
