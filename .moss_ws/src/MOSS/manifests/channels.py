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

from ghoshell_moss import new_shell_main_channel
from ghoshell_moss.channels.fractal_hub import matrix_fractal_hub_channel_factory
from ghoshell_moss.channels.mcp_hub import MCPHubChannel
from ghoshell_moss.core.blueprint.channel_builder import new_command
from ghoshell_moss.core.ctml.shell.ctml_main import inject_system_primitives
from ghoshell_moss.core.ctml.shell.primitives import branch
from ghoshell_moss.core.speech import SpeechChannelModule
from ghoshell_moss.channels.app_store_channel import AppStoreChannel
from framework.apps.memory.storage_memory import memory_chan
from framework.apps.memory.lynn_memento_channel import lynn_memento_chan
from framework.apps.volc_websearch import websearch_chan
from framework.macro.commands import run_macro, save_macro
from framework.identity import identity_chan
from framework.channels.environment import environment_chan

main = new_shell_main_channel(description="Default MOSS main channel with app store")

# -- 系统原语 --------------------------------------------------
inject_system_primitives(main)
# branch/condition 原语默认在 extended 里，这里单独注入（不引入 loop/sample/wait 等其他实验原语）
main.build.add_command(new_command(branch))

# -- App Store ---------------------------------------------------
main.import_channels(AppStoreChannel(name='apps'))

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
# Lynn 长期记忆轨迹: search/show/log 对模型可见 (always_observe),
# commit/reinterpret/inspect 为人工运维面 (visible=False)。
main.import_channels(lynn_memento_chan)
main.import_channels(websearch_chan)
# -- identity(挂 main、与 reachy_mini 平级的 body-agnostic channel)--
main.import_channels(identity_chan)
# -- environment(每帧注入时间/日期/运行时长, 背景感知, 不做 command)--
main.import_channels(environment_chan)
# -- macro --------------------------------------------------
main.build.add_command(new_command(save_macro, name="save_macro", always_observe=True))
main.build.add_command(new_command(run_macro, name="run_macro", always_observe=True))
