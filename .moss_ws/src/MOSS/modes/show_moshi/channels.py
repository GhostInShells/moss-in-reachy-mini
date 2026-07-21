# Mode 的 main channel。
# Mode 的 __main__ channel 是唯一的生效 main channel。
#
# 两种构建模式：
#
# 1. 从零构建（推荐 — 独立 mode）：
#    from ghoshell_moss import new_default_shell_main_channel
#    main = new_default_shell_main_channel(description="...")
#    # 在 main 上追加 command 或 compose sub-channel...
#
# 2. 复用全局 main（mode 作为全局的增量改造）：
#    from MOSS.manifests.channels import main
#    # 在 main 上追加改造...

from ghoshell_moss.channels.app_store_channel import AppStoreChannel
from ghoshell_moss.channels.mac_channel import new_mac_control_channel
from ghoshell_moss.channels.terminal_channel import new_terminal_channel
from ghoshell_moss.channels.mermaid_draw import new_mermaid_channel
from ghoshell_moss.channels.web_bookmark import new_web_bookmark_channel
from ghoshell_moss.contracts.workspace import Workspace

from framework.channels.editor import (
    WorkspaceFileResolver,
    build_editor_channel,
)
from framework.desktop import desktop_chan
from moss_in_reachy_mini.channel import reachy_mini_chan

from MOSS.manifests.channels import main

# 通用编辑器 channel（pin 模型）。根锚在 workspace assets：AI 通过 pin 声明可编辑文件，
# 之后 write_file/edit_file/create_file 才放行。moshi 备课态进出时靠「不过大脑」的
# command signal（<editor:pin .../>）声明当前课程可编辑范围——约束闭合在此 channel 内部。
# root 在 bootstrap 期回填（import 期还没有 IoC 容器）。
_file_resolver = WorkspaceFileResolver(root=None)
editor_chan = build_editor_channel(_file_resolver)


def _wire_editor(channel, container) -> None:
    workspace = container.force_fetch(Workspace)
    _file_resolver.set_root(workspace.assets().abspath())


editor_chan.on_bootstrap(_wire_editor)

main.import_channels(
    editor_chan,
    desktop_chan,
    reachy_mini_chan,
    # new_mac_control_channel(name='mac'),
    # new_mermaid_channel(name='mermaid'),
    # new_terminal_channel(name='bash'),
    # new_web_bookmark_channel(name='web_bookmark'),
)