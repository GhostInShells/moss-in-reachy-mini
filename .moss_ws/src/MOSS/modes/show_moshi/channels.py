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

import os

from ghoshell_moss.channels.app_store_channel import AppStoreChannel
from ghoshell_moss.channels.mac_channel import new_mac_control_channel
from ghoshell_moss.channels.terminal_channel import new_terminal_channel
from ghoshell_moss.channels.mermaid_draw import new_mermaid_channel
from ghoshell_moss.channels.web_bookmark import new_web_bookmark_channel

from framework.desktop import desktop_chan
from framework.editor import editor_chan
from MOSS.manifests.channels import main

main.import_channels(
    desktop_chan,
    editor_chan,
    # new_mac_control_channel(name='mac'),
    # new_mermaid_channel(name='mermaid'),
    # new_terminal_channel(name='bash'),
    # new_web_bookmark_channel(name='web_bookmark'),
)

# -- 试验: 裸文本静默化 (方案 A) ----------------------------------------
# 目标: 让模型区分「裸文本=内心思考 / <say>=说话」。
# 开关: LYNN_SILENT_BARE_TEXT — 不配置(默认)静默开启; 设 "0" 关闭回到原语义。
# 机制: shell 启动时注册说话版 __content__ 用的是 override=False
#       (ctml_shell.py:257), 这里在更早的 manifest 加载期用 override=True
#       抢占 __content__, 使其只消费文本、不创建 SpeechStream -> 不发声。
#       说话的唯一路径收敛到 <say>。
# 数据: 裸文本仍由 ghost_runtime.pub_logos 无条件记录为普通 response
#       (与命令解释独立), 无需额外接线。

if os.environ.get("LYNN_SILENT_BARE_TEXT", "1") != "0":
    @main.build.command(
        name="__content__",
        override=True,
    )
    async def _silent_content(chunks__=None):
        """裸文本是内心推导/思考，只会被记录，不会被念出来。要说给人听的话，必须写进 <say>。"""
        if chunks__ is None:
            return None
        async for _ in chunks__:
            pass
        return None