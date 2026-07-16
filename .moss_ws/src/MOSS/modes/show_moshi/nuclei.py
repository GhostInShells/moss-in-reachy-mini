# 感知核声明 — Mindflow 输入信号源的声明。
# 在此文件中定义 NucleusMeta 实例，Matrix 启动时自动发现。
#
# 显式继承全局 nuclei，然后追加 mode 专属的：
from MOSS.manifests.nuclei import *  # noqa: F403

from ghoshell_moss.core.mindflow.audio_nucleus import AudioNucleusMeta
from ghoshell_moss.core.mindflow.command_nucleus import CommandNucleusMeta

audio_nucleus_factory = AudioNucleusMeta()

# 命令感知核 — 把「不过大脑」的 command signal（如 <editor:pin .../>）转成
# command_only 冲动直接进动作环，跳过 LLM。moshi 备课态进出时靠它 pin/unpin
# 可编辑课程文件。未登记则 command 信号在 Mindflow 层无核消费被静默丢弃。
command_nucleus_factory = CommandNucleusMeta()
