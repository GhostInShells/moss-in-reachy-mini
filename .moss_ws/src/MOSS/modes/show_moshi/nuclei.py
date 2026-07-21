# 感知核声明 — Mindflow 输入信号源的声明。
# 在此文件中定义 NucleusMeta 实例，Matrix 启动时自动发现。
#
# 显式继承全局 nuclei，然后追加 mode 专属的：
from MOSS.manifests.nuclei import *  # noqa: F403
from framework.mindflow.hearing_nucleus import HearingNucleusMeta
from framework.mindflow.greeting_nucleus import GreetingNucleusMeta
from ghoshell_moss.core.mindflow.command_nucleus import CommandNucleusMeta

# 听觉感知核(Phase 5)——消费 listener 发布的 HearingSignal,翻译为 wheel Impulse。
# show_moshi 无机体：enable_reachy_mini=False 同时关掉 Head CTML + emotion 标签。
audio_nucleus_factory = HearingNucleusMeta(enable_reachy_mini=False)

# 启动问候 — 启动后延迟说一句短问候(默认随机池, STARTUP_GREETING 固定句覆盖), 顺带把火山 TTS
# 冷启动(会话第一句 ~9s)烧在没人等的启动阶段。不消费信号、不进仲裁、
# 不触发云端 LLM; 置空 STARTUP_GREETING 关闭。
greeting_nucleus_factory = GreetingNucleusMeta()

# 命令感知核 — 把「不过大脑」的 command signal（如 <editor:pin .../>）转成
# command_only 冲动直接进动作环，跳过 LLM。moshi 备课态进出时靠它 pin/unpin
# 可编辑课程文件。未登记则 command 信号在 Mindflow 层无核消费被静默丢弃。
command_nucleus_factory = CommandNucleusMeta()
