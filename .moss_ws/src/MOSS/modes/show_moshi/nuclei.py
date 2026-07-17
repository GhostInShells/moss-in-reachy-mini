# 感知核声明 — Mindflow 输入信号源的声明。
# 在此文件中定义 NucleusMeta 实例，Matrix 启动时自动发现。
#
# 显式继承全局 nuclei，然后追加 mode 专属的：
from MOSS.manifests.nuclei import *  # noqa: F403
from framework.mindflow.backchannel_nucleus import BackchannelNucleusMeta
from framework.mindflow.fast_command_nucleus import FastCommandNucleusMeta
from framework.mindflow.filler_audio_nucleus import FillerAudioNucleusMeta
from framework.mindflow.greeting_nucleus import GreetingNucleusMeta
from ghoshell_moss.core.mindflow.command_nucleus import CommandNucleusMeta

# 音频感知核 — 消费 listener 发出的 SPEECH_STARTED/SPEECH_FINAL 信号。
# 没有它语音信号在 Mindflow 层无核消费会被静默丢弃。filler 变体在大模型思考前
# 先发一句中性 filler 盖住 LLM 延迟，并在 SPEECH_STARTED(incomplete) 上提强度
# 实现开口让位/barge-in(用户开麦即打断在说的话)。
# show_moshi 无机体：emotion_chan="" 关掉 <reachy_mini:emotion/> 标签(main 里没有
# reachy_mini 通道，未知通道命令会打断反射发声)，filler 只发文本。
audio_nucleus_factory = FillerAudioNucleusMeta(emotion_chan="")

# 基3 热词硬停 — 消费 listener partial 命中停止词发出的 fast_command 信号,
# 映射为 FATAL interrupt impulse(shell.clear() 停 TTS + 在途动作)。
fast_command_nucleus_factory = FastCommandNucleusMeta()

# 句中应和 — 消费 listener 长说话期间发出的 backchannel 信号,
# 直发 shell 说一声短应和(嗯/对/是的), 不产 impulse、不进仲裁。
backchannel_nucleus_factory = BackchannelNucleusMeta()

# 启动问候 — 启动后延迟说一句短问候(默认随机池, STARTUP_GREETING 固定句覆盖), 顺带把火山 TTS
# 冷启动(会话第一句 ~9s)烧在没人等的启动阶段。不消费信号、不进仲裁、
# 不触发云端 LLM; 置空 STARTUP_GREETING 关闭。
greeting_nucleus_factory = GreetingNucleusMeta()

# 命令感知核 — 把「不过大脑」的 command signal（如 <editor:pin .../>）转成
# command_only 冲动直接进动作环，跳过 LLM。moshi 备课态进出时靠它 pin/unpin
# 可编辑课程文件。未登记则 command 信号在 Mindflow 层无核消费被静默丢弃。
command_nucleus_factory = CommandNucleusMeta()
