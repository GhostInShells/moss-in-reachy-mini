# 感知核声明 — Mindflow 输入信号源的声明。
# 在此文件中定义 NucleusMeta 实例，Matrix 启动时自动发现。
#
# 显式继承全局 nuclei，然后追加 mode 专属的：
from MOSS.manifests.nuclei import *  # noqa: F403
from framework.mindflow.filler_audio_nucleus import FillerAudioNucleusMeta

# 音频感知核 — 消费 listener 发出的 SPEECH_STARTED/SPEECH_FINAL 信号。
# 没有它语音信号在 Mindflow 层无核消费会被静默丢弃（打字走 input 信号不受影响）。
# filler 变体会在大模型思考前先发一句中性 filler 盖住 LLM 延迟。
audio_nucleus_factory = FillerAudioNucleusMeta()
