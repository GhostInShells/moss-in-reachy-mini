# 感知核声明 — Mindflow 输入信号源的声明。
from MOSS.manifests.nuclei import *
from framework.mindflow.filler_audio_nucleus import FillerAudioNucleusMeta

# 填充语音频核 — 在大模型思考前先发一句中性 filler 盖住 LLM 延迟。
# name()="audio_nucleus",覆盖系统默认 AudioNucleusMeta。
audio_nucleus_factory = FillerAudioNucleusMeta()