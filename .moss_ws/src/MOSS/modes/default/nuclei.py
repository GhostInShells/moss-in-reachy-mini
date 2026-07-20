# 感知核声明 — Mindflow 输入信号源的声明。
from MOSS.manifests.nuclei import *
from framework.mindflow.hearing_nucleus import HearingNucleusMeta

# 听觉感知核(Phase 5)——消费 listener 发布的 UtteranceSignal,翻译为 wheel Impulse。
# name()="audio_nucleus",覆盖系统默认 AudioNucleusMeta。
audio_nucleus_factory = HearingNucleusMeta()