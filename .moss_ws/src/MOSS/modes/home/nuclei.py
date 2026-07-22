# 感知核声明 — Mindflow 输入信号源的声明。
# 在此文件中定义 NucleusMeta 实例，Matrix 启动时自动发现。
#
# 显式继承全局 nuclei，然后追加 mode 专属的：
from MOSS.manifests.nuclei import *  # noqa: F403
from framework.mindflow.hearing_nucleus import HearingNucleusMeta
from framework.mindflow.lifecycle_nucleus import LifecycleNucleusMeta

# 听觉感知核(Phase 5)——消费 listener 发布的 HearingSignal,翻译为 wheel Impulse。
# 取代旧 FillerAudioNucleusMeta + FastCommandNucleusMeta,所有 wheel 内部依赖写法
# 集中在 arbitration_adapter.py 一个文件。停用词/应和/反应均由 ConfigStore 驱动。
audio_nucleus_factory = HearingNucleusMeta()

# 生命周期核 — 自身状态变化 → Impulse → 仲裁 → LLM 自由回应。
# 取代旧 GreetingNucleus(固定词池 + 直发 shell 旁路)。
# v1: woke 事件驱动苏醒问候(LIFECYCLE_WAKE_DELAY/HINT 可配);
# 置空 LIFECYCLE_WAKE_HINT 关闭问候(顺带牺牲 TTS 预热,根治在 wheel eager-connect PR)。
lifecycle_nucleus_factory = LifecycleNucleusMeta()
