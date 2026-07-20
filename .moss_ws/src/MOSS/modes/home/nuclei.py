# 感知核声明 — Mindflow 输入信号源的声明。
# 在此文件中定义 NucleusMeta 实例，Matrix 启动时自动发现。
#
# 显式继承全局 nuclei，然后追加 mode 专属的：
from MOSS.manifests.nuclei import *  # noqa: F403
from framework.mindflow.hearing_nucleus import HearingNucleusMeta
from framework.mindflow.greeting_nucleus import GreetingNucleusMeta

# 听觉感知核(Phase 5)——消费 listener 发布的 UtteranceSignal,翻译为 wheel Impulse。
# 取代旧 FillerAudioNucleusMeta + FastCommandNucleusMeta,所有 wheel 内部依赖写法
# 集中在 arbitration_adapter.py 一个文件。停用词/应和/反应均由 ConfigStore 驱动。
audio_nucleus_factory = HearingNucleusMeta()

# 启动问候 — 启动后延迟说一句短问候(默认随机池, STARTUP_GREETING 固定句覆盖), 顺带把火山 TTS
# 冷启动(会话第一句 ~9s)烧在没人等的启动阶段。不消费信号、不进仲裁、
# 不触发云端 LLM; 置空 STARTUP_GREETING 关闭。
greeting_nucleus_factory = GreetingNucleusMeta()
