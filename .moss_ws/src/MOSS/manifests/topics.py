# MOSS Topic manifest.
#
# 事件协议声明：用代码直接做协议声明，约定环境中可通讯的 topic 类型。
# TopicModel 子类本身就是协议声明 — 定义了 topic 的 schema、类型和默认名称。
# 类一旦出现在模块命名空间（import 或直接定义），scan_package 就能通过
# issubclass(obj, TopicModel) 发现，以 topic_name 为键聚合。
#
# 注意：Signal（如 InputSignal）不属于 topic 声明。Signal 是 Mindflow 的
# 输入信号类型，在 nuclei.py 中被 NucleusMeta.signals() 引用，不应在此声明。
#
# 发现路径：MOSS.manifests.topics
# 深入：moss codex get-interface ghoshell_moss.core.concepts.topic:TopicModel

# 契约②(m1-voice-track): 私有麦按键事件。发布者 sensors/audio_capture 的 mic_gate
# (闸门前移: 静音在源头断流, 事件仅作下游通知, 只在闸门边沿发布);
# 消费者 primary listener(turn_id/flush/状态机边沿)、T3 聆听姿态、GUI 聆听态、T2 压制开放麦。
from framework.audio.mic_key import MicKeyTopic  # noqa: F401

# T2-5(m1-voice-track): primary utterance 说话状态。发布者 primary listener;
# 消费者 ambient listener(结果级压制: 与区间重叠的 ambient final 整句丢弃)。
from framework.audio.speaking_state import SpeakingStateTopic  # noqa: F401

# 契约③已撤回(2026-07-16): 交互状态聚合流 InteractionStateTopic 删除。
# 耳朵只发物理观测(MicKey/SpeakingState/Transcript/MicLevel + wheel 的
# AudioRuntimeTopic); 心智状态(thinking 等)待 ghost/state(GhostStateTopic,
# wheel 已定义无发布者)自报, 不由 listener 推断。

# 契约①(m1-voice-track T3): 逐字稿上屏(partial 全量替换 + final)。
# 发布者 primary listener; 消费者 GUI 字幕、基5 日志。感知链路仍走 SpeechTopic。
from framework.audio.transcript import TranscriptTopic  # noqa: F401

# 契约①(m1-voice-track T3): ~10Hz 麦克风能量电平。发布者 primary listener;
# 消费者 GUI 聆听态微动效(随音量脉动)。
from framework.audio.mic_level import MicLevelTopic  # noqa: F401
