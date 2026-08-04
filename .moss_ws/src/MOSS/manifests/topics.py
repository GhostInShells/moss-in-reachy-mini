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

# 契约②(m1-voice-track): 私有麦按键事件已退役(mic-key-retirement, 2026-07-20)。
# 按键三态闸门移入 listener(软件静音), Head 聆听姿态走 HearingSignal(started)
# → HearingNucleus → Impulse.logos(CTML) → shell → Head.set_idle。
# framework/audio/mic_key.py 删除, MicKeyTopic 不再注册。

# 契约①(m1-voice-track T3) 已撤回(2026-07-21, hearing-app-migration 步骤7):
# ~10Hz 麦克风能量电平 topic 删除。GUI 聆听态微动效随 mic-key-retirement
# 一起退场, listener 不再发布 mic level。
# 契约③已撤回(2026-07-16): 交互状态聚合流 InteractionStateTopic 删除。
# 思考生命周期(thinking-lifecycle T4, 2026-08-04): 新建 ThinkingTopic
# (framework/topics/thinking.py, started/ended 两态)替代原"待 ghost/state
# 自报"计划——GhostStateTopic 的 articulating/waiting/idle 轴无法表达思考。
