# 听觉链路 19 项需求-现状对齐表

> 2026-07-19 与用户逐项对齐的结论快照。状态:✅ 达成 / ⚠️ 能用但实现有问题 / ❌ 缺失或错位。
> 优先级:P0 先做(删死代码、AEC)→ P1 仲裁原语化 → P2 契约/管道重构 → P3 清尾。

| # | 需求 / 目标效果 | 正确实现(应然) | 现状与问题(实然) | 关键位置 | 状态 | 优先级 |
|---|---|---|---|---|---|---|
| 1 | 随时开口打断(barge-in,机器人让位) | mindflow 提供 interrupt/yield 一等原语,应用层声明意图 | 靠 `_BARGE_IN_STRENGTH=200` 魔法数压 wheel 保护窗的 110,逆向工程仲裁内部算术,wheel 一改即静默失效 | listener main + filler_audio_nucleus | ⚠️ | P1 |
| 2 | 喊"停下"≤1s 硬停 | 同上 hard-stop 原语;热词表属策略层可配置 | FATAL 短路能用,但靠"logos 非空"绕 wait_ready 吞 None 死锁(Ctrl+G 同坑);热词表硬编码在传感器进程 | fast_command_nucleus + listener config.py | ⚠️ | P1 |
| 3 | 秒回体感(t0 垫话+表情盖 LLM 延迟) | 胜出 impulse 附带 logos t0 直发——现路径本身合理 | 实现基本正确;Qwen 分类 5 桶+超时回退设计成熟,风险仅在垫话池与热词的词面约束耦合(见 #9) | filler_audio_nucleus | ✅ | — |
| 4 | 句中应和("嗯,然后呢?") | 应和节奏=策略层(nucleus/ghost 配置);经仲裁原语派发 | 计时器+状态机长在 listener 传感器进程;派发靠借用 attention absorb 通道、`{id}::final` 改名绕去重——对 wheel 内部实现依赖最深的一处 | listener _BackchannelPacer + interaction_state + filler nucleus | ⚠️ | P1(随 #1 收敛) |
| 5 | 双通道场景感知(主讲响应/观众只感知) | role 流隔离 + ambient 合并进脑——方向正确 | 架构对;但 T2-5 压制窗口依赖 _SUPPRESS_LEAD 等魔法秒数,且 ambient 命名"现场观众N"是人格措辞写死在 listener | role_transport + listener T2-5 | ⚠️ | P3 |
| 6 | 知道谁在说话(声纹) | 识别层只出 speaker_id/embedding;称呼归策略层 | ECAPA 共享+锁串行+超时降级,工程上稳;离线录入运行时只读,合理 | framework/speaker + enroll_voice | ✅ | — |
| 7 | 隐私:静音=物理断流,PTT 默认 | 闸门在采集源头,总线零流量 | 已达成,全链路最正确的决断;PTT(右 Option)已实现 | mic_gate.py | ✅ | — |
| 8 | 纯电脑自由对话(内置麦+扬声器) | 系统级 AEC:Swift 工具开 AVAudioEngine voice processing(VPIO),作为新 AudioSource 接入 | 无 AEC,内置麦回声进 ASR,只能 PTT 或半双工;这是自由对话的唯一物理缺口 | audio_capture _create_capture_source 待加分支 | ❌ | **P0** |
| 9 | 不听自己说话(回声防御) | AEC 物理解决(VPIO + reachymini 机体自带);业务侧防御整体退役,不迁移(议题6 定稿) | 四道门+T2-5+词池禁热词+500ms cooldown 散落 5 个文件,与业务逻辑长在一起,无法整块拆除 | mic_gate / listener×3 / filler / greeting | ⚠️ | P2(依赖 #8) |
| 10 | 句子绝不静默丢失 | 逐句兜异常 + 超时合成 final | 已达成,有回归测试钉住(2026-07-17 故障学来) | _iter_with_silence_timeout | ✅ | — |
| 11 | ASR 后端可插拔 | 统一 ASR 契约,后端自治 | 契约做到了;但判停语义各后端不一致(volc 700ms / funasr stable-ticks 变通判停 / qwen 能量 VAD),换后端=换对话节奏,契约缺 turn-taking 抽象 | 三个 engine 文件 | ⚠️ | P2 |
| 12 | 一句话一份契约 | 单一 UtteranceTopic(kind/speaker/channel/ts),Signal 携引用 | 三份契约(SpeechTopic+TranscriptTopic+Signal 内嵌),channel 三种写法(metadata 顶层 / 借 meta.creator 偷运 / 自有字段) | topics.py + listener 发布段 | ❌ | P2 |
| 13 | 流格式自描述 | PCM 流携带 (rate, channels) 或握手声明 | 44100 硬编码;机器人路径 16k→44.1k→16k 双重重采样,纯浪费 | AudioCaptureConfig + robot_audio_capture | ❌ | P2 |
| 14 | listener 结构可演化 | utterance 生命周期=显式管道,特性作为 partial/final 事件订阅者 | 1157 行上帝循环,八个关注点平铺同一 while True,时序 bug 跨特性污染 | listener main.py run_pipeline | ❌ | P2(与 #12 同做) |
| 15 | 配置单一事实来源 | 生效配置+来源启动时一行打全;env 仅调试 | 三层覆盖链(代码默认 funasr / yml volcengine / env),反义布尔 DISABLE_TTS_GATE,mic 设备四层 fallback | voice_setup + 各 main | ⚠️ | P3 |
| 16 | 心智状态有归属(GUI/应和门的依据) | Ghost 自报 GhostStateTopic("耳朵只发物理观测"原则) | 契约③撤回后 GhostStateTopic 有定义无发布者;交互状态机退化为 listener 进程内私有,状态语义悬空 | interaction_state + wheel GhostStateTopic | ❌ | P3 |
| 17 | 单一发声出口(一切经仲裁) | 所有"说话"经 impulse;预热用不出声的方式做 | GreetingNucleus 直发 shell 绕过仲裁,且自引先例(macro.commands),旁路在繁殖。**议题9 已裁决**:重设计为生命周期核(LifecycleSignal→正常 impulse→LLM 自答),旁路废除;预热终态走 wheel eager-connect PR。见 design/lifecycle-nucleus.md | greeting_nucleus | ⚠️ | P3 |
| 18 | 代码卫生 | 一套实现一个真相 | framework/listener 整包 ~3000 行死代码;sync/async 双份协议;mic_hub 第二套采集架构与 audio_capture 竞争设备(recorder 在用) | framework/listener + mic_hub | ❌ | **P0** |
| 19 | GUI 观测(字幕/电平/聆听态) | 事实 topic 的只读投影 | 功能正常;仅受 #12 契约合并影响 | transcript/mic_level topics | ✅ | — |

## 一行总结

体验特性(#3/6/7/10)的工程质量其实不错;真正的债集中在两处——**物理缺口 #8(无 AEC)** 和
**架构缺口 #1/2/4(打断语义无原语,三套依赖 wheel 内部实现的机制)**;其余多为它们的连带补丁(#9)或迁移尸体(#18)。

## 走过的弯路(勿重走)

- 用户曾以为"没有默认走 volc ASR"——实际 yml 写 volcengine 覆盖了代码默认 funasr。
  三层覆盖链连作者都记岔,即 #15 的实证。
- src/framework/listener/(AsyncListenerServiceImpl)与 mic_hub 是早期进程内听觉架构,
  主链路(apps 双进程)完全没有引用;mic_hub 仅剩 video/recorder_worker 用作录像伴音。
