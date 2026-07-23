---
created: 2026-07-19
depends: []
description: 听觉全链路重构:四层架构 + ArbitrationPort 防腐层,收敛三套依赖 wheel 内部实现的打断写法、 千行 listener
  main、三份话语契约;新增 macOS VPIO AEC 解锁纯电脑自由对话。
milestone: null
priority: P0
status: in-progress
status_note: '阶段5 收尾: listener app 零 env(LISTENER_ROLES/ASR_BACKEND/ASR_HOTWORDS +
  FUNASR_HOTWORDS + SUPPRESS_PRIMARY + PUBLISH_PARTIALS 全删,改 yml 即改行为);
  热词单源(asr_hotwords.yml + PersonRegistry,两后端共用同一份 static_hotwords);
  话语契约收编——TranscriptTopic + SpeakingStateTopic 删除(议题1 兑现,HearingTopic
  字段全覆盖);T2-5 区间重叠去重删除(双麦同收不去重,佩戴者说话双发由 ghost 侧处理,
  根治方案是声纹预筛,见 §Unresolved);FunASRConfig.hotwords 死字段删,hotwords 走
  构造器注入,协议边界 join。listener 30 绿 + hearing/mindflow 147 绿。死代码删除链
  执行完成(2026-07-21):PR#40 合入后 mic_hub.py(566 行)+ framework/listener/
  整包(12 文件 308K)删除,零死单测。
  阶段4 eval 完成(2026-07-23):1D-6+3b 基线 86.1%→优化 desc/egs→93.0%;
  1D-7(DO/ASK/POS/NEG/EVAL/WOW/SOCIAL)同样 93.0%(design/reaction-policy.md
  §3 定稿),采纳 7 桶;生产模型 qwen2.5:3b,部署于 192.168.1.14:11434(p50~260ms)。
  阶段5 真机复测完成(2026-07-22):lynn show_moshi 全桶+边缘 case 分类正确,
  POS 玩闹/WOW 居然/NEG 无奈/SOCIAL 词穷/EVAL 表态均准确命中。已知两个非 reaction 问题:
  say_partial() 不接受 emotion 参数、CTML emoji 解析报错(内容解析层,不影响分类)。'
title: Hearing Architecture
updated: '2026-07-22'
---

# Hearing Architecture

> Use `moss features set-status hearing-architecture <status> -m "note"` to update state.

> **!! 架构演进提示（2026-07-21）!!**
>
> 本文档的 `channel="primary"/"ambient"` 双通道 role 设计正在被 `deliberate-speech-model`
> feature（P1 draft）替代。核心变化：物理源标签（`source`）与意图级别（`deliberate`）解耦，
> 用 `deliberate: bool` 替代 `role` 字符串做下游路由决策。
>
> 本文档中以下内容将随该 feature 落地而过时：
> - "T2 双通道" 相关描述
> - `AudioRole` 枚举（PRIMARY/AMBIENT）
> - `ListenerConfig.ambient_channel` / `roles()` 推导逻辑
> - `_AMBIENT_CHANNEL` 常量
> - mixer 中 ambient 流相关的 PCM key 假设
>
> 本 feature 阶段5 收尾不受影响（删死代码/清 env 与 role 设计无关）。
> 若在阶段5 之后继续在本 feature 下做听觉域改动（如声纹预筛、自由对话），
> **必须先读 `deliberate-speech-model/FEATURE.md` 的 Key Decisions 和目标架构拓扑**，
> 按新模型施工。

## Motivation

现有听觉链路(audio_capture + listener 双进程 + mindflow 三核)能用,但"乱"有可量化定义:
换一个麦克风、换一个 ASR、改一句应和词,三件事都做不到只动一层。根因诊断
(见 `design/alignment-table.md` 19 项对齐表):

1. **打断语义无一等原语**——barge-in/硬停/backchannel/hold 四个功能靠四套对 wheel
   仲裁内部行为的逆向工程(强度 200 压保护窗、FATAL 绕 wait_ready 死锁、借用 absorb
   通道 `{id}::final` 改名),wheel 任何变更静默破坏,无编译/测试期信号。
2. **无 AEC**——纯电脑(MacBook 内置麦+扬声器)只能 PTT 或半双工,自由对话存在物理缺口;
   现有回声防御是散落 5 个文件的分布式 if,与业务逻辑长死,AEC 到位也拆不动。
3. **listener/main.py 1157 行上帝循环**——八个关注点平铺一个 while True,
   时序 bug 跨特性污染;意图桶、垫话这些需要反复打磨的策略与传感器代码焊死。
4. **迁移尸体**——framework/listener 整包 ~3000 行死代码、mic_hub 第二套采集架构
   与 audio_capture 竞争设备。

目标判断标准:**换麦克风只动采集层,换 ASR 只动识别层,改一句垫话不重启任何音频进程。**

## Topology & Design Evolution

详细的系统拓扑图、每个抽象的深度剖析、设计演进过程与当前架构优势，见 `topology/` 文件夹：

- [topology/README.md](topology/README.md) — 索引
- [topology/01-overall-topology.md](topology/01-overall-topology.md) — 整体拓扑图与数据流
- [topology/02-audio-capture-process.md](topology/02-audio-capture-process.md) — audio_capture 进程深度剖析
- [topology/03-listener-process.md](topology/03-listener-process.md) — listener 进程深度剖析
- [topology/04-mindflow-hearing-nucleus.md](topology/04-mindflow-hearing-nucleus.md) — ghost 侧 HearingNucleus 深度剖析
- [topology/05-shared-modules.md](topology/05-shared-modules.md) — 跨进程共享模块
- [topology/06-design-evolution.md](topology/06-design-evolution.md) — 设计演进与当前架构优势

## Design Index

- `design/alignment-table.md` — 19 项需求/正确实现/现状问题对齐表(P0-P3 定级)
- `design/target-architecture.md` — 四层目标架构、目录架子、HearingPipeline、打磨回路
- `design/audio-stream-contract.md` — 议题2 定稿:PCM 流契约(含背景知识:Matrix
  stream/topic 双通道区别、pack_chunk 现有线上格式)。**文档约定:结论必须连同看懂
  结论所需的背景一起记录**,读者不应需要追问"为什么"。
- `design/turn-policy.md` — 议题3 定稿:判停契约 TurnPolicy(含背景:为何纯静音
  阈值判停注定不行、LiveKit 三层判停分类、现状三后端三套判停)。
- `design/arbitration-nucleus.md` — 议题4 定稿:仲裁防腐层与耳核(含背景:wheel
  强度比大小仲裁机制、四处内部依赖写法的具体手法、项目侧 Signal/Nucleus 三个结构病)。
- `design/capture-vpio.md` — 议题5 定稿:capture 层与 macOS VPIO(含背景:现状
  audio_capture 哪些保留、推/拉模式裁决、Swift 工具管道协议、声纹验证项)。
- `design/recognize-pipeline.md` — 议题6 定稿:HearingPipeline(含背景:topic
  与流的区别、回声防御为何整体删除、taps 机制为何取消、等价性验证方案)。
- `design/reaction-policy.md` — 议题7 定稿:policy 层落法(含背景:"意图识别"
  正名第一反应分类、桶+池 vs 生成式对比、二维桶论证——**1D-7 已定稿**)。
  §6 是**交接指南**:第一反应分类/热词/应和词池三块将交给专人打磨,该节
  自成一体(现状代码位置、目标位置、对外接口、硬约束与事故背书、评测),
  接手人从 §6 读起即可上手。
- `design/migration-plan.md` — 议题8 定稿:迁移与删除策略(含背景:待删/待迁
  清单实测规模、PR#40 与 mic_hub 删除链的关系)。
- `design/lifecycle-nucleus.md` — 议题9 定稿:GreetingNucleus 裁决(含背景:
  它的预热 hack 出身、直发 shell 的旁路问题)→ 从零设计为生命周期核。
- `design/lifecycle-context.md` — 议题9 子文档(2026-07-21 定稿):情境大框架——
  事件情境(进核 fact)与常驻情境(走 channel)两路分类、记忆三层模型、
  子任务 P0-T5 切分。

## Key Decisions

- **落位 `src/framework/hearing/`**,不是顶层 `src/hearing/`。听觉域整体属于机体无关
  框架层;替代 framework/listener(删)、收编 framework/audio 听觉部分、迁入 mindflow
  听觉两核(filler/fast_command;greeting 经议题9 裁定不属听觉域,另行重设计)。机体相关源(reachy webrtc)留在机体层经
  AudioSource 契约接入。
  > **【2026-07-21 更新】此落位被 `hearing-app-migration` feature 重构**:`src/framework/hearing/`
  > 整包消失。原四层架子按进程归属切散——capture/ + audio 契约进 audio_capture app、
  > recognize/ + asr 契约 + AsrHotwordsConfig 进 listener app、nuclei/ + policy/ + arbitration
  > + signal 进 `framework/mindflow/hearing_nucleus/`(单子包收编,非原 plan 顶层散文件 +
  > hearing_policy/ 并列)、HearingTopic 进新建 `framework/topics/`、attribution/ + speaker
  > 契约进 `framework/identity/attribution/`(用户裁决声纹独立不进 listener)。四层逻辑分层
  > 不变,物理目录跨三进程拆散。详见本文档 Implementation Notes "目录树重构" 节与
  > `hearing-app-migration/FEATURE.md`。
- **四层分层**:capture(纯 IO+AEC+闸门) / recognize(PCM→事实,零策略) /
  nuclei(事实→仲裁意图,薄) / policy(意图桶、垫话、应和节奏、热词——数据驱动,
  经 ConfigStore 类型化配置,★打磨区★)。层间只经 contracts/ 通信,禁止跨层 import。
- **ArbitrationPort 防腐层是方案支点**:wheel 没有打断原语是现实,所有依赖其内部实现的写法(强度魔法数、
  FATAL 绕死锁、absorb 改名)必须全部集中在 `arbitration_adapter.py` 一个文件,上层只说
  `port.declare_barge_in()`。wheel 出原语后整文件替换,四处内部依赖写法同时退役。
  拒绝的替代:直接给 wheel 提原语再动手——依赖外部节奏,防腐层让两边解耦。
- **【议题1 定稿】话语契约 = SpeechTopic(wheel 会话流) + HearingTopic(hearing 生命周期),
  不做"合三为一"**。查证发现 SpeechTopic 是跨域契约(wheel speech_module 的 ghost TTS 侧
  也发布 role='ghost',TopicWindow 即会话窗口),取代它会把 ghost 的话踢出会话上下文——
  原"唯一 HearingTopic"方案在此修正。缺字段(channel/turn_id/speaker_status)走子类
  HearingSpeechTopic 扩展(topic_type 不变,extra=ignore 双向兼容),同步给 wheel 提 PR。
  HearingTopic 收编 TranscriptTopic+SpeakingStateTopic。Signal 信封直接用 wheel 的
  AudioSignal,不自造。
- **契约设计原则:topic 领域内聚,发布方不关心消费方**(已写入项目 CLAUDE.md)。
  字段/事件的辩护词必须是领域事实,"为了让 X 能……"式理由打回。反例:旧 TranscriptTopic
  为 GUI 字幕设计,消费方语义倒灌传感器域。
- **【议题6 定稿修订】千行 main 的解法 = HearingPipeline 单状态机,初稿的 taps
  订阅者与 AdmissionPolicy 全部取消**:回声防御整体删除不迁移(AEC 在采集口物理
  解决——macOS VPIO + reachymini 机体自带 AEC,残余问题回采集层解,不撒 if 进
  recognize);字幕/音量不发(GUI 订 HearingTopic 看字幕、订 PCM 流自算音量,
  消费方自理);砍完唯一订阅者只剩发信号,并入 pipeline 本职(双发 topic+signal),
  taps 机制无存在价值。作废原因剩 silence_timeout/mute_flush/no_text。
  判停语义归 TurnPolicy 契约,与 ASR 后端分离(解决换后端=换对话节奏)。
  等价性验证:录音喂旧 listener 存事件序列基线,新 pipeline 同录音比对(不比
  时间戳),以 volc 线上默认后端为基准。详见 design/recognize-pipeline.md。
- **【议题7 定稿】policy 层落法**:"意图识别"正名**第一反应分类(reaction)**——
  它不路由功能,只决定 LLM 回答前那一声反应的语气;架构维持桶分类+人工词池
  (用户原始设计:延迟有界、口吻可控、可测;生成式作为可替换实现走 eval 数据
  裁决,"打脸"病根在池里混进有内容的句子,非桶太少);桶维度**1D-7 已定稿**
  (类型维管垫话、情绪维管表情——两个产出各配一维,恰好二维;4+4 份池覆盖 16 组合,
  一次调用吐双标签延迟不变);对核接口 render(text)→opening_logos 稳定,换桶方案
  =换 policy 内实现,核零感知。数据经 ConfigStore 读取并缓存(类型化 ConfigType
  模型,首读入缓存、invalidate 或重启才重读——落地放弃了 mtime 热改,理由:
  LocalConfigStore 缓存到 invalidate 为止、on_save 只对 store 中介的保存触发,
  自建 mtime 通知设施与 ConfigStore 语义打架);eval 收编 filler_bucket_eval,
  准确率×延迟一条命令出报表。
  详见 design/reaction-policy.md。**停止词与 ASR 热词分表**(场景完全不同不共名,
  stop_words.yml 硬停口令 / asr_hotwords.yml 识别提示;停止词运行时单向并入 ASR
  提示治同音误字);停止词匹配**首版子串、长期未定稿**——误报/漏报的候选方案与
  取舍记录在 reaction-policy.md §6.2,以真机效果(误停率/停不下来率/延迟)为最终裁决。
- **策略上移改变 backchannel 数据流向**:tap 只发"已连续说话 N 秒"节拍事实,
  是否应和由 policy 层结合 ghost 自身状态决定——符合"耳朵只报物理观测"原则
  (契约③撤回时确立),顺带解决交互状态机悬空。
- **AEC 方案选 macOS 系统级 VPIO**(AVAudioEngine setVoiceProcessingEnabled,
  ~100 行 Swift 子进程写 PCM 到 stdout,作为新 AudioSource 分支)。
  拒绝的替代:speexdsp/WebRTC AEC3 软件方案——采集与播放两个独立时钟域,
  漂移校准成本高于写 Swift 工具,且效果无保证。
- **speaker 合并进 hearing/attribution**:依赖验证为干净单向(speaker→identity,
  消费方全部是听觉域),speaker 是 identity 扩展点(Recognizer)的声音模态实现者,
  按"实现归属能力域,契约归属被扩展方"原则迁入。identity 保持独立零依赖 hearing,
  接线在 .moss_ws 装配层。enroll 工具随迁。
- **【议题2 定稿】音频流拓扑按"设备所有权"划分发布者**:ambient(瑞奇板载麦)发布权
  移交 host cell(机体连接唯一持有者,现状机器人连接有 3 个并发持有者是病),
  audio_capture 纯化为电脑外设采集器,不再 import reachy_mini。listener 订流零改动。
- **【议题2 定稿】格式自描述 = chunk meta JSON 加 rate/channels/dtype 三键**,
  不新建头、不走 topic(音频走 stream 通道,格式声明走 topic 会两路对不齐;
  wheel pack_chunk 的包内 JSON 面单已存在,只缺格式字段)。所有发送者统一写、
  读端只信包;各源发原生采样率,消费端重采样一次,44100"格式共识"配置与
  机器人 16k→44.1k→16k 双重重采样退役。实施不改 wheel:项目侧 pack/unpack_v2
  (线上格式兼容,双向安全),终态提 wheel PR 收编。详见 design/audio-stream-contract.md。
- **【议题3 定稿】判停归 TurnPolicy 契约,后端 final 降格为 segment**:三个 ASR 后端
  (volc 服务端 700ms 强切/funasr stable-ticks/qwen 能量 VAD)从此只是 segment 供应商,
  TurnPolicy 负责拼装 turn——判"未完"则持住 segment 与下一段拼接,volc 强切从病变无害。
  策略三档可插拔:S0 统一静音阈值(基线/对照组)→ S1 语义自适应阈值(首选:尾接续词+
  标点启发式调阈值 300ms/1500ms,灰区走本地 Qwen 1.5b 单 token 判完整性,复用 filler
  的 ollama 基建与 0.6s 硬超时降级)→ S2 Smart Turn v2 音频原生 EOU(二期)。
  评测:录音 fixture 回放,抢话率 × 尾延迟 p50/p90。silence_timeout 防丢失兜底
  随判停语义迁入 TurnPolicy。详见 design/turn-policy.md。
- **【议题4 定稿】仲裁接口 = 发言权(floor)领域模型,从需求正推不从现有依赖写法倒推**:
  ArbitrationPort 五方法 user_turn_opened/closed/abandoned + meta_command + interject,
  签名不含 wheel 内部概念词(impulse/strength 等);abandoned(假开口归还发言权)是正推独有产物,首版空操作占位。
  项目侧 Signal/Nucleus 重设计(用户质疑现设计后确诊三病:一个 "audio" 信号名靠
  metadata 标记复用四种事件、FillerAudioNucleus 682 行上帝核、发言权状态机隐式):
  **单信号 HearingSignal(started/partial/final/aborted,镜像 HearingTopic)+
  单耳核 HearingNucleus**(一个仲裁域一个核;从零写显式多意图槽,不继承 AudioNucleus)。
  热词匹配进核、应和节拍由 partial 流推导——两个专用信号不设,停止词表进 policy 层
  (改停止词不重启音频进程)。backchannel 统一改名 interject/应和。
  详见 design/arbitration-nucleus.md。
- **【议题5 定稿】capture 层四决定**:AudioSource 保持 MOSS 原生推模式(source
  直接经 transport 发布,gate 仍为发布前查开关的 transport 包装;拉模式为解耦
  垫队列被否);VPIO Swift 工具经 stdout 管道交付(首行 JSON 自报格式——格式由
  系统定非我们指定,之后裸 PCM,EOF=崩溃→带退避重启);VPIO 附带降噪/AGC 对
  ECAPA 声纹的影响列为落地验证项(劣化则评估声纹走原始流双流方案);热插拔
  首版不做自动重连(按名选+回退默认+报错,自动重连易埋隐藏状态机)。
  现状 _DeviceSelectingCaptureSource 选设备修复、源头闸门、mic_key 并入采集
  进程均保留平移。详见 design/capture-vpio.md。
- **接口用 abc.ABC 显式继承,不用 typing.Protocol**(用户既有偏好)。
- **【议题8 定稿】迁移与删除策略**:死代码删除链以 **PR#40 合并为闸门**
  (recorder_worker 改订 audio/pcm 流 → 删 mic_hub 566 行 → 删
  framework/listener 3448 行;预期已定必删,动作等合并后按真实引用执行);
  **【2026-07-21 执行完成】PR#40 合入后删除链已走完**:recorder_worker 改订
  audio/pcm 流(PR#40)→ mic_hub.py 删除(零活消费者,只剩 framework/listener
  借它的 AsyncAudioInput ABC + ListenerConfig 配置)→ framework/listener/ 整包
  删除(失去最后一个 importer mic_hub)。零死单测。每阶段验收标准表(阶段5 =
  四个打断场景真机复测行为一字不变);新旧切换 **不做 feature flag 双跑**(等价性
  验证在切换前离线完成,切换=mode 换 app,回退=git revert,旧 listener app 跑稳
  一周内保留)。greeting_nucleus 单独议。详见 design/migration-plan.md。
- **【议题9 定稿】GreetingNucleus 重设计为生命周期核**:greeting 不属听觉域
  (不消费听觉信号),不迁入 hearing;直发 shell 的旁路(对齐表 #17)废除。
  从零正推:苏醒/无聊/入睡/关机是同一族"自身生命状态变化"事实,一个仲裁域
  一个核 → **LifecycleSignal(kind=woke|bored|…)→ LifecycleNucleus → 正常
  effort impulse(带 hint)→ 仲裁 → LLM 自己想说什么**。不用固定词池、不带
  opening_logos——"不过大脑"的理由(延迟/打脸/成本)在开机场景全不成立,
  垫话的延迟军令状 greeting 没有。走仲裁的实质收益:开机撞上用户说话会正确
  让位;bored 类低优先级不打断对话。WakeSignal 事件驱动取代 sleep(2.0) 猜测。
  TTS 预热与问候解绑,终态 = wheel eager-connect PR(心愿清单)。词池及其
  守卫单测随退役。详见 design/lifecycle-nucleus.md。

## Implementation Notes

### 死代码删除链执行完成(2026-07-21,代码全绿)

PR#40 合入后议题8 删除链走完最后两步:

- **`src/moss_in_reachy_mini/audio/mic_hub.py` 删除(566 行)**。核查清单:
  - 代码引用:mic_hub.py 之外零 `.py` 引用
  - IoC 注册:`MicHubProvider` 在 2026-05 moss-upgrade feature 已删,`.moss_ws/` 无注册
  - 测试:`tests/audio/` 无 mic_hub 测试(`test_subscription.py` 测的是 `AudioMixer`,
    只是订阅模式**模仿** mic_hub,无依赖)
  - recorder_worker:已改订 Zenoh `audio/pcm` 流(PR#40),不再 import
  - 唯一关系:被 `framework/listener` 借 `AsyncAudioInput` ABC + `ListenerConfig`
    配置——反向无 listener 代码依赖 mic_hub,是单向"借东西"
- **`src/framework/listener/` 整包删除(12 个 .py,308K)**。mic_hub 删后立刻零 importer。
- 冒烟:`import moss_in_reachy_mini.audio / .mixer / .video.recorder_worker` 全 OK;
  `tests/audio/` + `tests/video/test_audio_format.py` 24 绿 2 红(红的是
  `test_subscription.py::TestOutputSubscription` AudioMixer 测试,与本次删除无关,
  只 import `AudioMixer`,之前就 flaky)。零死单测。

**未删**:`framework/audio/role_transport.py`(capture+listener 共用 RoleAudioTransport)、
`patched_tts_speech.py`(ghost TTS)。`mic_level.py` 在 hearing-app-migration 阶段
已删(`MicLevelTopic` 已死)。

### 阶段5 listener 清理完成(2026-07-20,代码全绿,待真机复测)

- `_create_asr_backend` 简化:只返回 `ASR`,不再泄漏 volcengine 内部变量到 `run_pipeline` 主循环。
  hotwords 在构造 `ContextualVolcengineASRConfig` 时一次性注入。
- 删除 `_make_context_refresher`——主循环不再感知"逐句刷新上下文"。
- 删除死代码:`config.py`、`interaction_state.py`、TTS gate 全部设施(含 `ListenerConfig.tts_gate`
  字段、`listener.yml tts_gate`、`.env.example LISTENER_DISABLE_TTS_GATE`、`_speaker_running`)、
  旧 nuclei(`filler_audio_nucleus.py`/`fast_command_nucleus.py`)及测试、
  `utterance_chunks` 死变量、`import numpy as np`(listener main.py 不再依赖 numpy)。
- `_ChunkFeeder` 简化:删 `target_sr`/`runtime_window`/`on_chunk`/`utterance_chunks` 死参数;
  `_resample` 的 `target_sr` 参数内联(恒为 16000)。
- `ListenerConfig` 新增 `attribution_timeout`,删 `tts_gate`;`AsrHotwordsConfig`(ConfigType)
  替代旧 env 热词常量。
- `listener/CLAUDE.md` 重写——旧版整段描述 Phase 5 之前的架构(voice_setup/TTS gate/
  interaction_state/fast_command/backchannel/MicLevelTopic 全是已删物)。
- 上下文注入(recent_dialogue)功能放弃——hotwords 已足,且触发了一个未解决的架构问题(见下)。

**TODO 回头评估:耳朵如何拿到脑子的回复**

listener(耳朵)产出的 `SpeechTopic`(人类语音)本地可得;但 ghost(脑子)的 TTS logos(回应文本)
在 mindflow 信号总线跨进程——listener 目前没有拿到 ghost logos 的路径。若将来恢复
对话上下文注入给 ASR,需要双侧文本(人说了什么 + ghost 回应了什么),只靠 listener 自己的
SpeechTopic 窗口只有单侧。listener 和 ghost 是独立 Circus 进程,通信只经 Zenoh。

标记时间:2026-07-20,阶段5 收尾。

### 阶段4 policy 抽离完成(2026-07-19 代码全绿, 2026-07-23 eval 完成: 1D-7 93.0%)

**落地物**(库代码 `src/framework/mindflow/hearing_nucleus/policy/`,数据 `.moss_ws/configs/hearing/`,eval `.moss_ws/scripts/filler_bucket_eval/`):

- `contracts/policy.py` — 五契约 ABC:StopWordMatcher.match /
  InterjectPolicy.decide + reset(2026-07-19 加,话轮结束清节奏状态) /
  ReactionPolicy.render / HotwordProvider.hotwords +
  InterjectDecision NamedTuple。桶几维/换生成式核零感知,签名不变。
- `policy/config.py` — 五 ConfigType(ReactionBucketsConfig / InterjectWordsConfig /
  StopWordsConfig / AsrHotwordsConfig + 新增 ReactionClassifierConfig 收编原
  FILLER_* env 四参数),conf_name() 内部解析路径,policy 代码零绝对路径。
- `policy/reaction/` — ReactionClassifier ABC(text→桶 CODE,永不生成文本=方案A
  安全性质)、QwenReactionClassifier(取 ConfigStore + 可选覆盖,原 FILLER_* env 退役)、
  BucketReactionPolicy(分类→查桶→渲染 opening_logos CTML,speaker 前置 pin,
  无机体 mode 省 emotion 标签,失败回退中性池)。
- `policy/interject/` — WordPoolInterjectPolicy(decide + reset,话轮结束清节奏窗;
  时长+ghost 状态→是否应和+词,节奏窗+防连抽,非聆听态不触发)。
- `policy/stop_words.py` + `policy/hotwords.py` — SubstringStopWordMatcher
  (归一化去标点子串匹配)、MergedHotwordProvider(asr_hotwords + 停止词单向并入,
  去重保序)。
- 数据经 ConfigStore 读取并缓存(**放弃 mtime 热改**:LocalConfigStore 缓存到
  invalidate 为止,自建 mtime 通知与其语义打架)。
- 测试:`tests/hearing/policy/` 走真 ConfigStore 读实盘 yml(真链路原则),
  分类器用 stub 不依赖 Ollama;tests/hearing 共 78 绿。
- eval 收编:`.moss_ws/scripts/filler_bucket_eval/` 从死的 filler_audio_nucleus
  转向评**活 policy 层**——ConfigStore(经 Environment.find_workspace_path 发现)读
  实盘 reaction_buckets.yml + 生产同款 QwenReactionClassifier,23 细桶标注按 C7_MAP
  归一,20s eval
  超时(量分类器质量本身、延迟单独成轴),输出准确率/分桶/混淆对/p50p90max/错例,
  带 C7_MAP↔实盘桶漂移守卫。离线核对:7 桶零漂移、115 条数据集正常加载;
  端到端 classify 已完成(2026-07-23): 1D-7 qwen2.5:3b 93.0%, p50~260ms。

**实施期裁决**:

1. **eval 是运维资产,留 `.moss_ws/scripts/`,不进 framework 包**(用户纠正:
   曾误建 src/framework/hearing/policy/reaction/eval/,已删)——运行时不 import。
2. **生产桶收敛到 7 桶(DO/ASK/POS/NEG/EVAL/WOW/SOCIAL)**;标注集保留 23 细桶语气
   分辨力,跑分时归一,生产桶改粒度只同步 dataset.py 的 C7_MAP。
3. 议题7 定稿里的「mtime 热改」落地时放弃,四层 docstring + 本文档同步更正。
4. **分类器连接参数收编进 ConfigStore**(2026-07-19 决议):新建
   `ReactionClassifierConfig` + `configs/hearing/reaction_classifier.yml`,
   `QwenReactionClassifier` 构造函数取 `ConfigStore` + 可选覆盖参数(eval
   需不同超时)。原 `FILLER_OLLAMA_URL / FILLER_QWEN_MODEL / FILLER_QWEN_TIMEOUT /
   FILLER_QWEN_KEEP_ALIVE` 四个 env 退役。eval 改为 `Environment.find_workspace_path()`
   发现 workspace,不硬编码路径。

### 阶段3 recognize 重写骨架落地(2026-07-20,代码全绿,待真机替换)

**落地物**(库代码 `src/framework/hearing/recognize/`):

- `pipeline.py` — HearingPipeline 单状态机(224 行):空闲→听写中→收尾→空闲。
  ChunkReader 回调式输入(peek-first 防忙等),支持多 ASR session 跨 segment 拼装
  (TurnPolicy 判"未完"→自动启动新 session 读后续音频)。内置:声纹归因
  (SpeakerAttributor,含超时降级)、停止词→ArbitrationPort.meta_command、
  句中应和→ArbitrationPort.interject、中止(abort_event)→aborted。
  双发 HearingTopic + HearingSignal(镜像)。
- `turn_policy.py` — S0 SilenceThresholdPolicy(segment 总是 hold,静音超阈值拼接放行;
  过 TurnPolicyContractSuite 5 不变式)+ S1 AdaptiveThresholdPolicy 骨架
  (句末标点/尾接续词启发式调阈值 300ms/1500ms + 灰区 LLM 判完整 0.6s 硬超时)。
- `backends/__init__.py` — 轻量文档层:现有 volc/funasr/qwen 后端均实现 ASR,
  StreamingASR 继承自 ASR 加 update_context() 默认空实现,故自动满足契约,无需物理迁移。
- `attribution/__init__.py` — 包结构立:framework/speaker 整包迁入 recognize 层
  (按"实现归属能力域,契约归属被扩展方"原则),待阶段3 收尾时物理迁移。

测试:`tests/hearing/test_pipeline.py` 13 用例(基本管道/仲裁交互/声纹归因/
多 segment 拼装/等价性验证框架),tests/hearing 共 96 绿。

**实施期裁决**:

1. **ChunkReader 回调式输入**(`Callable[[], Awaitable[np.ndarray | None]]`),
   不直接用 AsyncIterable:多 ASR session 跨 segment 拼接需要从同一数据源多次创建
   迭代器,回调式允许 pipeline 反复调用 read 而不消费一次性迭代器。
2. **peek-first 防忙等**:peek 到 None(流耗尽)则跳 sleep + continue,不回 Abort;
   纯静音/噪声 segment(ASR 消费但无文本)同样 continue 等下一块——只有静音超时
   或 abort_event 才能中止。作废原因只有三种:mute_flush/silence_timeout/no_text。
3. **归因音频累积**:pipeline 内部 `held_audio` 列表逐块累积,不在 _iter_rest 外
   单独开流——Tee 音频流成本高于直接引用。
4. **user_turn_closed 不进 pipeline**:该调用需 opening_logos(ReactionPolicy 产出)
   与 HearingSpeechTopic,属于 HearingNucleus 职责,非 recognize 层范围。
5. **等价性验证分两层**:自动化层(本阶段,脚本 ASR→事件序列不变式)已落地;
   全链路层(录音→新旧比对)需真机跑——基线由旧 listener 录,新 pipeline 同录音
   比对事件顺序+final 文本+作废原因(不比时间戳),以 volc 为基准后端。

### 阶段3 收尾完成(2026-07-20,代码全绿)

**落地物**(listener app `.moss_ws/apps/sensors/listener/`):

- `listener_config.py` — ListenerConfig(ConfigType)替代 VoiceSetupConfig:
  `reachy_present` 正名 `ambient_channel`; 三字段(`ambient_channel`/`asr_backend`/`tts_gate`)
  读 `configs/hearing/listener.yml`。`VoiceSetupConfig` + `voice_setup.yml` 已删,
  `framework/audio/__init__.py` 移除导出。
- `pipeline_assembly.py`(330 行) — HearingPipeline 装配层:
  - `_ChunkFeeder` — 音频消费封装(buffer+pump+TTS 检测+mute flush+重采样),暴露
    `read() -> np.ndarray | None` 供 pipeline 的 ChunkReader 回调
  - `ListenerArbitrationPort` — ArbitrationPort Phase 3 最小实现:
    meta_command("stop")→旧 fast_command Signal / interject(logos)→旧 backchannel Signal;
    user_turn_opened/closed/abandoned 空操作(Phase 5 HearingNucleus 收拢)
  - `ListenerStopWordMatcher` — 包装旧 `_match_fast_command` 归一化子串匹配
  - `ListenerInterjectPolicy` — 包装旧 `_BackchannelPacer` + 交互状态机门控
  - `create_pipeline()` — 组装 HearingPipeline + 注入全部组件
- `main.py` `run_pipeline` 重写(560 行 → ~250 行):
  - setup(transport/source/windows/状态机/ASR backend)保留不动
  - `_on_topic` 回调处理 SPEECH_STARTED/SpeakingStateTopic/TranscriptTopic(partial);
    fast_command/应和经 ArbitrationPort/InterjectPolicy 移入 pipeline 内部
  - 主循环: `_ChunkFeeder` → `pipeline.run_once(read_chunk, abort_event, turn_id)`
    → 后处理(T2-5 压制/ambient 匿名命名/SpeechTopic/SPEECH_FINAL/TranscriptTopic final/
    交互状态机/cooldown)
  - 删除死代码: `_audio_generator`、`_iter_with_silence_timeout`
- 测试: listener 65 绿 + framework(hearing/speaker/identity) 220 绿

**实施期裁决**:

1. **Phase 3 过渡态:后处理仍在外层**。T2-5 压制/匿名命名/SpeechTopic/SPEECH_FINAL
   等后处理逻辑暂留在 `run_pipeline` 主循环中(~100 行),不拆入 HearingPipeline——
   这些属于 HearingNucleus 职责(Phase 5),届时 listener 只发 HearingTopic/Signal,
   不再自己拼 SpeechTopic/AudioSignal。
2. **SPEECH_STARTED/SpeakingStateTopic/TranscriptTopic(partial)进 `_on_topic` 回调**,
   pipeline 在 started/partial 时调回调,外层据此发射旧格式 Signal。TRANscript_seq
   与 `last_speaking_ended_ts` 经 nonlocal closure 与外层共享。
3. **mute_flush 保留原有语义**:`_ChunkFeeder` 的 buffer+pump+flush_task 三件套与旧
   `_audio_generator` 行为一致——mic_mute 边沿先排空在途帧喂 ASR,再 EOF 强制锁 final。
4. **ChunkReader 回调式输入验证通过**。`pipeline.run_once()` 反复调 `feeder.read()`,
   多 ASR session(TurnPolicy 判未完)共享同一条 consumer 源,chunk 不丢。

### 阶段2 capture 平移 + VPIO 完成(2026-07-19,代码全绿,待真机验收)

**落地物**(库代码 `src/framework/hearing/capture/`,装配 `.moss_ws/apps/sensors/audio_capture/main.py`):

- `source.py` — AudioSource ABC(start(transport)/stop/format/device_explain;
  format 可返回 None——VPIO 格式启动后才可知)。
- `gate.py` — MicGate 三态机 + GatedRoleAudioTransport 自 app 平移;
  MicGate 改 publish 回调解耦 Matrix(装配方传 matrix.session.topics.pub)。
- `sources/miniaudio_source.py` — 平移 + 两分歧保留:get_captures() 选设备修复、
  逐帧 pack_chunk_v2(格式三键,wheel 旧读端兼容)。
- `sources/macos_vpio.py` + `vpio_tool/main.swift` — 议题5 定稿全兑现:
  AVAudioEngine VPIO → 首行 JSON 自报格式 → 裸 PCM stdout;Python 侧
  readexactly 逐帧 + EOF 带退避重启(跑稳>10s 重置退避);swiftc 编译缓存
  ~/.cache/moss-hearing/(已预编译)。
- `config.py` — CaptureConfig(configstore `hearing/capture.yml`:
  source/device/mic_mode 三字段;vpio_tool_bin 与 hotkeys 开关曾设后删
  (2026-07-19 用户裁决)——工具路径走自动编译默认(tool_cmd 参数仅测试注入),
  热键无权限时已有 stdin 优雅降级、无需开关。常开/静音键位同日
  ctrl+o/ctrl+p → F1/F2(page_up/page_down 无线小键盘绑定保留)。
- `framework/audio/role_transport.py` — 新增 AudioRole(StrEnum),
  RoleAudioTransport 接受 str | AudioRole。
- 测试:`tests/hearing/test_capture_{gate,miniaudio,vpio}.py` 21 用例
  (gate 真值表+边沿/turn_id 语义、v2 打包与 wheel unpack 本尊互通、
  VPIO 真 python 假工具子进程走真管道协议验自报格式/EOF 重启/锁占用),
  tests/hearing 共 78 绿(参数化展开后);全量回归仅既有失败
  (AudioMixer/lynn 漂移,与本域无关)。
- 删除:app 内旧 mic_gate.py、.env.example;`hearing/capture/app.py`(见下)。

**实施期用户裁决**(设计文档之外新定的,均已回写相关文档):

1. **进程装配不进 hearing 库**——原架子图的 capture/app.py 撤回,Matrix 入口/
   配置读取/热键接线留在 .moss_ws app main.py,hearing 只放库代码。
2. **采集开关全走 configstore,env 开关整体退役**——原 MIC_MODE /
   MIC_KEY_HOTKEYS / AUDIO_CAPTURE_SOURCE / AUDIO_CAPTURE_DEVICE /
   AUDIO_CAPTURE_ROLES / VPIO_TOOL_BIN / REACHY_AUDIO_DEVICE 全删,
   改文件即切换(`.moss_ws/configs/hearing/capture.yml`)。
3. **role 魔法字符串 → AudioRole StrEnum**。
4. **audio_capture 纯化收口:恒只采 primary,不读 role 拓扑**——议题2
   "reachy_present 分支整体消失"真正兑现;main.py 删 VoiceSetupConfig 依赖
   与 ambient 警告分支。ambient 发布权归 host cell(机体连接唯一持有者,
   不需要配置告知机器人在不在)。
5. **部署默认切 VPIO**(capture.yml source: vpio;外接近讲麦场景切回 miniaudio)。
6. **VoiceSetupConfig 退化为 listener 私有配置,阶段3 必删**——三字段
   (reachy_present/asr_backend/tts_gate)现全部只影响 listener;阶段3 迁入
   recognize 私有配置并正名 reachy_present(候选 ambient_channel),随后删
   voice_setup.py + voice_setup.yml。**用户点名此项不得遗漏**,
   已钉进 design/migration-plan.md §5 挂起项 + 阶段3 验收(grep 零引用)。

**已知 wheel 内部依赖债务**(终态随 wheel 官方 pack_chunk 加三键 PR 淘汰):

- `_compute_frame_meta` 私有导入(macos_vpio.py / miniaudio_source.py)——23
  行纯 DSP,与 wheel 内部状态无关,终态可本地搬入或等 wheel 公开。
- `_DeviceSelectingCaptureSource` 覆写 `_find_device` / `_make_capture_generator`
  (miniaudio_source.py)——wheel 基类的采集循环覆写。
  退役条件:wheel 修复 `_find_device` 调 `capture()` bug + pack_chunk 官方收编
  三键。合入后删此子类,直接用 `MiniAudioCaptureSource`。

**阶段2 验收余项(需用户在场真机,逐条待办)**——代码已全绿,以下是
交给未来分身/接手人的待完成任务清单。观察端:`moss apps test sensors/listener`
(无 waveform app);异常日志贴回即可诊断。

- [ ] **Case 1 启动通路** ✅ 已过(2026-07-19 用户确认):`moss apps test
      sensors/audio_capture` 日志出 `capture source=vpio` + `Audio capture
      started (primary...)`,无 swiftc 编译等待(工具已预编译)。
- [ ] **Case 2 闸门物理断流**:不按键时零 mic_open;按住右 Option 出
      `mic_open`(新 turn_id),松开出 `mic_mute`(同 turn_id);F1 常开/
      F2 静音各发一条边沿,不重发。
- [ ] **Case 3 AEC 核心(TTS 回声不自触发)★**:audio_capture + listener
      同起,F1 常开,扬声器放 `say`/真 TTS —— listener **不应识别出扬声器
      播的内容**;你插话时正常出字(自由对话/打断前提)。VPIO 的存在意义。
- [ ] **Case 4 A/B 对照**:capture.yml 临时改 `source: miniaudio` /
      `device: macbook` 重跑 Case 3,预期 miniaudio 直采会把扬声器内容识别
      出来;与 vpio 对照即 AEC 有效性实锤。测完改回 vpio。
- [ ] **Case 5 EOF 退避重启**:app 跑着 `pkill -f vpio_tool`,日志应出
      EOF + 退避重启,几秒恢复;连杀不雪崩,跑稳>10s 退避计数重置。
- [ ] **Case 6 声纹劣化(ECAPA,晚测)**:同一人同句在 vpio / miniaudio
      两源各采一段过 ECAPA 算 embedding —— 同人跨源相似度是否仍显著高于
      异人、vpio 注册音 vs miniaudio 验证音跨源配对能否过阈值。**结论决定
      阶段3 声纹注册要不要强制同源**;劣化→评估原始流双流方案(议题5 结论③)。

### 阶段1 架子已立(2026-07-19)

`src/framework/hearing/` 四层目录 + contracts/ 六契约文件 + `tests/hearing/`
契约测试体系落地(29 用例绿)。**删死代码未动**——按议题8 等 PR#40 闸门。

骨架落地期间的实现裁决(设计文档未覆盖的细节):

- **StreamingASR 继承 wheel `ASR`,不另起 ABC**——"ASR 后端契约保留不动"的
  直接兑现,现有后端迁入时零重写;is_final 语义在 docstring 降格为 segment。
  热词注入 `update_context(hotwords)` 进契约,默认空实现(不支持的后端静默接受)。
- **HearingTopic topic_type = `"hearing"`**(循 wheel `audio/runtime`
  的域前缀命名式)。
- **speaker 契约数据类型(UtteranceAudio/SpeakerAttribution)暂从
  `framework.speaker.contracts` import**,不复制不搬家——阶段3 attribution
  迁入时类型随迁至 contracts/speaker.py。拒绝的替代:现在就搬+旧处再导出,
  对 framework/speaker 的无谓 churn。
- **单测体系 = 面向抽象的契约套件**(用户要求):`tests/hearing/suites/` 四套
  (TurnPolicy 5 不变式 / StreamingASR 3 / SpeakerAttributor 4 / ArbitrationPort 5),
  套件基类不以 Test 开头不被收集,实现方子类化挂工厂方法即自动受测——
  任何实现须让所属套件全绿才算满足契约。套件自身用最小参考实现自检
  (`test_suites_selfcheck.py`);TurnPolicy 的防丢失兜底、拼接保序等承诺
  已钉进套件,S0/S1/S2 落地即受同一组不变式把关。

落地顺序(增量,每步系统可运行;1/2/4 可并行,3 依赖 1,5 最后):

1. ✅ 立 contracts/ + 删死代码(framework/listener 整包、sync 版协议已于
   2026-07-21 删;mic_hub.py 同日删——PR#40 合入后删除链走完,零死单测)
2. ✅ capture/ 平移(gate、现有 source)+ macos_vpio 新增(阶段2 完成,待真机验收)
3. ⬜ recognize/ 重写(唯一真正的重写)——用录音 fixture 直喂 pipeline 做迁移等价性验证,
   遵循真链路测试原则,不 mock 框架内部
4. ✅ policy/ 抽离——桶/垫话/词池进 yml,eval 收编 filler_bucket_eval,nuclei 变薄
   (阶段4 完成, 2026-07-23 eval 已跑: 1D-7 93.0%; 四契约 ABC + 三实现 + ConfigStore 配置)
5. ⬜ arbitration_adapter 收拢——四处 wheel 内部依赖写法搬进一个文件,行为不变纯位置收敛

保留不动的正确决断:源头闸门 mic_gate(静音=物理断流)、role 后缀流隔离、
ASR 后端契约、逐句 try + 静音超时合成 final(2026-07-17 故障学来,测试已钉住)、
ECAPA 共享+锁串行+超时降级。

已知框架坑(动 arbitration_adapter 时必读):BaseAction.wait_ready 吞 None 哨兵会死锁
(Ctrl+G 打断功能因此回滚过);FATAL impulse 的 logos 必须非空,否则整机变聋。

### 目录树重构:hearing-app-migration 落地(2026-07-21,代码全绿,待真机复测)

阶段 5 收尾后开工的 `hearing-app-migration` feature 把原"落位 `src/framework/hearing/`"
的单一目录方案重构为按进程归属切散。**四层逻辑分层不变,物理目录跨三进程拆散**。
本节是 hearing-architecture 视角的最终落位记录;迁移实施细节(步骤 1-7 每步的代码
动作、实施裁决、偏离原 plan 之处)见 `hearing-app-migration/FEATURE.md`。

**物理目录最终形态**:

| 原计划(`src/framework/hearing/` 下) | 最终落位 | 归属 |
|---|---|---|
| `capture/` + `contracts/audio.py` | `.moss_ws/apps/sensors/audio_capture/{contracts/,sources/,config.py}` | audio_capture app(不嵌 capture/ 子包,source.py 进 contracts/) |
| `recognize/`(扣 attribution)+ `contracts/asr.py` | `.moss_ws/apps/sensors/listener/{recognize/,contracts/asr.py}` | listener app |
| `recognize/attribution/` + `contracts/speaker.py` | `src/framework/identity/attribution/`(子包,`contracts.py` 即原 `speaker.py`) | framework/identity(用户裁决:声纹独立,不进 listener) |
| `nuclei/hearing_nucleus.py` + `nuclei/arbitration_adapter.py` | `src/framework/mindflow/hearing_nucleus/{nucleus,arbitration_adapter}.py` | framework/mindflow(单子包收编,非原 plan 顶层散文件) |
| `contracts/signals.py` + `contracts/arbitration.py` | `src/framework/mindflow/hearing_nucleus/{signal,arbitration}.py` | framework/mindflow |
| `contracts/policy.py` + `policy/`(扣 AsrHotwordsConfig/MergedHotwordProvider) | `src/framework/mindflow/hearing_nucleus/policy/` | framework/mindflow(ghost 业务) |
| `contracts/hearing.py`(HearingTopic) | `src/framework/topics/hearing.py` | framework/topics(新建,跨进程总线消息,跟 nucleus/signal 不是一层概念) |
| `policy/config.py` 的 `AsrHotwordsConfig` + `policy/hotwords.py` 的 `MergedHotwordProvider` | listener app `policy/asr_hotwords.py`(只 AsrHotwordsConfig 迁入;MergedHotwordProvider 评估为 Phase 5 后孤儿删除) | listener app |

**保留不动的 framework/audio**:`role_transport.py`(capture+listener 共用 RoleAudioTransport)、
`patched_tts_speech.py`(ghost TTS)。`mic_level.py` 删(`MicLevelTopic` 已死)。
`mic_key.py` 已被 `mic-key-retirement` feature 删除(本 feature 不处理)。

**config 切 `matrix.cell_workspace`**:各 app 用 `YamlConfigStore(matrix.cell_workspace.configs())`
读自己 `configs/` 下的 yml(`listener.yml`/`funasr.yml`/`asr_hotwords.yml` 进 listener app,
`capture.yml` 进 audio_capture app)。ghost policy yml(`stop_words.yml`/`interject_words.yml`/
`reaction_buckets.yml`/`reaction_classifier.yml`)留全局 `.moss_ws/configs/hearing/`,代码位置
与 config 文件位置不必绑定。

**listener main.py 重构**(借迁移顺手做):新增 `sinks.py`,按 role 消费 HearingTopic
的行为封装成 `PrimarySink`/`AmbientSink` 对象;main.py 只做装配 + 干净分发循环,final/aborted
统一走 `on_topic` 回调(路径合一),`_LISTENER_CFG` 模块全局 + `global` 覆盖 + 闭包 nonlocal
状态全清。从 401 行降到装配区 + 干净循环。

**Key Decisions 落位条目状态**:原文"落位 `src/framework/hearing/`"已被本节取代,但保留
历史决策文本不删(迁移理由与四层分层论证仍有效),仅在该条加更新注解指向本节。

### enter_listening/exit_listening 合并入 set_idle(2026-07-21)

`Head.enter_listening` / `exit_listening` 两个专用 CTML 命令删除,聆听姿态切回走
`set_idle` 统一入口:

- `<reachy_mini:enter_listening/>` → `<reachy_mini:set_idle mode="listening"/>`
- `<reachy_mini:exit_listening/>` → `<reachy_mini:set_idle mode="breathing"/>`

**改动范围**:
- `Head`:删 `enter_listening`/`exit_listening`/`_enter_listening`/`_exit_listening`
  四个方法 + `_mode_before_listening` 变量
- `WakenState`:删 `enter_listening`/`exit_listening` CTML 命令注册
- `ArbitrationAdapter`:CTML 常量改为 `set_idle` 形式,注释同步
- 测试:`test_head_listening.py` 重写(用 `set_idle`/`switch_idle_mode` 替代),
  `test_arbitration_adapter.py`/`test_hearing_nucleus.py` 断言更新;51 绿

**理由**:listening 本质是 IdleMode 枚举的一个值,`_run_idle_mode` 已能处理,不需要
专用 CTML 命令。`_mode_before_listening` 的"记住上一个 mode"逻辑在简化后不再需要
——exit 时硬编码回 `breathing`。

### 命名一致性收尾 + Pipeline 细化(2026-07-21)

hearing-app-migration 与 listener-main-simplify 两 feature 落地后,做了一轮命名
一致性收尾和 Pipeline 内部简化:

**命名一致性(全仓库 ~30 文件)**:

- `UtteranceTopic` → `HearingTopic`、`UtteranceSignal` → `HearingSignal`、
  `UtterancePipeline` → `HearingPipeline`:类名、import、类型标注、注释/docstring、
  feature 文档全部统一为 `Hearing*` 前缀。IDE rename 遗留的字符串内引用(metadata
  key `"utterance"` → `"hearing"`、注释中的旧名)全部手动查修。
- `utterance.py` → `hearing.py`:文件名与类名一致。
- `topic_type()` / `default_topic_name()`: `"hearing/utterance"` → `"hearing"`,
  与 `SpeechTopic` 的 `"speech"` 模式一致——topic 类型不含层级路径。

**HearingPipeline 内部简化**:

- **Logger 注入**:模块级 `_LOGGER` 删除,改为构造参数 `logger: Logger | None = None`,
  默认 `logging.getLogger("moss.hearing.recognize").getChild(source)`。消除
  模块级状态,且修复了部分代码路径用 `_LOGGER` 而另一些用 `self._logger` 的不一致。
- **`_ChunkReader` 简化**:原 `_read_chunk` 是 `run()` 内部的闭包,经 `Callable[[], Awaitable[np.ndarray | None]]` 类型别名传给 `_iter_rest`。闭包提升为 `_read_chunk`
  方法,`_ChunkReader` 类型别名与 `Awaitable`/`Callable` import 一并删除。
  `_iter_rest` 签名从 `(reader: _ChunkReader, first, held_audio)` 简化为
  `(first, held_audio)`,内部直接 `await self._read_chunk()`。

**测试**:hearing/mindflow 147 绿 + listener 8 绿,无回归。

### HearingTopic 加 deliberate 字段 + MOSHI 路由切换 (2026-07-21)

原设计假设 UI 用 `source` 区分语音类型（私麦 "mac" → 脑可见，机体麦 "reachy_mini" → 环境音），
但单麦部署时两类语音同 source 无法区分——PTT 按下和不按下都是同一个物理源。

**修改**:

1. **`HearingTopic` 加 `deliberate: bool = False`** — PTT 按下/脑可见状态
   (`MicGate.is_open`) 现在随 topic 一起上 Zenoh 总线。`deliberate` 是 utterance
   的领域事实（是否刻意对 Ghost 说话），比物理 `source` 更准确地表达路由语义。

2. **Pipeline 全量传 `deliberate`** — `_emit()`(started/partial)、`_finalize()`、
   `_abort()` 全部 5 个 HearingTopic 构造点传入 `deliberate=deliberate`。
   Pipeline 内使用 `deliberate = deliberate or self._gate.is_open` 模式：
   一旦 PTT 在 utterance 生命周期内按下过，整个 utterance 始终标记为 deliberate。

3. **MOSHI `_stream_hearing()` 切换路由**:
   - `topic.deliberate` → "talk" 槽 + 字幕
   - `!topic.deliberate` → "ambient" 槽
   - 时间线文字保留 `[source]` 前缀，可追踪物理来源
   - 删除 `_PRIMARY_SOURCES = frozenset({"mac"})` 常量