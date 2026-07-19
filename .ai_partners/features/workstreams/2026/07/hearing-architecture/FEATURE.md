---
title: Hearing Architecture
status: draft
priority: P0
created: 2026-07-19
updated: 2026-07-19
depends: []
milestone:
description: >-
  听觉全链路重构:四层架构 + ArbitrationPort 防腐层,收敛三套依赖 wheel 内部实现的打断写法、
  千行 listener main、三份话语契约;新增 macOS VPIO AEC 解锁纯电脑自由对话。
---

# Hearing Architecture

> Use `moss features set-status hearing-architecture <status> -m "note"` to update state.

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

## Design Index

- `design/alignment-table.md` — 19 项需求/正确实现/现状问题对齐表(P0-P3 定级)
- `design/target-architecture.md` — 四层目标架构、目录架子、UtterancePipeline、打磨回路
- `design/audio-stream-contract.md` — 议题2 定稿:PCM 流契约(含背景知识:Matrix
  stream/topic 双通道区别、pack_chunk 现有线上格式)。**文档约定:结论必须连同看懂
  结论所需的背景一起记录**,读者不应需要追问"为什么"。
- `design/turn-policy.md` — 议题3 定稿:判停契约 TurnPolicy(含背景:为何纯静音
  阈值判停注定不行、LiveKit 三层判停分类、现状三后端三套判停)。
- `design/arbitration-nucleus.md` — 议题4 定稿:仲裁防腐层与耳核(含背景:wheel
  强度比大小仲裁机制、四处内部依赖写法的具体手法、项目侧 Signal/Nucleus 三个结构病)。
- `design/capture-vpio.md` — 议题5 定稿:capture 层与 macOS VPIO(含背景:现状
  audio_capture 哪些保留、推/拉模式裁决、Swift 工具管道协议、声纹验证项)。
- `design/recognize-pipeline.md` — 议题6 定稿:UtterancePipeline(含背景:topic
  与流的区别、回声防御为何整体删除、taps 机制为何取消、等价性验证方案)。
- `design/reaction-policy.md` — 议题7 定稿:policy 层落法(含背景:"意图识别"
  正名第一反应分类、桶+池 vs 生成式对比、二维桶论证——**桶维度未定稿**)。
  §6 是**交接指南**:第一反应分类/热词/应和词池三块将交给专人打磨,该节
  自成一体(现状代码位置、目标位置、对外接口、硬约束与事故背书、评测),
  接手人从 §6 读起即可上手。
- `design/migration-plan.md` — 议题8 定稿:迁移与删除策略(含背景:待删/待迁
  清单实测规模、PR#40 与 mic_hub 删除链的关系)。
- `design/lifecycle-nucleus.md` — 议题9 定稿:GreetingNucleus 裁决(含背景:
  它的预热 hack 出身、直发 shell 的旁路问题)→ 从零设计为生命周期核。

## Key Decisions

- **落位 `src/framework/hearing/`**,不是顶层 `src/hearing/`。听觉域整体属于机体无关
  框架层;替代 framework/listener(删)、收编 framework/audio 听觉部分、迁入 mindflow
  听觉两核(filler/fast_command;greeting 经议题9 裁定不属听觉域,另行重设计)。机体相关源(reachy webrtc)留在机体层经
  AudioSource 契约接入。
- **四层分层**:capture(纯 IO+AEC+闸门) / recognize(PCM→事实,零策略) /
  nuclei(事实→仲裁意图,薄) / policy(意图桶、垫话、应和节奏、热词——数据驱动可热改,
  ★打磨区★)。层间只经 contracts/ 通信,禁止跨层 import。
- **ArbitrationPort 防腐层是方案支点**:wheel 没有打断原语是现实,所有依赖其内部实现的写法(强度魔法数、
  FATAL 绕死锁、absorb 改名)必须全部集中在 `arbitration_adapter.py` 一个文件,上层只说
  `port.declare_barge_in()`。wheel 出原语后整文件替换,四处内部依赖写法同时退役。
  拒绝的替代:直接给 wheel 提原语再动手——依赖外部节奏,防腐层让两边解耦。
- **【议题1 定稿】话语契约 = SpeechTopic(wheel 会话流) + UtteranceTopic(hearing 生命周期),
  不做"合三为一"**。查证发现 SpeechTopic 是跨域契约(wheel speech_module 的 ghost TTS 侧
  也发布 role='ghost',TopicWindow 即会话窗口),取代它会把 ghost 的话踢出会话上下文——
  原"唯一 UtteranceTopic"方案在此修正。缺字段(channel/turn_id/speaker_status)走子类
  HearingSpeechTopic 扩展(topic_type 不变,extra=ignore 双向兼容),同步给 wheel 提 PR。
  UtteranceTopic 收编 TranscriptTopic+SpeakingStateTopic。Signal 信封直接用 wheel 的
  AudioSignal,不自造。
- **契约设计原则:topic 领域内聚,发布方不关心消费方**(已写入项目 CLAUDE.md)。
  字段/事件的辩护词必须是领域事实,"为了让 X 能……"式理由打回。反例:旧 TranscriptTopic
  为 GUI 字幕设计,消费方语义倒灌传感器域。
- **【议题6 定稿修订】千行 main 的解法 = UtterancePipeline 单状态机,初稿的 taps
  订阅者与 AdmissionPolicy 全部取消**:回声防御整体删除不迁移(AEC 在采集口物理
  解决——macOS VPIO + reachymini 机体自带 AEC,残余问题回采集层解,不撒 if 进
  recognize);字幕/音量不发(GUI 订 UtteranceTopic 看字幕、订 PCM 流自算音量,
  消费方自理);砍完唯一订阅者只剩发信号,并入 pipeline 本职(双发 topic+signal),
  taps 机制无存在价值。作废原因剩 silence_timeout/mute_flush/no_text。
  判停语义归 TurnPolicy 契约,与 ASR 后端分离(解决换后端=换对话节奏)。
  等价性验证:录音喂旧 listener 存事件序列基线,新 pipeline 同录音比对(不比
  时间戳),以 volc 线上默认后端为基准。详见 design/recognize-pipeline.md。
- **【议题7 定稿】policy 层落法**:"意图识别"正名**第一反应分类(reaction)**——
  它不路由功能,只决定 LLM 回答前那一声反应的语气;架构维持桶分类+人工词池
  (用户原始设计:延迟有界、口吻可控、可测;生成式作为可替换实现走 eval 数据
  裁决,"打脸"病根在池里混进有内容的句子,非桶太少);桶维度**倾向二维但未定稿**
  (类型维管垫话、情绪维管表情——两个产出各配一维,恰好二维;4+4 份池覆盖 16 组合,
  一次调用吐双标签延迟不变);对核接口 render(text)→opening_logos 稳定,换桶方案
  =换 policy 内实现,核零感知。热改=文件 mtime 检查重读(改完保存下一句生效,
  不建通知设施);eval 收编 filler_bucket_eval,两维准确率×延迟一条命令出报表。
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
  **单信号 UtteranceSignal(started/partial/final/aborted,镜像 UtteranceTopic)+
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
  每阶段验收标准表(阶段5 = 四个打断场景真机复测行为一字不变);新旧切换
  **不做 feature flag 双跑**(等价性验证在切换前离线完成,切换=mode 换 app,
  回退=git revert,旧 listener app 跑稳一周内保留)。greeting_nucleus 单独议。
  详见 design/migration-plan.md。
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

落地顺序(增量,每步系统可运行;1/2/4 可并行,3 依赖 1,5 最后):

1. 立 contracts/ + 删死代码(framework/listener 整包、sync 版协议;mic_hub 待
   recorder_worker 改订 audio/pcm/{role} 流后删)
2. capture/ 平移(gate、现有 source)+ macos_vpio 新增
3. recognize/ 重写(唯一真正的重写)——用录音 fixture 直喂 pipeline 做迁移等价性验证,
   遵循真链路测试原则,不 mock 框架内部
4. policy/ 抽离——桶/垫话/词池进 yml,eval 收编 filler_bucket_eval,nuclei 变薄
5. arbitration_adapter 收拢——四处 wheel 内部依赖写法搬进一个文件,行为不变纯位置收敛

保留不动的正确决断:源头闸门 mic_gate(静音=物理断流)、role 后缀流隔离、
ASR 后端契约、逐句 try + 静音超时合成 final(2026-07-17 故障学来,测试已钉住)、
ECAPA 共享+锁串行+超时降级。

已知框架坑(动 arbitration_adapter 时必读):BaseAction.wait_ready 吞 None 哨兵会死锁
(Ctrl+G 打断功能因此回滚过);FATAL impulse 的 logos 必须非空,否则整机变聋。
