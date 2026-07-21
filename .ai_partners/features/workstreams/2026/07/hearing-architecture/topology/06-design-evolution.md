# 设计演进与当前架构优势

本文档记录 hearing-architecture 从初始设计到当前落地的完整演进过程——最初的设计假设
哪些被保留、哪些被后续 feature 推翻或重构、以及最终产物的设计优势。

## 1. 初始设计：四层架构 + 防腐层（hearing-architecture 阶段 1-5）

### 设计假设

- **单一目录** `src/framework/hearing/` 承载全部听觉域代码——四层子包
  （capture/recognize/nuclei/policy）+ contracts/，全部作为 framework 共享库。
- **四层分层**：capture（纯 IO+AEC+闸门）/ recognize（PCM→事实，零策略）/
  nuclei（事实→仲裁意图，薄）/ policy（意图桶、垫话、应和节奏——数据驱动，打磨区）。
  层间只经 contracts/ 通信，禁止跨层 import。
- **ArbitrationPort 防腐层**是方案支点：所有依赖 wheel 内部实现的打断写法（强度魔法数 200、
  FATAL 绕 wait_ready 死锁、absorb 通道改名 `{id}::final`）集中在 `arbitration_adapter.py`
  一个文件。wheel 出打断原语后整文件替换，上层零改动。
- **话语契约**：SpeechTopic（跨域会话窗口）+ HearingTopic（hearing 生命周期）双 topic。
  TranscriptTopic + SpeakingStateTopic 收编入 HearingTopic，不做"合三为一"。
- **channel="primary"/"ambient"** 双通道 role 设计区分私有麦和板载麦，listener 按
  `ListenerConfig.roles（）` 推导要跑的 pipeline 列表。
- **AEC 方案**：macOS VPIO 系统级回声消除（第三方软件方案被否），作为新 AudioSource 分支。
- **策略层 ConfigStore + yml**：桶/垫话/热词/停止词全走类型化配置，放弃 mtime 热改。
- **议题 8 死代码删除链**：PR#40 合并为闸门 → 删 mic_hub.py（566 行）→ 删
  framework/listener/（12 文件 308K）。

### 此阶段保留至今的设计决策

- ArbitrationPort 防腐层方案（支点未变）
- SpeechTopic + HearingTopic 双 topic 契约
- 四层逻辑分层（物理目录变了，分层不变）
- macOS VPIO AEC 方案
- policy 层 ConfigStore + yml 数据驱动
- 接口用 abc.ABC 显式继承，不用 typing.Protocol

## 2. 物理目录拆散（hearing-app-migration）

### 推翻了什么

单一 `src/framework/hearing/` 目录方案。

### 为什么推翻

hearing 代码实际跨三进程消费——listener 用 recognize/ + asr 契约、audio_capture 用
capture/ + audio 契约、ghost 用 nuclei/ + policy/ + arbitration。单目录成了"三进程
公共垃圾桶"，改一处要担心三处。config 也全堆全局 `.moss_ws/configs/hearing/`，各 app
配置不自治。

### 落地形态

`framework/hearing/` 整包消失，按进程归属切散：

| 原位置 | 新位置 | 归属进程 |
|--------|--------|---------|
| capture/ + contracts/audio.py | `.moss_ws/apps/sensors/audio_capture/` | audio_capture |
| recognize/ + contracts/asr.py + asr_hotwords | `.moss_ws/apps/sensors/listener/` | listener |
| nuclei/ + arbitration + signal + policy/ | `framework/mindflow/hearing_nucleus/` | ghost |
| contracts/hearing.py（HearingTopic） | `framework/topics/hearing.py` | 跨进程共享 |
| attribution/ + contracts/speaker.py | `framework/identity/attribution/` | framework 共享 |

- **config 自治**：listener 和 audio_capture 各用 `YamlConfigStore（matrix.cell_workspace.configs（））`
  读自己 `configs/` 下的 yml，不再走全局 `matrix.configs`。ghost policy yml 留全局。
- **listener main.py 顺手重构**：新增 sinks.py（PrimarySink/AmbientSink 封装 role 行为），
  删 `_handle_final_utterance` + `_on_topic` 闭包 + nonlocal 状态。
- **HearingSpeechTopic 评估为死代码删除**：两扩展字段零生产消费点，原"面向未来占位"
  违反"不面向未来构造"原则。

**四层逻辑分层不变**，这是关键——物理目录跨三进程只是"谁 owns 什么文件"的调整，
capture→recognize→nuclei→policy 的分层架构和层间契约不受影响。

## 3. 深度简化（listener-main-simplify + mic-key-retirement）

### listener-main-simplify

针对 hearing-app-migration 后仍有 401 行的 main.py，三条根因（装配与运行未分离、
role 字符串穿透多层分支、子系统边界不清）驱动：

- **`run_pipeline` 消除**：Pipeline 自持 stream/ASR/gate 生命周期，`run（）` 零参数
  自循环。main 只看装配 + `asyncio.gather（*（p.run（） for p in pipelines））`。
- **PCM 消费 5 层→1 层**：`RoleAudioTransport → MiniAudioCaptureSource → Consumer
  → unpack → _ChunkFeeder`（~100 行装配+50 行类）→ `matrix.session.get_stream（）`
  （1 行），pack_chunk 升级 v2 自描述格式。
- **sinks.py 激进退役**：四层继承（ABC→_SpeechPublishingSink→PrimarySink/AmbientSink）
  包裹 3 行业务逻辑，on_started/on_partial/on_aborted 全是空操作。pipeline 直注
  transport + session，删 119 行。
- **MicGate API 重设计**：封装 pynput/stdin/event 同步，main 接线从 ~35 行缩为 3 行
  （`MicGate（...）` + `await gate.start（）` + log）。
- **HearingPipeline.run（） 双层 while 摊平为单层**：外层只做状态重置，内联 `_reset（）`
  惰性状态管理替代。
- **_ChunkReader 闭包→方法** + **Logger 注入**：消除模块级全局状态。
- **`ContextualVolcengineASRConfig` YAML 化**：与 `FunASRConfig` 同模式，hotwords 移入
  构造参数，两后端配置方式统一。

### mic-key-retirement

按键事件从跨进程 pub/sub topic 变为进程内状态：

- **audio_capture 纯化为采集层**：删三态闸门，持续发 PCM，AEC（VPIO）持续运行不断。
  按键关时不截流，AEC 不丢状态。
- **listener 持按键闸门（软件静音）**：pynput + stdin reader 迁入 listener，
  gate close 边沿直接 abort 当前 utterance（reason=`"gate_closed"`）。
- **MicKeyTopic 完全退役**：`framework/audio/mic_key.py` 删，三个消费方
  （audio_capture 闸门/listener turn_id+flush/ghost Head 聆听姿态）全部替代。
- **Head 聆听姿态切 HearingSignal → Impulse.logos → CTML**：不再跨进程订 MicKeyTopic，
  延迟 ~200-500ms（等 ASR 第一个 partial），Head 姿态 100ms 级可接受。

## 4. 语义模型升级（deliberate-speech-model + enter/exit_listening 合并）

### deliberate-speech-model

推翻了初始设计的 `channel="primary"/"ambient"` role 模型：

- **问题**：三个独立概念（物理源/说话人身份/说话意图）被压缩成一个 `role` 枚举。
  物理源和意图绑死，无法表达"私有麦听到路人"或"板载麦听到佩戴者"；PTT 控制 PCM 截断
  而非语义标注；自由对话（声纹自动化）需要改架构。
- **新模型**：`source: str`（物理源，在 HearingTopic 上）+ `deliberate: bool`（意图，
  在 HearingSignal 上）。物理源和意图解耦；Topic 回答"发生了什么"，Signal 回答
  "你该怎么做"，各归各层。
- **PTT 语义变更**：PTT 关 = 所有来源标 `deliberate=false`，PCM 照流，ASR 照跑。
  ghost 仍能感知周围对话（作为 context），只是不打断不回应。
- **AudioRole StrEnum 退役**：`RoleAudioTransport` → `SourceAudioTransport`，
  PCM 流 key 从 `audio/pcm/{role}` 改为 `audio/pcm/{source_name}`。
- **Gate 提升为 listener 级共享**：一个 `MicGate` 所有 source pipeline 共同服从，
  不再有"primary 才有 gate"的特殊分支。
- **三种模式差异只在"谁写 deliberate"**：PTT（按钮）/常开（恒 true）/自由对话（声纹），
  listener 和 nucleus 一行都不需要改。
- **步骤 1-3 已落地**：source/deliberate 字段、AudioRole 退役、gate 控标签不截 PCM。
  **步骤 4-5 blocked**：声纹识别不准，多麦同人去重和自由对话模式无法推进。

### enter_listening/exit_listening 合并入 set_idle

- `Head.enter_listening` / `exit_listening` 两个专用 CTML 命令删除
- `<reachy_mini:enter_listening/>` → `<reachy_mini:set_idle mode="listening"/>`
- `_mode_before_listening` 变量删除（listening 本质是 IdleMode 的一个值，不需专用命令）

## 5. 命名一致性 + 收尾

- **Utterance→Hearing 全仓重命名**：UtteranceTopic→HearingTopic、
  UtteranceSignal→HearingSignal、UtterancePipeline→HearingPipeline。
  类名、import、类型标注、注释/docstring、feature 文档、metadata key 全部统一。
- **死代码删除链完全执行**（2026-07-21）：PR#40 合入 → mic_hub.py 删除 →
  framework/listener/ 整包删除 → framework/hearing/ 整包目录删除。零死单测。
- **listener 零 env**：`LISTENER_ROLES`/`ASR_BACKEND`/`ASR_HOTWORDS`/`FUNASR_HOTWORDS`/
  `SUPPRESS_PRIMARY`/`PUBLISH_PARTIALS` 全删，改 yml 即改行为。

## 当前设计的七项结构优势

与初始设计（单一 framework/hearing/ 目录 + channel=primary/ambient + 跨进程控制信号）相比：

### 1. 采集纯化，AEC 持续

audio_capture 只管"从哪个物理设备采到了什么声音"，不持闸门、不做语义判断。PCM 持续流，
AEC（VPIO）不受按键影响，PTT 松键不再丢 AEC 收敛状态。换麦克风只改 capture.yml
`source/device` 两字段。

### 2. 识别独立，app 自包含

listener 的所有代码和配置在自身目录下，换 ASR 后端只改 `listener.yml asr_backend`
一行。ASR 工厂不感知 PersonRegistry（热词外部构建传入），pipeline 只依赖 `ASR` 抽象契约。
listener 自身零 env。

### 3. 策略可替换，数据驱动

policy 层全部走 ConfigStore + yml，改垫话/热词/停止词/应和节奏不重启任何音频进程。
桶分类→词池渲染的 pipeline 对核暴露稳定接口（`ReactionPolicy.render（text, speaker） → str`），
换桶方案 = 换 policy 内实现，核零感知。

### 4. 防腐层集中，wheel 解耦

所有 wheel 内部依赖写法（强度魔法数/FATAL 绕死锁/absorb 改名/bc id 借用）集中在
`ArbitrationAdapter` 一个 361 行文件。上层 `HearingNucleus` 只说
`adapter.user_turn_opened（id）`，不说 impulse/strength/absorb。wheel 出打断原语后
整文件替换，其余代码一行不改。

### 5. 语义解耦，source≠intent

`source`（物理源，领域事实）和 `deliberate`（意图，信号总线路由）独立。PTT/常开/自由对话
三种部署形态共享同一套 listener + nucleus 代码，差异只在"谁写 `deliberate` 这个 bool"。
多源多麦场景（私有麦+板载麦+机体麦）自然支持，不做硬编码 channel 分支。

### 6. 无跨进程控制信号

按键闸门在 listener 进程内（软件静音），pynput 回调→状态机→gate.is_open 全程内存变量，
零跨进程消息依赖。没有"启动竞态错过 mic_mute 导致麦裸奔"的结构性缺陷，没有心跳补丁，
没有 retained message 模拟。静音态 = gate 关 = deliberate=false，PCM 照流 ASR 照跑，
隐私关键路径（音频不进脑）从君子协定变物理事实。

### 7. 自描述 PCM 格式

v2 pack_chunk 每个 chunk 带 rate/channels/dtype 三键，消费者从包自身取格式，不查配置表、
不硬编码采样率。44100"格式共识"配置退役，16k→44.1k→16k 双重重采样退役。各源发原生
采样率，消费端按需重采样一次。
