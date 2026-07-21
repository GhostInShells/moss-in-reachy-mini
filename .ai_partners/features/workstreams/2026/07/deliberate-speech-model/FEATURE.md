---
created: 2026-07-21
depends:
- hearing-architecture
- hearing-app-migration
- listener-main-simplify
- robot-onboard-mic-capture
description: 报废 channel=primary/ambient 的 role 设计，改为 source+deliberate 意图标记模型。 所有麦克风平等采集，PTT/常开/自由对话只改
  deliberate 标签，不做 PCM 流截断。 声纹作为终局 deliberate 判定源取代物理按钮。
milestone: null
priority: P1
status: in-progress
status_note: '步骤1-3完成: source/deliberate字段+删channel+AudioRole退役+SourceAudioTransport+gate共享+gate控制deliberate标签不再截断PCM, 18/18 listener + 82/82 hearing tests pass'
title: Deliberate Speech Model
updated: '2026-07-21'
---

# Deliberate Speech Model

> Use `moss features set-status deliberate-speech-model <status> -m "note"` to update state.

## Motivation

当前 `channel="primary"/"ambient"` 的 role 设计把三个独立概念压缩成一个枚举：

| 概念 | 当前被 role 绑定的含义 |
|---|---|
| **物理源**（声音从哪个设备来）| primary=私有麦, ambient=板载麦 |
| **说话人身份**（谁在说）| primary=佩戴者, ambient=旁人 |
| **说话意图/优先级**（这话要不要让 ghost 回应）| primary=打断+回应, ambient=只记不理 |

三个维度被压缩成一个 `role` 字段，导致：

1. **物理源和意图绑死**——无法表达"私有麦听到路人声音"（路人借麦说话）或"板载麦听到佩戴者"（佩戴者靠近机器人说话）
2. **按钮控制 PCM 截断而非语义标注**——PTT 关时 PCM 断流 ASR 停，但用户想的是"这句话不要理"而非"不要听"
3. **自由对话需要改架构**——声纹自动化后 PTT 语义从"截流"变成"标意图"，但当前 role 模型不支持这个退化为 `bool` 的自然路径
4. **多麦双收去重靠硬编码 `channel` 跳过**——佩戴者声音同时进私有麦和板载麦，出双份 SpeechTopic，现在靠"ghost 侧处理"占位

**目标判断标准**：读 listener 和 hearing nucleus 代码时，看到的是"这句话是否 deliberate"而非"这条 pipeline 是 primary 还是 ambient"。多源采集、单源采集、自由对话三种部署形态共享同一套下游逻辑，差异只在"谁写 `deliberate` 这个 bool"。

## Design Index

本文档即设计主文档——架构图、决策、实施步骤均在本文档内，不开额外 design/ 文件。

## 目标架构拓扑

```
┌─────────────────────────────────────────────────────────┐
│  Capture Layer                                          │
│                                                         │
│  audio_capture app (电脑侧音频)                          │
│    lapel_mic ──> PCM/lapel ──> Matrix Stream            │
│    macbook_vpio ──> PCM/vpio ──> Matrix Stream          │
│                                                         │
│  ghost 进程 host cell (机器人侧音频)                     │
│    reachy_body_mic ──> PCM/body ──> Matrix Stream       │
│                                                         │
│  纯采集。无 gate、无 role、无语义。                      │
│  只管"从哪个物理设备采到了什么声音"。                     │
│  PCM 流 key = audio/pcm/{source_name}                    │
└─────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────┐
│  Recognize Layer (listener)                              │
│                                                         │
│  订阅所有 audio/pcm/{source} 流                          │
│  → ASR 转写（所有来源同等对待）                          │
│  → 声纹归属（识别 who，不判断意图）                      │
│  → 发布 UtteranceTopic {                                 │
│        source: "lapel" | "vpio" | "body"  // 物理源      │
│        speaker_id: "wang" | "stranger_3"                 │
│     }                                                   │
│  → 包装 UtteranceSignal {                                │
│        utterance: UtteranceTopic                         │
│        deliberate: true | false          // ★核心字段    │
│     }                                                   │
│                                                         │
│  deliberate 判定逻辑（可插拔，写在 signal 上）：          │
│    ┌────────────┬──────────────────────────┐            │
│    │ 模式        │ deliberate=true 条件      │            │
│    ├────────────┼──────────────────────────┤            │
│    │ PTT         │ PTT_pressed              │            │
│    │ 常开        │ 恒 true                  │            │
│    │ 自由对话    │ voiceprint_match(佩戴者)  │            │
│    └────────────┴──────────────────────────┘            │
│                                                         │
│  所有模式 PCM 持续流，不做截断。                          │
│  deliberate 是信号总线路由字段，不进 TopicWindow。        │
│  deliberate=false 的 utterance 仍发 Signal，             │
│  只是 nucleus 侧不打断不回应。                           │
└─────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────┐
│  Mindflow Layer (HearingNucleus)                        │
│                                                         │
│  if signal.deliberate:                                  │
│      → barge-in（打断 ghost）                           │
│      → 实名（speaker_name）                             │
│      → ghost 生成回应                                   │
│  else:                                                  │
│      → side-buffer（旁听，不打断）                      │
│      → 匿名（"现场观众N"）                              │
│      → 随下个 deliberate utterance 合并为 context       │
│                                                         │
│  多麦同人去重：同 deliberate 窗口内相同                  │
│  speaker_id 的 utterance → 保留首个，后续丢弃。          │
└─────────────────────────────────────────────────────────┘
```

## Key Decisions

### KD-1: 用 `deliberate: bool`（在 Signal 上）替代 `channel: "primary"|"ambient"`（在 Topic 上）

**物理源和意图解耦，且路由指令不进领域契约。** `source` 字段留在 `UtteranceTopic` 上记录"从哪个设备来"（领域事实），`deliberate` 写在 `UtteranceSignal` 上记录"是否需要 ghost 回应"（信号总线路由指令）。Topic 回答"发生了什么"，Signal 回答"你该怎么做"——各归各层。

**声纹终局路径自然**：`deliberate = voiceprint_match(佩戴者) OR PTT_pressed`。声纹好了自动退化为声纹判定，没好的部署 PTT 顶上，判定逻辑是可插拔策略，listener 和 nucleus 行为不变。

**下游条件分支大幅收敛**：当前 listener 和 nucleus 里 `if role == "primary"/"ambient"` 的分支（gate 有无、stale 不同、speaker 命名不同）全部退化为 `if deliberate` 一处分支。

**deliberate 是 nucleus 的唯一消费字段**：旁听 buffer、打断决策都在 HearingNucleus 内，不进 TopicWindow 不做会话上下文。

### KD-2: PTT 控制 deliberate 标签，不截断 PCM

**PTT 关 = 所有来源的 utterance 标记 `deliberate=false`，PCM 照流，ASR 照跑。** ghost 仍能感知周围对话（作为 context），只是不打断不回应。隐私/省算力场景可以通过 listener 配置关掉非 deliberate 来源的 ASR，但这是部署级优化，不进架构常态路径。

**静音/忽略按钮保留**：常开和自由对话模式下，保留 F1/F2 或类似按键将 deliberate 强制置 false（"暂时不理我"），语义与 PTT 按钮相反但作用于同一个字段。

### KD-3: PCM 流 key 以 `source_name` 为后缀，替代 `role`

```
现状:  audio/pcm/primary    audio/pcm/ambient
终态:  audio/pcm/lapel      audio/pcm/vpio      audio/pcm/body
```

`RoleAudioTransport` 的 `AudioRole` 枚举（DEFAULT/PRIMARY/AMBIENT）退役，改为接受任意 `str` source name。`AudioRole` StrEnum 删除，`AUDIO_ROLES` 常量删除。listener 的 `run_pipeline` 不再按 `roles()` 列表推导，改为订阅所有 `audio/pcm/*` 通配或显式配置 source 列表。

### KD-4: 多麦同人去重在 listener 侧完成

**同 deliberate 窗口内、同 speaker_id、同 final text（或相似度 > 阈值）的 utterance → 保留首个，后续丢弃。** 不等到 ghost 侧。窗口 = 当前 deliberate utterance 的 ts_start 到 ts_end ± buffer（如 2s 前后容差）。

当前"不去重，ghost 侧处理"是临时占位。本 feature 落地 listener 侧去重是自然结果——source 和 speaker_id 都在 UtteranceTopic 里，去重只需要同窗口比对。

### KD-5: audio_capture 不持有 gate

**闸门（PTT/常开/静音）归 listener，不进 capture。** 这是 mic-key-retirement 的既有结论，本 feature 延续——capture 纯化为采集层，gate 只影响 deliberate 标签，不截断 PCM。capture 侧开关（选 device、切换 vpio/miniaudio）走 configstore，与 gate 无关。

### KD-6: robot-onboard-mic-capture 作为独立 feature 先行

Reachy 机体麦由 ghost 进程 host cell 发布 `audio/pcm/body` 流，见 `robot-onboard-mic-capture` feature（P1 draft）。本 feature 消费它的产出——body 流进来的 ASR 结果带 `source="body"`，deliberate 判定逻辑与 lapel/vpio 源共享。

### KD-7: 三种模式的差异只在"谁写 deliberate"

| | PTT | 常开 | 自由对话 |
|---|---|---|---|
| deliberate 来源 | PTT 按钮 | 恒 true | 声纹 |
| PTT 按钮 | 按下才标 deliberate | 不用 | 不用 |
| 忽略按钮 | 不需要（PTT 自身即声明） | F1/F2 切 deliberate | 保留一个"暂时不理"键 |
| 陌生人语音 | 永标 false | 永标 false | 永标 false |
| 适用场景 | 隐私敏感/省算力 | 演示/固定对话 | 日常闲谈 |

三种模式 listener 和 nucleus **一行都不需要改**。差异全在 deliberate 判定策略的装配层。

## 与现状的 diff

| 维度 | 现状 | 目标 | 状态 |
|---|---|---|---|
| UtteranceTopic 区分字段 | `channel: "primary"/"ambient"` | `source: str`（领域事实） | ✅ 步骤1 |
| UtteranceSignal 路由字段 | 无 | `deliberate: bool`（信号总线路由） | ✅ 步骤1 |
| PCM 流 key | `audio/pcm/{role}` | `audio/pcm/{source_name}` | ✅ 步骤2 |
| 闸门作用 | 截断 PCM 消费（软件静音） | 不改 PCM，只改 deliberate 标签 | ✅ 步骤3 |
| 多麦双收去重 | 靠 `channel` 硬编码跳过（占位） | listener 侧同 deliberate 窗口 speaker_id 去重 | ⏳ 步骤4 |
| 声纹的作用 | primary 上区分 known/anonymous | 所有源上区分，作为 deliberate 判定源之一 | ⏳ 步骤5 |
| capture 职责 | 恒只采 primary（role=""） | 恒只采 PCM，发 `audio/pcm/{source}` | ✅ 步骤2 |
| `AudioRole` 枚举 | StrEnum(DEFAULT/PRIMARY/AMBIENT) | 删除，改为任意 `str` source name | ✅ 步骤2 |
| `ListenerConfig.roles()` | 返回 `["primary", "ambient"]` | 改为 `sources: list[str]` 显式配置要订阅的源 | ✅ 步骤2 |
| `ListenerConfig.mic_mode` | `ptt / always_open` | 改为 `deliberate_mode: ptt / always_open / free_talk` | ✅ 步骤3 |
| gate 位置 | listener 内部 `MicGate`，per-role | listener 级共享 `MicGate`，所有 source 平等 | ✅ 步骤2 |
| gate 行为 | 截断 PCM 流 | 控制 deliberate 标签 | ✅ 步骤3 |
| `HearingNucleus` 行为分支 | `if topic.channel == "ambient"` | `if not signal.deliberate` | ✅ 步骤1 |
| `ArbitrationAdapter` | `_AMBIENT_CHANNEL = "ambient"` 常量 | 删除，改用 deliberate 判断 | ✅ 步骤1 |

## 实施顺序

5 步，按依赖关系排列。每步一个 commit，保持测试全绿。

### 步骤 1: UtteranceTopic 加 source + UtteranceSignal 加 deliberate，同步删 channel 分支 ✅

**状态**：done (2026-07-21)

**依赖**：无

**改动**：
- `UtteranceTopic` 加 `source: str` 字段（默认 `""` 向后兼容）
- `UtteranceSignal` 加 `deliberate: bool` 字段（默认 `True` 向后兼容）
- listener pipeline 写 `topic.source` + `signal.deliberate`，删 `channel` 写
- `HearingNucleus.add_signal` 改为读 `signal.deliberate`，删 `if topic.channel == _AMBIENT_CHANNEL` 分支
- `ArbitrationAdapter` 删 `_AMBIENT_CHANNEL` / `_AMBIENT_BUFFER_MAX` 常量，ambient side-buffer 改名为 `_nondeliberate_buffer`
- 冒烟：82/82 tests pass

### 步骤 2: AudioRole 退役 + PCM key 切 source_name ✅

**状态**：done (2026-07-21)

**依赖**：步骤 1

**实际改动**（与规划有出入，见下注）：
- `RoleAudioTransport` → `SourceAudioTransport`，参数 `role` → `source_name`；`AudioRole` StrEnum 删；`AUDIO_ROLES` 常量删
- `audio_capture/main.py` 硬编码 `source_name="mac"`，不再从 capture.yml 推导（audio_capture 恒为 Mac 本地麦）
- `ListenerConfig.ambient_channel: bool` + `roles()` → `sources: list[str]`（默认 `["mac"]`）
- listener `run_pipeline` 参数 `role` → `source`，按 `sources` 列表订阅 `audio/pcm/{source}`
- **Gate 提升为 listener 级共享**：一个 `MicGate` 实例所有 source pipeline 共同服从；不再有 "primary 才有 gate" 的特殊分支
- `stale_seconds` 统一 3.0s，不再按 source 差异化
- `listener.yml` 配置格式同步更新
- `BodyMicCapture` 流 key 已是 `audio/pcm/reachy_mini`，无需改动
- 冒烟：hearing + audio_capture + body_mic_capture 105/105 tests pass

> **与规划的出入**：
> 1. audio_capture source_name 不从 capture.yml 推导，直接硬编码 "mac"——此进程恒为 Mac 本地麦，不需要配置开关
> 2. robot-onboard-mic-capture 步骤 2 未改——它的流 key 已是 `audio/pcm/reachy_mini`，不需要动
> 3. gate 从 per-role 改为 listener 级共享——讨论结论：gate 控制的是用户意图，不是设备，天然跨 source
> 4. source 命名：`mac` / `reachy_mini`（非原计划的 `lapel` / `vpio` / `body`）

### 步骤 3: gate 语义改标 deliberate，停止截断 PCM ✅

**状态**：done (2026-07-21)

**依赖**：步骤 2

**实际改动**：
- `MicGate` 行为从"is_open 截断 PCM 消费"改为"is_open 写 deliberate 标签"——gate 关时 PCM 照流、ASR 照跑，utterance 标 `deliberate=false` 进 side-buffer
- listener 主循环删除 `await gate.wait_open()` 阻塞、`abort_event`、`gate.on_close` 回调；在 utterance 开始处快照 `gate.is_open` 传入 `pipeline.run_once(deliberate=...)`
- `pipeline.run_once` 参数 `abort_event` → `deliberate`；删除 ASR 内循环的 `gate_closed` abort 路径；`_finalize`/`_abort`/`_emit` 三处 `UtteranceSignal` 构造传 `deliberate`
- `ListenerConfig.mic_mode: Literal["ptt","always_open"]` → `deliberate_mode: Literal["ptt","always_open","free_talk"]`
- `listener.yml` 字段同步
- `gate.py` docstring 更新（API 不变）
- 冒烟：listener 侧 18/18 + hearing/ghost 侧 82/82 tests pass

### 步骤 4: 多麦同人去重

**依赖**：步骤 3

**改动**：listener pipeline 加去重逻辑——同 deliberate 窗口内同 speaker_id 的 final utterance 保留首个。窗口大小可配（默认 2s buffer）。冒烟：单源部署不受影响（窗口内只一个源）。

### 步骤 5: 自由对话模式（终局）

**依赖**：步骤 4 + 声纹效果经过验证

**改动**：`deliberate_mode=free_talk` 时，deliberate = `voiceprint_match(佩戴者)` 替代 PTT 按钮。保留忽略按钮作为 override。声纹阈值可配。

## 风险与回退

**风险**：
- **deliberate 模式切换时已有在途 utterance**：PTT 松开的瞬间，ASR 正在处理的 segment 已经标了 deliberate=true，松键后 utterance 仍未 final。处理：`deliberate` 在 signal 级别取**utterance 开始时**的 gate 状态快照，不随中间状态变化
- **source_name 变化时 listener 订阅跟不上**：listener 启动时收集 source 列表，运行时 source 离线/上线需动态适配。首版不做动态：source 列表改配置需重启 listener
- **robot-onboard-mic-capture 延迟**：Reachy 机体麦未上线前，多源去重无法真机验证。本 feature 可在单源部署（只 lapel 或只 vpio）先行落地，去重步骤等 body 源上线后再测

**回退**：分 commit 每步可独立 revert。步骤 1 删除 channel 相关代码最多，回退需恢复 UtteranceTopic.channel、HearingNucleus 的 _AMBIENT_CHANNEL 分支、ArbitrationAdapter 常量、ListenerConfig.ambient_channel 等。

## 对其他 Feature 的具体影响

本节是**给其他 feature 实施者看的**。如果你拿到下面某个 feature 要落地，这一节告诉你具体要改什么。

### robot-onboard-mic-capture（P1 draft）

**FEATURE.md 顶部已加跨 feature 引用**，实施者拿到后会看到必须按 deliberate 模型施工。

具体变化：
- `RoleAudioTransport(role=AudioRole.AMBIENT)` → `RoleAudioTransport(source_name="body")`
- 流 key `audio/pcm/ambient` → `audio/pcm/body`
- 接线图的 `AudioRole.AMBIENT` 标注 → 标注 `source="body", deliberate=false`
- 不再依赖 `AudioRole` 枚举（本 feature 步骤 2 删除）

### mic-key-retirement（P1 in-progress）

本 feature 延续它的结论（闸门归 listener、capture 纯采集），进一步将闸门语义从"截断 PCM"改为"标 deliberate 标签"。mic-key-retirement 落地后，本 feature 步骤 3 在此基础上改 gate 行为。

### hearing-architecture（P0 in-progress）

本 feature 替换它的一个核心设计假设（`channel="primary"/"ambient"`）。hearing-architecture 的 `ambient_channel`、`AudioRole.AMBIENT`、`_AMBIENT_CHANNEL` 常量、listener 的 `roles()` 推导逻辑，在本 feature 步骤 1-2 全部删除。hearing-architecture 的 FEATURE.md 中 "T2 双通道" 相关描述将随本 feature 过时。

### listener-main-simplify（P1 done）

它的"问题 4: role 字符串驱动过多条件分支"在本 feature 中被根治——不是减少分支，而是让分支消失（`deliberate` 只一个 bool 一处分支）。本 feature 落地后它的问题 4 自然清算。

## 跨 Feature 上下文传递约定

本次讨论发现的一个结构性风险：**多个 feature 修改同一段代码时，较晚实施的 feature 可能因为缺少早先 feature 的上下文而用旧模型施工。** 针对此风险，约定以下规则：

1. **存在架构替代关系的 feature，在被替代方 FEATURE.md 顶部加醒目的跨 feature 引用块**，格式为 `> **!! 架构上下文 —— 实施前必读 !!**`，写明替代方 feature 名称、关键差异、需要改的具体代码位置
2. **替代方 feature 的本文档 §"对其他 Feature 的具体影响"节**，为每个受影响 feature 列出具体变化清单，让替代方的上下文也能还原到被替代方
3. **跨 feature 引用不依赖记忆、不依赖会话上下文**——任何 AI 实例拿到单个 feature 的 FEATURE.md，通过引用块 + depends 字段就能重建完整上下文

## 关联 Feature

- **hearing-architecture**（P0 in-progress）——本 feature 是它的后续，接在阶段5 收尾之后
- **hearing-app-migration**（P1 completed）——目录重构前置条件，已落地
- **listener-main-simplify**（P1 done）——main 简化后装配更清晰，本 feature 受益
- **mic-key-retirement**（P1 in-progress）——闸门移入 listener 的前置结论，本 feature 延续
- **robot-onboard-mic-capture**（P1 draft）——机体麦 source 上线是本 feature 多源去重的前置。**本 feature 已为其 FEATURE.md 顶部添加架构上下文引用块**