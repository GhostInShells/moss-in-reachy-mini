---
title: Speaker Identity Fusion
status: draft
priority: P1
created: 2026-06-19
updated: 2026-06-22
depends:
- conversational-person-acquaintance
- spatial-listening
milestone:
description: >-
  在空间听觉和现场人物模型之上增加声纹与匿名说话人聚类，为语音生成可解释的 speaker_id，并在高置信度时关联情境人物。
---

# Speaker Identity Fusion

## 目标

让 Lynn 把一段语音关联到现场人物，从而可靠处理：

- "你好，我叫张伟"是谁说的
- 第三方介绍时介绍者与被介绍者分别是谁
- 多人轮流发言时保持各自上下文
- 同一人再次开口时延续前面的称呼和话题
- 用户纠正身份后把后续语音归到正确的人

目标**不是**让单一声纹模型承担全部身份真相，而是融合多个弱证据：

```text
声音是否像已登记者
  + 声音来自哪个方向
  + 该方向当前有哪些视觉人物
  + 当前对话和引荐上下文
  = 可解释的 speaker identity hypothesis
```

## 为什么现在做

当前 Listener 把所有 ASR 结果发布为 `speaker_id="human"`、`speaker_name="User"`（`listener/main.py:294`）。单人对话够用，但 Show、展会、多人交流会丢失最关键信息：刚才是谁说的。

## 多人场景：本 feature 的关键价值（正式决策）

`spatial-listening` 的 DoA 在**同方向多人**时只能输出 `ambiguous`，无法区分谁在说话（4 麦线阵角分辨率上限）。**本 feature 的声纹是同方向多人唯一自动解**：

- 同方向两个已登记声纹 → 声纹能分开，DoA 不能。
- 同方向两个未登记陌生人 → 匿名 speaker cluster 仍能区分"这是同一个说话者 / 不同说话者"，维持各自上下文。

因此：

1. **Phase 0 声纹评测与本 feature 的依赖并行**：不必等 `spatial-listening` 全部完成。`spatial-listening` Phase 0/1 测 DoA 的同时，本 feature Phase 0 在 Mac 上测声纹模型延迟/内存/区分度，两者都产出测量报告。
2. 声纹低分、多人重叠、空间冲突 → 输出 `unknown`，不挑最高分强认。
3. 重叠语音完整源分离不在 MVP；多人同时说话只给一个 active speaker（与 spatial 一致）。

## Scope

区分三个概念：

| 能力 | 回答 | 输出 |
|------|------|------|
| 说话人分离 diarization | 哪些片段属同一人 | `cluster:<encounter>:<id>` |
| 声纹识别 identification | 这段声音是否属已登记者 | `person:<id>` + score |
| 声源定位 DOA | 声音从哪来 | angle + speech activity（spatial-listening 产出） |

说话人分离≠姓名；DOA≠身份；声纹识别不能可靠处理重叠或极短片段。

## Delivery Strategy

**Lite first, WiFi second**：

```text
Reachy Mini Lite / USB
  -> 本机直接访问 ReSpeaker、摄像头、音频
  -> 复用 Spatial Listening 的 DoA + visual track
  -> 增加声纹与匿名 speaker cluster
  -> 固化与硬件无关的 SpeakerIdentityService
  -> WiFi 阶段复用 Spatial Listening 的远程空间元数据
```

Lite 优先的理由：

1. Spatial Listening 可在 ReSpeaker USB 直连下先完成空间证据验证。
2. 不需先改 Reachy daemon 或设计跨网络 DoA 协议。
3. 音频/DoA/视觉/utterance 同一台机器时钟，易对齐。
4. 先测清声纹模型、阈值、融合价值，再复用 WiFi 空间输入。
5. Lite 和 WiFi 共享核心身份服务，后续主要替换输入适配器。

## Design Index

- `design/README.md` — 文档索引与 spec 状态
- `design/integration-contracts.md` — 与 Spatial Listening / Encounter Identity / Listener 的集成契约
- 音频采集 App：`.moss_ws/apps/sensors/audio_capture/main.py`
- ASR Listener：`.moss_ws/apps/sensors/listener/main.py`
- Reachy WebRTC 音频：`src/moss_in_reachy_mini/audio/robot_audio_capture.py`
- Reachy SDK DoA：`reachy_mini/media/audio_doa.py`
- 空间听觉与当前说话者 track：`spatial-listening` feature
- 旧异步 ASR 缓冲：`src/framework/listener/async_volcengine_bm.py`
- 视觉人物 track：`src/framework/vision/perceiver.py`
- 现场情境身份：`conversational-person-acquaintance` feature
- 强身份人脸录入：`face-enrollment-state` feature

## Feasibility Findings

### 1. DoA 与视觉 track 由 Spatial Listening 提供

`mini.media.get_DoA() -> (angle_radians, speech_detected) | None`。SDK 注释：16 kHz 2 channel，DoA 来自 ReSpeaker，固件 2.1.0+。

DoA 采样/稳定化/视觉关联/`active_speaker_track_id` 由 `spatial-listening` 统一实现。本 feature 不再直接轮询 `get_DoA()`、做坐标标定或控制头部。

WiFi 链路当前只拉 WebRTC 音频，没发布 DoA；网络客户端 `get_DoA()` 仍访问运行客户端机器本地 ReSpeaker USB，未必读到机器人端 DoA。Spatial Listening 负责验证两种部署（Lite USB 直读 / WiFi 机器人端采集并发布）。

### 2. Mac：可跑声纹模型，不应依赖内置麦克风做 DOA

Mac 能：从本地麦克风采集、Apple Silicon 跑声纹 embedding、对每个 utterance 异步比对。但 `MiniAudioCaptureSource` 只把默认输入当普通 PCM，无麦克风几何/系统级 DOA。不同 Mac 型号阵列与处理不一致，不能把"Mac 自带阵列定位"作为跨设备基础。

因此：Mac 适合声纹推理与状态融合；Reachy Mini 提供 DOA；用 Mac 本地麦克风时自动退化为"声纹 + 视觉/对话"，无空间证据。

### 3. 火山 ASR：可做说话人分离，但分离结果不是姓名

火山大模型语音识别支持自动说话人分离（`enable_speaker_info`）。适合长音频多人轮流的 Speaker 1/2/3 切分、同场对话匿名 cluster 一致、为"cluster 对应谁"提供依据。不能单独解决：Speaker 1 的真实姓名、对应哪张脸、短句实时跨 utterance 稳定聚类的现场延迟。

当前 `VolcengineASR` 只返回 `ASRResult(text, is_final)`，没解析 speaker 信息。需扩展协议模型和 Listener 数据流。

### 4. 火山声纹：能力存在，不是当前 ASR 的附加字段

火山 RTC 已提供声纹注册/识别/降噪/智能体传声纹 ID。官方文档：实时智能体声纹识别面向少量已注册目标，部分接口限 1~3 个声纹 ID，持续优化。与当前 PCM→豆包流式 ASR WebSocket 不是同一接口面。接入两种可能：迁移/增加火山 RTC 链路让云端同时做 ASR+声纹；或继续现有 ASR，在 Mac 本地/独立服务做声纹 embedding 比对。第二种更符合当前架构，易控数据/延迟/provider 替换。

### 5. 本地声纹识别：技术可行

SpeechBrain ECAPA-TDNN、WeSpeaker 等可从单声道语音生成 speaker embedding，余弦相似度做验证/小规模识别。Listener 已有每个 utterance 的完整 PCM 流，但新实现没保存 final utterance buffer。恢复独立 utterance buffer 后：

```text
PCM utterance -> VAD/质量过滤 -> speaker embedding -> 与已登记声纹比对 -> candidate + score
```

主要挑战不是"能不能跑"：展会噪声/混响/远场/机器人自身 TTS、语音过短、多人重叠、登记音频与现场麦克风域不一致、阈值校准与误认成本。

## Current Foundations

### 已具备

| 基础 | 当前状态 | 可复用价值 |
|------|---------|-----------|
| Reachy WebRTC 音频 | 16 kHz stereo → mono | 供 ASR 和声纹共同消费 |
| 本地 Mac 输入 | miniaudio fallback | 无机器人时仍可声纹实验 |
| AudioTransport | 一采集源多消费者 | 增声纹消费者不重复占麦 |
| TTS Gate | Lynn 播放时中止/阻止 ASR | 减少把机器人自己识成人 |
| Utterance ID | 每次 ASR 建唯一 ID（`listener/main.py:234`） | 关联文本/音频/DOA/声纹 |
| SpeechTopic | 已有 `speaker_id`/`speaker_name` 字段 | 下游协议不需重发明 |
| FaceTracker/Perception | 现场视觉 track 与位置 | DOA 与画面人物关联 |
| Encounter identity | 已规划人物假设与证据模型 | 声纹作新增证据来源 |

### 当前缺口

1. `robot_audio_capture.py` stereo 直接取左声道转 mono，原始空间音频信息丢弃。
2. Listener 没保存每个 final utterance 的完整音频 buffer。
3. ASRResult 不含字词时间戳或 speaker cluster。
4. Spatial Listening 尚未实现，无按 utterance 消费的空间观测和 active speaker track。
5. 没有 VoiceprintProfile、注册流程、embedding repository、匹配服务。
6. 没有声纹质量检测、阈值校准、unknown/reject 策略。
7. 本 feature 依赖的 Spatial Listening 坐标标定和 `ambiguous` 语义尚未落地。
8. `speaker_name` 当前必须在发布 SpeechTopic 前同步决定；声纹异步推理可能晚于 ASR final。

## Key Decisions

### 1. 分层增强，声纹不是唯一身份来源

证据优先级：

```text
本人/用户明确确认
  > 高质量声纹匹配 + DOA/视觉一致
  > 高质量声纹匹配
  > DOA 唯一对应视觉 track
  > speaker cluster 连续性
  > 对话语境推断
```

声纹低分、多人重叠、空间冲突 → 输出 unknown，不挑最高分强认。

### 2. speaker_id 与 speaker_name 不同置信度门槛

```text
speaker_id:
  unknown
  cluster:<encounter_id>:<cluster_id>
  person:<person_id>

speaker_name:
  ""
  "陈老师"
```

- 匿名 cluster 稳定后即可写 `speaker_id`
- 只有情境人物已确认且证据足够才写 `speaker_name`
- 声纹模型内部 profile ID 不直接暴露给 Ghost

### 3. 声纹登记与强人脸录入分开

声纹是生物特征，需明确同意。流程：用户明确要求"记住我的声音"或活动方授权 → 采集多段自然语音（不从背景对话静默提取）→ 保存 embedding/质量指标/授权元数据 → 支持查看/重录/删除。现场听到新声音可形成匿名 cluster，**不得**自动保存长期声纹。

### 4. 保留 mono ASR 路径，消费空间听觉元数据

ASR 和声纹通常用 16 kHz mono，不改识别输入。Spatial Listening 提供与音频同时间轴观测（`AudioDirectionSample`）。本 feature 按 utterance ID 消费已聚合的 `SpatialAudioObservation` 和 active speaker track，不重复实现 DoA 平滑。

### 5. 声纹推理放独立 Service，不耦合 ASR Provider

```text
SpeakerEmbeddingBackend
  embed(audio, sample_rate) -> embedding

VoiceprintRepository
  enroll / remove / list / match

SpeakerIdentityService
  identify(utterance, doa_summary, visual_snapshot, encounter) -> SpeakerAttribution
```

可替换：本地 SpeechBrain/WeSpeaker、火山声纹、未来其他云端。Listener 只组织 utterance 和发布结果，不依赖具体模型。

### 6. 支持异步身份修正

实时体验优先：

1. ASR final 先发 `speaker_id=unknown`
2. 声纹和融合服务几百毫秒后完成
3. 发 `SpeakerIdentityResolved` 事件，关联原 utterance ID
4. Conversation/encounter 状态更新为真实 speaker

若本地推理够快，也可设很短身份等待预算再发最终 SpeechTopic。不为等声纹让每句对话明显卡顿。

### 7. 核心服务与音频来源解耦

Lite/WiFi 差异限制在输入适配层：

```text
AudioSpatialSource
  get_audio_stream() / get_direction_samples() / clock_domain()

LiteAudioSpatialSource  -> 本地 miniaudio / ReSpeaker USB / get_DoA()
WifiAudioSpatialSource -> WebRTC PCM / 机器人端远程 DoA Topic
```

两版共用：UtteranceBuffer / SpeakerEmbeddingBackend / VoiceprintRepository / SpeakerIdentityService / 对 Spatial Listening 输出的消费协议 / SpeechTopic + SpeakerIdentityResolved 输出协议。

### 8. 作为 Encounter Identity 的证据插件

依赖 `conversational-person-acquaintance` 先提供 PersonCard、EncounterBinding、IdentityEvidence 接口。Speaker Identity 只新增：voiceprint match evidence / anonymous speaker cluster evidence / spatial speaker track evidence。不拥有第二套人物库，不直接确认姓名。单向插件关系避免互相依赖。

## Proposed Data Model

```text
UtteranceAudio
  utterance_id / started_at / ended_at
  samples / sample_rate / duration / snr / speech_ratio

VoiceprintProfile
  voiceprint_id / person_id / display_name
  embeddings[] / sample_count / enrollment_device / quality_metrics
  consent_at / created_at / updated_at

SpeakerCandidate
  person_id / voice_score / doa_track_score / visual_score / context_score
  combined_confidence

SpeakerAttribution
  utterance_id / speaker_id / speaker_name / cluster_id
  confidence / evidence[] / resolved_at
  status: unknown | probable | confirmed
```

## Proposed Architecture

```text
Reachy / Mac microphone
  │
  ▼
AudioCapture + AudioTransport
  ├──────────────▶ ASR ──────────────▶ text
  ├──────────────▶ UtteranceBuffer ──▶ voice embedding
  └──────────────▶ DoA samples
                                      │
Perceiver ─────────▶ visual tracks ───┤
EncounterIdentity ─▶ person bindings ─┤
                                      ▼
                           SpeakerIdentityService
                                      │
                         SpeakerAttribution result
                                      │
                    ┌─────────────────┴─────────────────┐
                    ▼                                   ▼
              SpeechTopic                      Encounter evidence
       speaker_id / speaker_name          "这句话是谁说的"
```

## Fusion Strategy

### Voice score

- 只对有效语音时长足够、SNR 合格的 utterance 识别
- 与每人多份 enrollment embedding 比对
- 用 reject threshold，不强制 top-1

### Spatial track evidence

`spatial-listening` 输出 `active_speaker_track_id`、alignment confidence、`ambiguous`。本 feature 作一项证据与声纹、cluster continuity、EncounterBinding 融合。空间层 `ambiguous` 时，身份层**不得**自行用原始角度强选。

### Cluster continuity

未登记的人在当前 encounter 内获匿名 cluster。后续通过"我是 Alice"或用户确认后，把 cluster 关联到 PersonCard，不立即生成长期 VoiceprintProfile。

### 同方向多人（本 feature 关键场景）

- DoA `ambiguous` + 多个 visual track 同方向：
  - 已登记声纹 → 用声纹分开，各自 `person:<id>`
  - 未登记 → 用匿名 cluster 维持"同一/不同说话者"，各自 `cluster:...`
  - 声纹也分不开（重叠/过短）→ `unknown`，不强认

## Delivery Phases

### Phase 0：复用 Spatial Listening 的 Lite 基线 + 声纹评测（与 spatial Phase 0/1 并行）

- 复用 `spatial-listening` 对 ReSpeaker/DoA/视觉 track/坐标标定的验证结果
- 确认 utterance 可消费 `SpatialAudioObservation` 和 `active_speaker_track_id`
- 保存若干真实展会环境 utterance
- 在 Mac 评测本地声纹模型（SpeechBrain/WeSpeaker）延迟、内存、区分度
- 验证火山 ASR 当前套餐/接口是否返回 speaker info

输出：测量报告 + 阈值建议，不进产品代码。

### Phase 1：Lite 匿名说话人聚类

- Listener 保存 utterance buffer
- 消费 Spatial Listening 发布的 speaker track 和置信度
- 建 SpeakerAttribution 和异步 resolved 事件
- DOA 与视觉 track 基础关联
- 未知人物用 encounter 内匿名 speaker cluster

不登记长期声纹；重点是匿名 cluster 与空间 track 在当前 encounter 内关联。

### Phase 2：Lite 本地声纹闭环

- 声纹录入/验证/删除流程
- 可替换 SpeakerEmbeddingBackend
- 保存多个高质量 embedding
- 输出 `person:<id>` 候选和置信度
- 与 DOA、视觉 track、情境身份融合
- Lite 场景 `speaker_id`/`speaker_name` 端到端验证
- **同方向多人声纹消歧**作为重点验收项

### Phase 3：WiFi 版输入适配

- 机器人端读 ReSpeaker DoA
- 带时间戳的远程 DoA Topic 或辅助数据通道
- WebRTC PCM 与远程 DoA 对齐
- 实现 `WifiAudioSpatialSource`
- 复用 Lite 已验证的声纹和融合服务
- 测网络抖动、时钟偏差、断线降级

WiFi 无 DoA 时自动退化为"声纹 + 视觉/对话"，不影响基础 ASR。

### Phase 4：火山 speaker diarization / voiceprint provider

- 扩展 Volc ASR response 解析 speaker cluster
- 评估火山 RTC 声纹接口能否独立接入当前 PCM 架构
- 实现 VolcVoiceprintBackend
- 对比本地和云端在延迟/成本/噪声/隐私上的表现

### Phase 5：多人复杂场景

- 重叠语音检测
- 更稳定的跨 utterance diarization
- 头部运动坐标补偿
- 多人接近同一方向的视听融合
- 声纹/脸/姓名冲突时的主动确认

## MVP Recommendation

Lite 第一版：

```text
Reachy DoA
  + 当前视觉 track
  + 本地小规模声纹识别
  + EncounterIdentityService
```

理由：不需替换当前 ASR；可直接用现有 AudioTransport 和 PCM；ReSpeaker USB 和 DoA 本机直读；无 WiFi 时钟同步和远程元数据问题；可在 Mac 推理；provider 边界清楚；即使无声纹，DOA + 视觉也能工作；后续 WiFi 版只需加输入适配器。

火山自动说话人分离适合作后续增强，不建议把第一版绑定到 RTC 智能体接口迁移。

## Lite MVP Exit Criteria

进入 WiFi 适配前需满足：

1. ReSpeaker DoA 连续读取稳定，不影响本地音频采集。
2. 单人左/中/右说话时，方向稳定映射到正确 visual track。
3. 两人分居不同方向轮流说话时，DOA 显著提高说话者关联准确率。
4. 至少两位明确授权测试者完成声纹录入和删除。
5. 安静近场、远场、背景噪声三种条件均有声纹评测结果。
6. 低质量语音能拒识为 unknown，不强制选已登记者。
7. 身份推理不让 ASR 到回复的可感知延迟明显恶化。
8. **同方向两人均登记声纹**时，声纹能正确区分（DoA 不能区分的场景）。
9. Lite 核心代码不直接依赖具体硬件类，WiFi 版可通过 adapter 接入。

## Acceptance Scenarios

1. Lite 模式下，只有 Alice 在画面左侧说话，DOA 指左，声纹匹配 Alice，SpeechTopic 输出 `person:<alice_id>` 和 `Alice`。
2. Alice 和 Bob 同时在画面中，Bob 开口，声纹和 DOA 都指向 Bob，系统把 utterance 关联到 Bob。
3. 未登记新客人连续说多句，系统用匿名 cluster 保持"同一说话者"，不猜姓名。
4. 声纹像 Alice、DOA 却明确指向 Bob 时，系统输出 unknown/probable 并请求确认，不直接认人。
5. 一段语音过短或噪声太大，ASR 文本仍可发布，但 speaker identity 保持 unknown。
6. 使用 Mac 本地麦克风时无 DOA，声纹高置信度仍可识别已登记者；低置信度正常退化。
7. 用户删除声纹后，后续语音只能形成匿名 cluster，不能再以该声纹自动识别。
8. **同方向两人均登记声纹**，DOA `ambiguous`，声纹仍能正确区分说话者。
9. 切换到 WiFi 输入后，核心 SpeakerIdentityService 无需改变；远程 DoA 暂不可用时正常退化。

## Privacy and Safety

- 声纹是生物特征，录入必须明确告知并获得同意。
- 默认保存 embedding，不保存长期原始录音；调试录音有独立开关和保留期限。
- 提供查看/删除/重录声纹能力。
- 活动临时 cluster 不自动升级为长期声纹。
- 不用声音推断年龄、性别、健康、情绪障碍等敏感属性。
- speaker identity 只用于对话连续性，不用于鉴权、支付、安全门禁。

## External References

- Reachy Mini 官方仓库（ReSpeaker XVF3800 四麦阵列）：`https://github.com/pollen-robotics/reachy_mini`
- Reachy Mini SDK：`AudioDoA.get_DoA()`，返回 angle + speech activity
- 火山引擎大模型语音识别（自动说话人分离）：`https://www.volcengine.com/docs/6561/1354871`
- 火山引擎声纹注册：`https://www.volcengine.com/docs/6348/1804905`
- 火山引擎实时智能体声纹识别：`https://www.volcengine.com/docs/6348/1807450`
- SpeechBrain speaker recognition：`https://github.com/speechbrain/speechbrain`
- WeSpeaker：`https://github.com/wenet-e2e/wespeaker`

## Implementation Notes

- 当前 Reachy 音频 SDK 输出 stereo，项目立即取 `raw[:, 0]` 转 mono；是否保留双通道以声纹/定位实验结果决定。DoA 已由 ReSpeaker firmware 提供时，不必自行从 stereo 估方向。
- Lite 阶段优先从本地 Reachy SDK / ReSpeaker 读 DoA，不先改 WiFi daemon。
- `get_DoA()` 在当前 SDK 通过本地 USB 访问 ReSpeaker。WiFi 模式应让机器人端采集并发布，不假设 Mac 客户端能直接读机器人 USB。
- 当前 Listener 的 `_audio_generator()`（`listener/main.py` 附近）流式发送后不留副本。在 Transport 增独立消费者，或在 utterance 生命周期同步积累，不让声纹逻辑阻塞 ASR generator。
- 声纹 backend 模型较大，首次加载和推理需独立 benchmark，避免每次 utterance 重新加载。
- TTS Gate 已减少自识别，但 enrollment 和识别仍应记录机器人正在播放/音乐正在播放等质量状态。
- `SpeechTopic` 在依赖包中定义，已有 speaker 字段；异步 resolve 需新增关联 utterance ID 的 Topic/Event，不事后修改已发布对象。
- 本 feature 向 `conversational-person-acquaintance` 提供 evidence，不直接创建或确认 PersonCard。