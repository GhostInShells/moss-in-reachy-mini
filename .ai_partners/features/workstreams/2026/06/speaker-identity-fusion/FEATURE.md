---
title: Speaker Identity Fusion
status: draft
priority: P1
created: 2026-06-19
updated: 2026-06-19
depends:
- conversational-person-acquaintance
- spatial-listening
milestone:
description: >-
  在空间听觉和现场人物模型之上增加声纹与匿名说话人聚类，为语音生成可解释的 speaker_id，并在高置信度时关联情境人物。
---

# Speaker Identity Fusion

## Motivation

当前 Listener 把所有 ASR 结果都发布为：

```text
speaker_id = "human"
speaker_name = "User"
```

这在单人对话中足够，但在 Show、展会和多人交流中会丢失最关键的信息：刚才是谁说的。

如果 Lynn 能把一段语音关联到现场人物，就能更可靠地处理：

- “你好，我叫张伟”是谁说的
- 第三方介绍时，介绍者和被介绍者分别是谁
- 多人轮流发言时保持各自的上下文
- 同一个人再次开口时延续前面的称呼和话题
- 用户纠正身份后，把后续语音归到正确的人

本 feature 的目标不是让单一声纹模型承担全部身份真相，而是融合多个弱证据：

```text
声音是否像已登记者
  + 声音来自哪个方向
  + 该方向当前有哪些视觉人物
  + 当前对话和引荐上下文
  = 可解释的 speaker identity hypothesis
```

## Scope Boundary

本 feature 需要区分三个概念：

| 能力 | 回答的问题 | 输出 |
|------|-----------|------|
| 说话人分离 / diarization | 哪些语音片段属于同一个人 | `speaker_cluster_1` |
| 声纹识别 / identification | 这段声音是否属于已登记的人 | `person_id` + score |
| 声源定位 / DOA | 声音从哪个方向传来 | angle + speech activity |

说话人分离不等于知道姓名；DOA 不等于知道身份；声纹识别也不能可靠处理重叠语音或极短片段。

## Delivery Strategy

采用 **Lite first, WiFi second**：

```text
Reachy Mini Lite / USB
  -> 本机直接访问 ReSpeaker、摄像头和音频
  -> 复用 Spatial Listening 的 DoA + visual track
  -> 增加声纹与匿名 speaker cluster
  -> 固化与硬件无关的 SpeakerIdentityService
  -> WiFi 阶段复用 Spatial Listening 的远程空间元数据
```

选择 Lite 版优先的原因：

1. Spatial Listening 可在 ReSpeaker USB 直连条件下先完成空间证据验证。
2. 不需要先修改 Reachy daemon 或设计跨网络 DoA 协议。
3. 音频、DoA、视觉和 utterance 使用同一台机器的时钟，更容易做时间对齐。
4. 可以先测清声纹模型、阈值和身份融合价值，再复用 WiFi 空间输入。
5. Lite 和 WiFi 共享核心身份服务，后续主要替换输入适配器，而不是重写识别逻辑。

## Design Index

- Design entry: `design/README.md`
- Integration contracts: `design/integration-contracts.md`
- 音频采集 App：`.moss_ws/apps/sensors/audio_capture/main.py`
- ASR Listener：`.moss_ws/apps/sensors/listener/main.py`
- Reachy WebRTC 音频：`src/moss_in_reachy_mini/audio/robot_audio_capture.py`
- Reachy SDK DoA：当前环境 `reachy_mini/media/audio_doa.py`
- 空间听觉与当前说话者 track：`spatial-listening` feature
- 旧异步 ASR 缓冲能力：`src/framework/listener/async_volcengine_bm.py`
- 视觉人物 track：`src/framework/vision/perceiver.py`
- 现场情境身份：`conversational-person-acquaintance` feature
- 强身份人脸录入：`face-enrollment-state` feature

## Feasibility Findings

### 1. DoA 与视觉 track 由 Spatial Listening 提供

Reachy Mini 使用 ReSpeaker XVF3800 四麦阵列，SDK 提供：

```python
mini.media.get_DoA() -> tuple[angle_radians, speech_detected] | None
```

SDK 注释说明：

- 音频输入为 16 kHz、2 channel
- DoA 来源是 ReSpeaker
- 返回角度和 speech activity
- 麦克风固件需要 2.1.0+

DoA 采样、稳定化、视觉关联和 `active_speaker_track_id` 由 `spatial-listening` 统一实现。本 feature 不再直接轮询 `get_DoA()`、做坐标标定或控制头部。

但当前项目的 WiFi 音频链路只拉取 WebRTC 音频，并没有发布 DoA。更重要的是，网络客户端的 `get_DoA()` 仍然尝试访问运行客户端机器本地的 ReSpeaker USB；如果 SDK 运行在 Mac、麦克风阵列实际在机器人端，这个调用未必能读到机器人端 DoA。

Spatial Listening 负责验证两种部署：

1. **Lite 优先**：运行主机直接通过 USB 读取 ReSpeaker DoA
2. **WiFi 后续**：机器人端读取 DoA，经 daemon / Topic / WebRTC 辅助通道传到 Mac

### 2. Mac：可以运行声纹模型，但不应依赖内置麦克风做 DOA

Mac 能够：

- 从本地麦克风采集单声道或系统处理后的音频
- 在 Apple Silicon 上运行声纹 embedding 模型
- 对每个完成的 utterance 做异步身份比对

但当前 `MiniAudioCaptureSource` 只把默认输入当普通 PCM 源使用，没有获得麦克风几何信息，也没有系统级 DOA 数据。不同 Mac 型号的麦克风阵列和系统处理行为不一致，不能把“Mac 自带阵列声源定位”作为跨设备设计基础。

因此：

- Mac 适合做声纹推理和状态融合
- Reachy Mini 适合提供 DOA
- 使用 Mac 本地麦克风时，系统应自动退化为“声纹 + 视觉/对话”，没有空间证据

### 3. 火山引擎 ASR：可做说话人分离，但分离结果不是姓名

火山大模型语音识别官方能力包含自动说话人分离，部分录音文件接口通过 `enable_speaker_info` 开启说话人聚类。

它适合：

- 长音频或多人轮流发言的 Speaker 1/2/3 切分
- 让同一场对话里的匿名 speaker cluster 保持一致
- 为后续“cluster 对应哪位人物”提供依据

它不能单独解决：

- Speaker 1 的真实姓名
- Speaker 1 对应画面里的哪张脸
- 短句实时返回时跨 utterance 的稳定聚类是否满足现场延迟

当前项目使用的 `ghoshell_moss.host.speech.VolcengineASR` 只返回 `ASRResult(text, is_final)`，没有解析 speaker 信息。即使服务端支持，也需要扩展协议模型和 Listener 数据流。

### 4. 火山引擎声纹：能力存在，但不能直接视为当前 ASR 的附加字段

火山引擎实时音视频产品已提供：

- 注册声纹并获得 voiceprint ID
- 声纹识别
- 声纹降噪
- 在智能体配置中传入已注册声纹 ID

官方文档显示，当前实时智能体声纹识别面向少量已注册目标，部分接口限制传入 1～3 个声纹 ID，并且处于持续优化阶段。

这与当前项目的原始 PCM -> 豆包流式 ASR WebSocket 链路不是同一个接口面。接入有两种可能：

1. 迁移或增加火山 RTC / 硬件智能体链路，让云端同时做 ASR 和声纹识别
2. 继续现有 ASR，在 Mac 本地或独立服务中做声纹 embedding 和比对

第一种云端集成更深；第二种更符合当前架构，也更容易控制数据、延迟和 provider 替换。

### 5. 本地声纹识别：技术上可行

SpeechBrain ECAPA-TDNN、WeSpeaker 等成熟开源工具可以从单声道语音生成 speaker embedding，并通过余弦相似度完成验证或小规模识别。

当前 Listener 已经拥有每个 utterance 的完整 PCM 流，只是新实现没有保存 final utterance buffer。恢复独立的 utterance buffer 后，可以：

```text
PCM utterance
  -> VAD / 质量过滤
  -> speaker embedding
  -> 与已登记声纹比对
  -> speaker candidate + score
```

主要挑战不是“能不能跑”，而是：

- 展会噪声、混响、远场和机器人自身 TTS
- 语音过短
- 多人重叠说话
- 登记音频与现场麦克风域不一致
- 阈值校准和误认成本

## Current Foundations

### 已经具备

| 基础 | 当前状态 | 可复用价值 |
|------|---------|-----------|
| Reachy WebRTC 音频 | 16 kHz stereo 拉取后转换为 mono | 可供 ASR 和声纹模型共同消费 |
| 本地 Mac 输入 | miniaudio fallback | 无机器人时仍可进行声纹实验 |
| AudioTransport | 支持一个采集源、多消费者 | 可增加声纹消费者而不重复占用麦克风 |
| TTS Gate | Lynn 播放语音时中止或阻止 ASR | 减少把机器人自己识别成人 |
| Utterance ID | 每次 ASR 已创建唯一 ID | 可关联文本、音频、DOA 和声纹结果 |
| SpeechTopic | 已有 `speaker_id` / `speaker_name` 字段 | 下游协议不需要重新发明 |
| FaceTracker / Perception | 现场有视觉 track 和位置 | 可把 DOA 与画面人物关联 |
| Encounter identity | 已规划人物假设和证据模型 | 声纹只需作为新增证据来源 |

### 当前缺口

1. `robot_audio_capture.py` 把 stereo 直接取左声道并发布 mono，原始空间音频信息被丢弃。
2. Listener 没有保存每个 final utterance 对应的完整音频 buffer。
3. Listener 输出的 ASRResult 不包含字词时间戳或 speaker cluster。
4. Spatial Listening 尚未实现，因此当前没有可按 utterance 消费的空间观测和 active speaker track。
5. 没有 VoiceprintProfile、注册流程、embedding repository 和匹配服务。
6. 没有声纹质量检测、阈值校准、unknown/reject 策略。
7. 本 feature 依赖的 Spatial Listening 坐标标定和 ambiguous 语义尚未落地。
8. `speaker_name` 当前必须在发布 SpeechTopic 前同步决定；声纹异步推理可能晚于 ASR final。

## Key Decisions

### 1. 采用“分层增强”，不把声纹作为唯一身份来源

推荐证据优先级：

```text
本人/用户明确确认
  > 高质量声纹匹配 + DOA/视觉一致
  > 高质量声纹匹配
  > DOA 唯一对应视觉 track
  > speaker cluster 连续性
  > 对话语境推断
```

声纹低分、多人重叠或空间冲突时，输出 unknown，而不是挑最高分强认。

### 2. speaker_id 与 speaker_name 使用不同置信度门槛

建议语义：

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
- 只有情境人物已确认且证据足够时才写 `speaker_name`
- 声纹模型内部 profile ID 不直接暴露给 Ghost

### 3. 声纹登记与强人脸录入分开

声纹属于生物特征，同样需要明确同意。建议建立专门流程：

- 用户明确要求“记住我的声音”或活动方完成授权
- 采集多段自然语音，而不是从背景对话静默提取
- 保存 embedding、质量指标和授权元数据
- 支持查看、重录和删除

现场听到一个新声音可以形成匿名 speaker cluster，但不得自动保存长期声纹。

### 4. 保留 mono ASR 路径，消费空间听觉元数据

ASR 和声纹识别通常使用 16 kHz mono，不需要改变现有识别输入。

Spatial Listening 应提供与音频同时间轴的观测：

```text
AudioDirectionSample
  timestamp
  angle_radians
  speech_detected
  source_device
```

本 feature 按 utterance ID 消费已经聚合的 SpatialAudioObservation 和 active speaker track，不重复实现 DoA 平滑。

### 5. 声纹推理放在独立 Service，不耦合 ASR Provider

建议接口：

```text
SpeakerEmbeddingBackend
  embed(audio, sample_rate) -> embedding

VoiceprintRepository
  enroll / remove / list / match

SpeakerIdentityService
  identify(utterance, doa_summary, visual_snapshot, encounter)
```

这样可以替换：

- 本地 SpeechBrain / WeSpeaker
- 火山声纹服务
- 未来其他云端 provider

Listener 只负责组织 utterance 和发布结果，不依赖具体模型。

### 6. 支持异步身份修正

实时体验优先时，可以：

1. ASR final 先发布 `speaker_id=unknown`
2. 声纹和融合服务在几百毫秒后完成
3. 发布 `SpeakerIdentityResolved` 事件，关联原 utterance ID
4. Conversation / encounter 状态更新为真实 speaker

若实测本地推理足够快，也可以设置很短的身份等待预算，再发布最终 SpeechTopic。不能为了等声纹让每句对话明显卡顿。

### 7. 核心服务与音频来源解耦

Lite 和 WiFi 的差异应限制在输入适配层：

```text
AudioSpatialSource
  get_audio_stream()
  get_direction_samples()
  clock_domain()

LiteAudioSpatialSource
  -> 本地 miniaudio / ReSpeaker USB / get_DoA()

WifiAudioSpatialSource
  -> WebRTC PCM / 机器人端远程 DoA Topic
```

下列部分必须两版共用：

- UtteranceBuffer
- SpeakerEmbeddingBackend
- VoiceprintRepository
- SpeakerIdentityService
- 对 Spatial Listening 输出的消费协议
- SpeechTopic / SpeakerIdentityResolved 输出协议

这样 Lite 实验获得的模型选择、阈值和状态机可以直接迁移到 WiFi 版。

### 8. 作为 Encounter Identity 的证据插件

本 feature 依赖 `conversational-person-acquaintance` 先提供 PersonCard、Encounter Binding 和 IdentityEvidence 接口。

Speaker Identity 只新增：

- voiceprint match evidence
- anonymous speaker cluster evidence
- spatial speaker track evidence

它不拥有第二套人物库，也不直接确认姓名。该单向插件关系避免 Conversational 和 Speaker 互相依赖。

## Proposed Data Model

```text
UtteranceAudio
  utterance_id
  started_at / ended_at
  samples
  sample_rate
  duration
  snr / speech_ratio

VoiceprintProfile
  voiceprint_id
  person_id
  display_name
  embeddings[]
  sample_count
  enrollment_device
  quality_metrics
  consent_at
  created_at / updated_at

SpeakerCandidate
  person_id
  voice_score
  doa_track_score
  visual_score
  context_score
  combined_confidence

SpeakerAttribution
  utterance_id
  speaker_id
  speaker_name
  cluster_id
  confidence
  evidence[]
  resolved_at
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
       speaker_id / speaker_name          “这句话是谁说的”
```

## Fusion Strategy

### Voice score

- 只对有效语音时长足够、SNR 合格的 utterance 做识别
- 与每个人多份 enrollment embedding 比对
- 使用 reject threshold，不做强制 top-1

### Spatial track evidence

`spatial-listening` 输出 `active_speaker_track_id`、alignment confidence 和 ambiguous 状态。本 feature 将它作为一项证据与声纹、cluster continuity 和 Encounter Binding 融合。

空间层报告 ambiguous 时，身份层不得自行重新用原始角度强选一个人。

### Cluster continuity

没有登记声纹的人仍可在当前 encounter 内获得匿名 cluster。后续通过“我是 Alice”或用户确认后，把 cluster 关联到 PersonCard，不需要立即生成长期 VoiceprintProfile。

## Delivery Phases

### Phase 0：复用 Spatial Listening 的 Lite 基线

- 复用 `spatial-listening` 对 ReSpeaker、DoA、视觉 track 和坐标标定的验证结果
- 确认 utterance 可以消费 SpatialAudioObservation 和 active_speaker_track_id
- 保存若干真实展会环境 utterance
- 在 Mac 上评测本地声纹模型延迟、内存和区分度
- 验证火山 ASR 当前套餐和接口是否返回 speaker info

输出应是测量报告和阈值建议，而不是直接进入产品代码。

### Phase 1：Lite 匿名说话人聚类

- Listener 保存 utterance buffer
- 消费 Spatial Listening 发布的 speaker track 和置信度
- 建立 SpeakerAttribution 和异步 resolved 事件
- DOA 与视觉 track 做基础关联
- 未知人物使用 encounter 内匿名 speaker cluster

这一阶段不登记长期声纹；重点是让匿名 speaker cluster 与空间 track 在当前 encounter 内关联。

### Phase 2：Lite 本地声纹闭环

- 增加声纹录入、验证、删除流程
- 引入可替换 SpeakerEmbeddingBackend
- 保存多个高质量 embedding
- 输出 `person:<id>` 候选和置信度
- 与 DOA、视觉 track、情境身份融合
- 完成 Lite 场景下 `speaker_id` / `speaker_name` 的端到端验证

### Phase 3：WiFi 版输入适配

- 在机器人端读取 ReSpeaker DoA
- 设计带时间戳的远程 DoA Topic 或辅助数据通道
- 将 WebRTC PCM 与远程 DoA 对齐
- 实现 `WifiAudioSpatialSource`
- 复用 Lite 已验证的声纹和融合服务
- 测量网络抖动、时钟偏差和断线降级行为

WiFi 版没有 DoA 时，应自动退化为“声纹 + 视觉/对话”，不能影响基础 ASR。

### Phase 4：火山 speaker diarization / voiceprint provider

- 扩展 Volc ASR response 解析 speaker cluster
- 评估火山 RTC 声纹接口能否独立接入当前 PCM 架构
- 实现 VolcVoiceprintBackend
- 对比本地和云端在延迟、成本、噪声、隐私上的表现

### Phase 5：多人复杂场景

- 重叠语音检测
- 更稳定的跨 utterance diarization
- 头部运动坐标补偿
- 多人接近同一方向时的视听融合
- 声纹、脸、姓名冲突时的主动确认

## MVP Recommendation

Lite 第一版推荐：

```text
Reachy DoA
  + 当前视觉 track
  + 本地小规模声纹识别
  + EncounterIdentityService
```

理由：

- 不需要替换当前 ASR
- 可直接使用现有 AudioTransport 和 PCM
- ReSpeaker USB 和 DoA 可在本机直接读取
- 没有 WiFi 时钟同步和远程元数据传输问题
- 可在 Mac 上推理
- provider 边界清楚
- 即使没有声纹，DOA + 视觉也能工作
- 后续 WiFi 版只需增加输入适配器

火山自动说话人分离适合作为后续增强，不建议把整个 feature 的第一版绑定到 RTC 智能体接口迁移。

## Lite MVP Exit Criteria

只有满足以下条件后再进入 WiFi 适配：

1. ReSpeaker DoA 连续读取稳定，不影响本地音频采集。
2. 单人左/中/右说话时，方向能稳定映射到正确 visual track。
3. 两人分居不同方向轮流说话时，DOA 能显著提高说话者关联准确率。
4. 至少两位明确授权的测试者完成声纹录入和删除。
5. 安静近场、远场和背景噪声三种条件均有声纹评测结果。
6. 低质量语音能够拒识为 unknown，不强制选择已登记者。
7. 身份推理不让 ASR 到回复的可感知延迟明显恶化。
8. Lite 核心代码不直接依赖具体硬件类，WiFi 版可通过 adapter 接入。

## Acceptance Scenarios

1. Lite 模式下，只有 Alice 在画面左侧说话，DOA 指向左侧，声纹匹配 Alice，SpeechTopic 输出 `person:<alice_id>` 和 `Alice`。
2. Alice 和 Bob 同时在画面中，Bob 开口，声纹和 DOA 都指向 Bob，系统把 utterance 关联到 Bob。
3. 未登记的新客人连续说多句话，系统使用匿名 cluster 保持“这是同一个说话者”，但不猜姓名。
4. 声纹像 Alice、DOA 却明确指向 Bob 时，系统输出 unknown/probable 并请求确认，不直接认人。
5. 一段语音过短或噪声太大时，ASR 文本仍可发布，但 speaker identity 保持 unknown。
6. 使用 Mac 本地麦克风时没有 DOA，声纹高置信度仍可识别已登记者；低置信度时正常退化。
7. 用户删除声纹后，后续语音只能形成匿名 cluster，不能再以该声纹自动识别。
8. 切换到 WiFi 输入后，核心 SpeakerIdentityService 无需改变；远程 DoA 暂时不可用时正常退化。

## Privacy and Safety

- 声纹是生物特征，录入必须明确告知并获得同意。
- 默认保存 embedding，不保存长期原始录音；调试录音应有独立开关和保留期限。
- 提供查看、删除和重录声纹能力。
- 活动临时 cluster 不自动升级为长期声纹。
- 不使用声音推断年龄、性别、健康、情绪障碍等敏感属性。
- speaker identity 只用于对话连续性，不用于鉴权、支付或安全门禁。

## External References

- Reachy Mini 官方仓库：ReSpeaker XVF3800 四麦阵列及音频能力：
  `https://github.com/pollen-robotics/reachy_mini`
- Reachy Mini SDK：`AudioDoA.get_DoA()`，返回 angle + speech activity
- 火山引擎大模型语音识别：支持自动说话人分离：
  `https://www.volcengine.com/docs/6561/1354871`
- 火山引擎声纹注册：
  `https://www.volcengine.com/docs/6348/1804905`
- 火山引擎实时智能体声纹识别：
  `https://www.volcengine.com/docs/6348/1807450`
- SpeechBrain speaker recognition：
  `https://github.com/speechbrain/speechbrain`
- WeSpeaker：
  `https://github.com/wenet-e2e/wespeaker`

## Implementation Notes

- 当前 Reachy 音频虽然 SDK 输出 stereo，但项目立即取 `raw[:, 0]` 转 mono；是否保留双通道需以声纹和定位实验结果决定。DOA 已由 ReSpeaker firmware 提供时，不必自行从 stereo 估计方向。
- Lite 阶段优先从本地 Reachy SDK / ReSpeaker 读取 DoA，不先改 WiFi daemon。
- `get_DoA()` 在当前 SDK 中通过本地 USB 访问 ReSpeaker。WiFi 模式下应优先让机器人端采集并发布，不要假设 Mac 客户端能直接读取机器人 USB。
- 当前 Listener 的 `_audio_generator()` 在流式发送后没有保留副本。可以在 Transport 增加独立消费者，或在 utterance 生命周期中同步积累，不应让声纹逻辑阻塞 ASR generator。
- 声纹 backend 依赖模型较大，首次加载和推理需独立 benchmark；避免在每次 utterance 时重新加载。
- TTS Gate 已经减少自识别，但 enrollment 和识别仍应记录机器人正在播放、音乐正在播放等质量状态。
- `SpeechTopic` 定义位于依赖包，已有 speaker 字段；若采用异步 resolve，需要新增关联 utterance ID 的 Topic/Event，而不是事后修改已经发布的对象。
- 本 feature 向 `conversational-person-acquaintance` 提供 evidence，不直接创建或确认 PersonCard。
