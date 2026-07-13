---
created: 2026-06-19
depends:
- visual-track-foundation
description: 先在 Reachy Mini Lite 上统一 DoA、硬件 VAD、视觉人物 track、注视转头和固定波束，让 Lynn 能稳定判断声音来自哪里并自然看向当前说话者。
milestone: null
priority: P1
status: draft
status_note: M1 移出：主讲人戴蓝牙耳机场景下 DoA 假设（说话者=最强声源）不成立，A1 聆听反馈改为通道触发姿态+屏幕同拍（见 m1-voice-track
  T3）；本设计保持 draft，待有可靠定位手段的场景再转正
title: Spatial Listening
updated: '2026-07-09'
---

# Spatial Listening

## 目标

建立空间听觉基础层，让 Lynn 能回答：

1. 当前是否有人在说话？
2. 声音来自哪个方向？
3. 该方向对应哪个视觉人物 track？
4. 是否值得转头看过去？
5. 转头后继续注视谁？
6. 是否该把固定波束对准当前交流方向？

本 feature 只负责**空间注意力和当前说话者 track**，不判断真实姓名（→ `conversational-person-acquaintance` + `speaker-identity-fusion`）。

## 为什么现在做

Reachy Mini 已能"听见"和"看见"，但听觉视觉彼此独立：

- Listener 只拿到无方向 PCM + ASR 文本（`speaker_id="human"`，`listener/main.py:294`）
- ReSpeaker XVF3800 已能输出 DoA + speech activity，项目没消费
- Perceiver 维护现场人物位置，却不知道谁在说话
- HeadTracker 只能追已注册人脸（且 `visual-track-foundation` Phase 1 解除 isalpha 门后才能追陌生人）
- Ghost 命令、呼吸、视觉追踪、未来声音转头会争抢头部控制
- XVF3800 支持固定波束，但没和交流对象关联

## 多人场景：能力与天花板（正式决策）

### 能力

- **不同方向的多人轮流说话**：DoA 能区分左/右，分别映射到不同 `track_id`，注视自然切换。这是本 feature MVP 退出标准 #5 覆盖的核心场景。
- 维护**单一** `active_speaker_track_id`（轮流发言场景足够）。

### 天花板（写入决策，不粉饰）

**DoA 角分辨率上限**：ReSpeaker XVF3800 是 4 麦线阵，角度分辨率有限（量级为数十度）。因此：

1. **同方向多人无法用 DoA 分开** → 必须输出 `ambiguous`，**不**强选某个 track，看向群体中心。这是物理上限，不是实现缺陷。
2. 同方向多人的"谁在说话"由 `speaker-identity-fusion` 用声纹兜底——**这是同方向多人唯一自动解**，故其 Phase 0 评测与本 feature 并行。
3. 同时说话的多人重叠语音：本 feature **不**做完整源分离，只给一个 active speaker。

> 任何下游（尤其 `speaker-identity-fusion`、`conversational-person-acquaintance`）在空间层报告 `ambiguous` 时，**不得**自行用原始角度强选一个人。

## Scope

### 负责

- ReSpeaker DoA 采样与稳定化
- 硬件 speech activity / VAD 采样
- 声音方向与视觉 track 关联
- 当前说话者 track 的短期状态
- 听觉驱动的头部注视请求（经 Attention Arbiter）
- 视觉确认后的持续追踪（handoff 给 HeadTracker）
- 固定波束的选择、更新、释放
- 运动 / TTS / 音乐 / 噪声下的门控与降级

### 不负责

- 语音转文字
- 声纹识别或真实姓名
- 长期人物记忆
- 人脸强身份录入
- 多人重叠语音完整源分离
- 从四路原始麦克风重新实现阵列 DSP

## Delivery Strategy

**Lite first, WiFi second**：

```text
Lite / USB
  ReSpeaker USB DoA + 本地音频 + 本地视觉 + 本地电机
  -> 单机时钟完成空间闭环
  -> 验证行为和标定模型
  -> 固化 SpatialListeningService

WiFi
  机器人端 DoA + WebRTC 音频 + 远程视觉/电机
  -> 增加带时间戳的远程 SpatialAudioSource
  -> 复用同一融合与仲裁逻辑
```

Lite 优先解决真正困难的部分：坐标标定、信号稳定化、注视切换、行为节奏。WiFi 版主要增加跨设备传输和时钟对齐。

## Design Index

- `design/README.md` — 文档索引与 spec 状态
- `design/lite-phase-0-1.md` — Lite Phase 0/1 实现规格（测量 + 只观察）
- Reachy SDK DoA：`reachy_mini/media/audio_doa.py`
- XVF3800 参数：`reachy_mini/media/audio_control_utils.py`
- 音频采集：`.moss_ws/apps/sensors/audio_capture/main.py`
- Listener：`.moss_ws/apps/sensors/listener/main.py`
- 视觉感知：`src/framework/vision/perceiver.py`
- 视觉人物模型：`src/framework/vision/models.py`
- 人脸追踪：`src/moss_in_reachy_mini/components/head_tracker.py`
- 头部状态/动作：`src/moss_in_reachy_mini/components/head.py`
- 运动事件门控：`src/moss_in_reachy_mini/state/waken.py`
- 说话人身份：`speaker-identity-fusion` feature
- 共享视觉实体契约：`visual-track-foundation` feature

## Current Foundations

### 已具备

| 基础 | 当前能力 | 可复用价值 |
|------|---------|-----------|
| ReSpeaker XVF3800 | 四麦阵列、硬件 DoA、speech activity | 直接提供空间听觉观测 |
| Reachy SDK | `get_DoA() -> (angle, speech_detected)` | Lite 可直接轮询 |
| XVF3800 控制接口 | 固定波束、方向能量、AEC/AGC/NS | 波束聚焦与诊断 |
| AudioTransport | 单采集源多消费者、时间戳 | 可发布空间音频 Topic |
| Perceiver | 每帧 bbox/center/短期 `visitor_N` | 方向关联到视觉人物（Phase 1 后用 `track_id`） |
| FaceTracker | 陌生人短期跨帧跟踪 | 不要求先录入人脸 |
| HeadTracker | 视觉伺服、平滑滤波、丢失恢复 | 转头后持续注视（Phase 1 后按 track_id） |
| Motion Gate | 运动时抑制错误视觉事件 | 可扩展到空间听觉 |
| TTS Gate | Lynn 说话时阻止 ASR | 自声门控基础 |

### 当前缺口

1. DoA 没进项目 Topic/Signal/context。
2. 没有 DoA 圆形平滑、跳变过滤、稳定性评分、utterance 聚合。
3. 没有 microphone/head/camera/world 坐标变换。
4. `Position` 无独立 `track_id`——由 `visual-track-foundation` 解决。
5. `HeadTracker` 按姓名追踪——按 track_id 迁移由共享基础 feature 负责。
6. Head 只有 hold/breathing/head_tracking 三模式，没有音频注视状态。
7. 没有统一电机仲裁。
8. 固定波束参数已暴露，但没有安全 preset、生命周期、恢复机制。
9. 头部转动后麦克风和相机方向一起变化，DoA 与视觉映射须考虑当前姿态。
10. TTS/音乐时 DoA 可能指向机器人自己扬声器或反射声。

## Hardware Capabilities

SDK XVF3800 控制表已暴露：`DOA_VALUE_RADIANS`、`AEC_AZIMUTH_VALUES`、`AEC_SPENERGY_VALUES`、`AEC_FIXEDBEAMSAZIMUTH/ELEVATION/GATING/ONOFF`、`AEC_FIXEDBEAMNOISETHR`、`AEC_RT60`、`AEC_AECCONVERGED`、`AEC_ASROUTONOFF/GAIN`、`AUDIO_MGR_MIC_GAIN`、`PP_AGC*`、`PP_MIN_NS/NN`。

第一版只读 DoA、speech activity、诊断状态。固定波束必须在基线测试后再开，**不**直接改未知默认参数。

## Key Decisions

### 1. 空间听觉是连续状态服务，不是单次命令

DoA 快速抖动，单次读无语义。`SpatialListeningService` 持续维护：最近方向样本 / speech active / 稳定方向 / 方向置信度 / 候选视觉 track / 当前说话者 track / 当前注视目标 / 波束目标与状态。Ghost 不直接调 `get_DoA()` 自行解释角度。

### 2. 区分 observation / attention / identity

```text
SpatialObservation   "1.2 rad 方向检测到语音"
AttentionTarget      "应该看向 track_4"
SpeakerIdentity      "track_4 是 Alice"   ← 不是本 feature 产出
```

本 feature 产出前两层，可声明 `active_speaker_track_id=track_4`，但不填 Alice。

### 3. 稳定窗口，不跟随瞬时 DoA 乱转

状态机：

```text
idle
  -> candidate:  连续 speech + 方向样本
  -> stable:     方向窗口内足够集中
  -> attending:  选定 track 或方向，发起注视
  -> holding:    短暂停顿仍保持目标
  -> released:   超时或新说话者稳定出现
```

规则：短促噪声不转头；同方向小抖动不重复下发；句间停顿不立即释放；新方向须持续稳定才抢占；左右切换有滞回和冷却。

### 4. 优先关联可见 track，再决定纯方向转头

优先级：

1. DoA 与**唯一**视觉 track 高度吻合 → 注视该 track
2. DoA 区域有**多个** track → `ambiguous`，保持候选，**不强选**，看向群体中心
3. DoA 方向**无可见人脸**但方向稳定 → 发布空间线索，等 `person-reacquisition` 判断是否寻找
4. 超出安全运动范围或机器人忙碌 → 只记录方向，不动作

Reacquisition 批准转头并发现人物后，从"方向目标"切到"track 目标"，交视觉伺服跟随。

### 5. 统一 Attention Arbiter（本 feature 首次实现并拥有）

头部控制请求源：安全停止/显式命令、Ghost head_move/dance/emotion、当前说话者空间注视、已选人物视觉追踪、主动互动、breathing idle。

优先级：

```text
safety / explicit command
  > active blocking motion
  > current speaker attention
  > explicit face tracking
  > proactive glance
  > breathing
```

每个请求带：owner / priority / target type / acquired_at / expires_at / interruptible / release callback。

Spatial Listening 不直接绕过 Head/HeadTracker 调电机，只提交 attention request。`proactive-interaction` 后续迁移为它的消费者。

### 6. "转向声音"与"持续看人"用不同控制器

- 初始方向转头：spatial orientation controller，用 DoA 角度。
- 看见人后持续注视：交 HeadTracker，用视觉 bbox。

DoA 适合快速粗定位，视觉适合稳定精跟踪。不要持续用噪声大的 DoA 驱动微调。

### 7. 固定波束跟随已稳定的 AttentionTarget

```text
stable speaker direction
  -> attention target acquired
  -> head movement completed
  -> beam target updated
  -> conversation hold
  -> target lost / speaker switch / mode exit
  -> restore adaptive/default beam
```

波束不在头部运动中高频更新，不因每个 DoA 样本切换。第一版先验证"固定方向是否改善 ASR/SNR"再决定长期启用。

### 8. 用机器人自身播放状态做声学门控

以下状态默认不触发声音转头：TTS 播放中、音乐播放中、大幅度电机动作中、AEC 未收敛。紧急停止词例外，走现有安全输入链路。AEC 实测稳定后可逐步允许 TTS 期间外部人声打断。

### 9. 头部姿态必须进入坐标变换

ReSpeaker 与相机都在头部。DoA 是头部局部坐标，视觉 bbox 也是当前相机坐标。维护：`local_doa_angle` / `head_yaw` / `body_yaw` / `world_sound_bearing`。比较 DoA 与画面人物用 head-local/camera-local；记"房间方向"才转 world bearing。

### 10. 所有硬件调参用命名 preset

```text
adaptive_default | conversation_focus | noisy_show | diagnostic_raw
```

每个 preset：明确参数值、记录固件版本、应用后 readback 验证、支持恢复默认、有实机测量结果。

## Proposed Data Model

```text
SpatialAudioSample
  timestamp / local_angle_rad / speech_detected / source_device / head_yaw / body_yaw

SpatialAudioObservation
  window_started_at / ended_at / stable_angle_rad / angular_variance
  speech_ratio / confidence / world_bearing

VisualTrackDirection
  track_id / camera_angle_rad / bbox / visible / observation_age

SpatialTargetCandidate
  target_type: track | direction
  track_id / angle_rad / alignment_score / visual_score / confidence

AttentionRequest
  owner / priority / target / acquired_at / expires_at / interruptible

ActiveSpeakerTrack
  track_id / started_at / last_speech_at / confidence / evidence / ambiguous: bool

BeamState
  mode: adaptive | fixed | disabled / target_azimuth / applied_at / preset
```

`ActiveSpeakerTrack.ambiguous` 是多人天花板的一等字段：为 true 时下游不得强选。

## Proposed Architecture

```text
ReSpeaker / SpatialAudioSource
  │ DoA + speech activity
  ▼
DoA Stabilizer
  │ stable SpatialAudioObservation
  ├────────────────────────────────────┐
  ▼                                    │
AudioVisual Associator                 │
  ▲ Perceiver visual tracks            │
  │                                    │
  ▼                                    │
SpatialListeningService                │
  ├─ active speaker track (+ambiguous) │
  ├─ target switching state machine    │
  ├─ TTS/music/motion gates            │
  └─ AttentionRequest                  │
              │                        │
              ▼                        │
       Attention Arbiter               │
         ├─ orient by DoA               │
         └─ handoff to HeadTracker      │
              │                        │
              ▼                        │
          Reachy motors                │
                                       ▼
                              Beam Controller
                              adaptive / fixed
```

### Suggested Interfaces

```text
SpatialAudioSource
  start() / samples() -> SpatialAudioSample / capabilities()

SpatialListeningService
  observe_visual(perception)
  set_playback_state(tts, music)
  set_motion_state(moving)
  current_state()             # 含 active_speaker_track_id, ambiguous
  subscribe_events()

AttentionArbiter
  acquire(request) / update(owner, target) / release(owner) / current_owner()

BeamController
  apply_preset(name) / focus(angle) / restore_default() / status()
```

## Audio-Visual Association

### 相机角度估计

第一版从 bbox 中心归一化横坐标估：

```text
camera_angle = normalized_x * horizontal_fov / 2
```

最终应优先复用 Reachy SDK 相机内参或 `look_at_image(..., perform_movement=False)` 的几何结果，避免手写错误 FOV。

### 关联得分

组合：DoA 与 track 方位角差 / track 是否新出现 / bbox 大小与检测置信度 / observation 时间接近 / 当前 attention target 滞回加分 / track 是否离开画面边缘。最佳与次佳差距不足时保持 `ambiguous`，不切换。

### 无脸方向

声音方向无可见人脸时：

1. Spatial Listening 产生稳定方向 observation
2. `person-reacquisition` 判断是否有寻找意图和预算
3. Attention Arbiter 允许后执行受限 yaw glance
4. 等待视觉出现人物
5. 找到则 handoff 给 track
6. 未找到由 Reacquisition Service 结束

Spatial Listening 不自行创建找人意图，不持续旋转追逐噪声。

## Behavioral Policy

像自然注意力，不是雷达：

- 短促声音只轻微偏头或天线响应
- 持续讲话再完整转头
- 当前交流对象句间停顿保持注视
- 新人打断先眼神/小幅转头，再决定是否完全切换
- 多人快速轮流减少机械式左右摆动
- **同方向多人无法区分时看向群体中心，不随机挑人**

层级：

| 层级 | 条件 | 行为 |
|------|------|------|
| L0 | 无 speech | 保持当前状态 |
| L1 | 短促 speech、低置信度 | 天线或微偏头 |
| L2 | 稳定方向、无视觉匹配 | 空间线索；经 Reacquisition 批准后小幅转向 |
| L3 | 高置信度 track | 完整注视并视觉跟踪 |
| L4 | 当前对话持续 | 保持注视和波束 |

## Events and Context

内部事件：`spatial:speech_started` / `spatial:direction_stable` / `spatial:active_track_changed` / `spatial:target_ambiguous` / `spatial:target_lost` / `spatial:beam_changed`。

多数事件不触发 Ghost 推理。适合进 MOSS Signal 的：

- 稳定声音方向出现但无人可见，通知 Reacquisition
- 多人方向歧义，需要语言确认
- 当前说话者发生有意义的变化
- 持续有人呼叫但视觉无法发现

Context 只注入精炼状态：

```text
当前说话者候选：track_4（画面左侧，置信度高）
当前注视：track_4
空间听觉：稳定；固定波束已对准
```

不注入原始角度样本或 DSP 参数。`ambiguous` 时注入"方向明确但人物不明确"。

## Delivery Phases

### Phase 0：Lite 测量与标定（见 lite-phase-0-1.md）

- 验证 ReSpeaker 固件版本与 `get_DoA()`
- 测 DoA 采样率、延迟、跳变、speech activity
- 采左/中/右及不同距离标定数据
- 验证 head yaw / body yaw / 相机画面坐标关系
- 测 TTS、音乐、电机运动对 DoA 的影响
- 读 AEC 收敛、RT60、方向能量作诊断
- 不开固定波束，只测默认 adaptive

### Phase 1：只观察，不驱动电机（见 lite-phase-0-1.md）

- 建 `LiteSpatialAudioSource`，发布带时间戳 `SpatialAudioSample`
- DoA 稳定窗口与 confidence
- 与 Perceiver track 离线/在线关联
- debug 日志或可视化
- 统计方向命中率与 ambiguous 比例

数据可信才允许自动转头。

### Phase 2：听觉注视闭环

- 实现 `AttentionArbiter`
- 消费 `visual-track-foundation` 稳定 `track_id`
- 用已迁移 HeadTracker 追踪陌生 track
- 稳定声音方向触发受限转头
- 视觉发现目标后 handoff 给 HeadTracker
- 滞回、冷却、句间保持、目标释放
- 接入 TTS、音乐、运动门控

### Phase 3：固定波束实验

- XVF3800 preset 与 readback
- adaptive vs fixed beam 的 SNR/ASR/声纹对比
- 只在 attention target 稳定后启用 fixed beam
- 目标切换或异常恢复 adaptive default
- 固件版本与参数兼容检查

### Phase 4：为 Speaker Identity Fusion 提供证据

- 每个 utterance 聚合 DoA observation
- 输出 `active_speaker_track_id`、置信度、`ambiguous`
- 通过 utterance ID 对齐 ASR、声纹、视觉
- 冲突或歧义输出 unknown，不强行绑定

### Phase 5：WiFi 版适配

- 机器人端采集 DoA 和 DSP 状态
- 远程 SpatialAudio Topic
- 机器人与 Mac 时钟偏差处理
- 与 WebRTC PCM 对齐
- 网络断或 DoA 缺失退化为纯视觉/ASR

## Lite MVP

第一版范围：

- DoA + hardware speech activity 采样
- 稳定方向和置信度
- DoA 与可见 face track 关联
- Attention Arbiter
- 转向稳定说话方向
- handoff 给视觉跟踪
- TTS / 音乐 / 运动门控
- 不启用固定波束，只留实验接口

第一版**不**含：声纹和真实姓名、多人重叠分离、WiFi 远程 DoA、自动改 AGC/NS/AEC、用空间听觉控制安全关键行为。

## Lite MVP Exit Criteria

1. DoA 采集连续运行 30 分钟不影响音频和视觉。
2. 安静环境左/中/右方向分类达可用准确率，报告角度误差分布。
3. 展会背景噪声录音回放或实景测试中，不因短噪声频繁转头。
4. 单人说话时，从 DoA 粗定位并 handoff 到正确 face track。
5. **两人分居不同方向轮流讲话**，注视切换自然且无高频摆头。
6. **两人靠近同一方向**，系统保持 `ambiguous`，不随机选择。
7. TTS 和音乐期间不被自身声音驱动转头。
8. Ghost 明确 head_move 或 dance 时，Spatial Listening 不抢控制权。
9. 当前说话者短暂停顿后继续，注视不错误释放。
10. Spatial Listening 停用或异常时，现有 ASR、视觉、breathing 不受影响。

## Acceptance Scenarios

1. 一个人从左侧持续说话，Lynn 小幅转左，看到其人脸后稳定注视。
2. 当前看着左侧 Alice，右侧 Bob 开始持续讲话，达切换门槛后自然看向 Bob。
3. 右侧杯子碰撞声，speech activity 或稳定窗口不足，Lynn 不完整转头。
4. 画面外有人呼叫，Spatial 提供稳定方向；Reacquisition 批准后 Lynn 寻找一次，无人出现后回原目标。
5. **两个人并排站在同一方向**，系统报告方向明确但人物不明确（`ambiguous`），不随机认定说话者。
6. Lynn 播放 TTS，扬声器声音不触发 attention switch。
7. Ghost 舞蹈期间空间事件继续记录，但不控制电机；舞蹈结束后基于新状态恢复。
8. 当前 speaker track 短暂检测丢失，系统保持方向和注视一段时间，不立即跳回 neutral。
9. 固定波束实验开启后，目标释放或服务关闭恢复默认 adaptive。

## Risks and Mitigations

| 风险 | 缓解 |
|------|------|
| DoA 抖动导致机械摆头 | 稳定窗口、滞回、冷却、最小运动阈值 |
| TTS/音乐误触发 | playback gate、AEC 状态、speech activity、例外策略 |
| 头部运动改变坐标 | 姿态入模、运动期间冻结关联、运动后重新观测 |
| **同方向多人无法区分** | `ambiguous` 状态，不随机选择；声纹兜底（speaker-identity-fusion） |
| 固定波束配置错误降质 | preset、readback、A/B、自动恢复 |
| Attention 请求互相抢占 | 单一 AttentionArbiter |
| DoA 服务故障影响聊天 | 完全可降级，ASR 不依赖 Spatial Listening |
| WiFi 时间不同步 | Lite 先验证；WiFi 用时间戳和偏差估计 |

## Testing Strategy

### 纯逻辑

- 圆形角度平均与跨 `-π/π` 边界
- 稳定窗口、VAD 比例、置信度
- 候选 track 排序与 `ambiguous` 判定
- 状态机切换、滞回、冷却、释放
- AttentionArbiter 优先级与抢占
- playback / motion gate
- beam lifecycle 与恢复默认

### 仿真

- 录制 DoA + perception 时间序列回放
- 两人轮流、短噪声、同方向多人
- 视觉丢帧、DoA 缺帧、时间戳偏移
- Ghost 命令与声音注视冲突

### 实机

- 角度、距离、噪声、混响矩阵
- 头部静止与运动
- TTS、音乐、外部语音同时存在
- adaptive / fixed beam A/B
- 30 分钟稳定运行

## Implementation Notes

- SDK `get_DoA()` 角度范围和"左/前/右"定义需实机标定，不只依赖注释。
- XVF3800 `DOA_VALUE_RADIANS` 返回两值，SDK 解释为 `(angle, speech_detected)`；第一阶段同时记录原始 readback。
- `HeadTracker` 按 `track_id` 的演进归属 `visual-track-foundation`，本 feature 不重复实现。
- `Head._current_body_yaw` 是组件内部缓存，空间坐标服务需可靠读取实际 body yaw；SDK 无直接 getter 时建统一姿态状态源。
- 当前 Motion Gate 主要保护视觉 presence event；空间听觉需独立 motion gate，但观测可继续采样，动作请求冻结。
- Fixed beam 有两个方位和两个仰角值，通道语义必须参考 XVF3800 文档并实机 readback，feature 阶段不假定。
- Spatial Listening 作为独立 service/provider，不写进 Listener 主循环或 Perceiver 摄像头线程。
- 本 feature Phase 2 完成后，`speaker-identity-fusion` 才开始用 DoA/track 证据；但其 Phase 0 评测可并行。