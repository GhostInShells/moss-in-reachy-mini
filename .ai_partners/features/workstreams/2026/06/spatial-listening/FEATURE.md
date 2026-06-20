---
title: Spatial Listening
status: draft
priority: P1
created: 2026-06-19
updated: 2026-06-19
depends:
- visual-track-foundation
milestone:
description: >-
  先在 Reachy Mini Lite 上统一 DoA、硬件 VAD、视觉人物 track、注视转头和固定波束，让 Lynn 能稳定判断声音来自哪里并自然看向当前说话者。
---

# Spatial Listening

## Motivation

Reachy Mini 已经能“听见”语音，也能“看见”人脸，但听觉和视觉目前彼此独立：

- Listener 只获得一段没有方向的 PCM 和 ASR 文本
- ReSpeaker 已能输出 DoA 和 speech activity，但项目没有消费
- Perceiver 能维护现场人物位置，却不知道谁正在说话
- HeadTracker 只能持续追踪已注册人脸
- Ghost、视觉追踪和未来的声音转头可能同时争抢头部控制
- XVF3800 支持固定波束，但项目没有将波束与当前交流对象关联

因此 Lynn 的行为仍像“有摄像头和麦克风的聊天程序”，而不是一个真正具有空间感的机器人。

本 feature 建立空间听觉基础层，让 Lynn 能回答：

1. 当前是否有人在说话？
2. 声音来自哪个方向？
3. 该方向对应哪个视觉人物 track？
4. 是否值得转头看过去？
5. 转头后应该继续注视谁？
6. 是否应该把固定波束对准当前交流方向？

它只负责**空间注意力和当前说话者 track**，不负责判断真实姓名。真实人物身份由 `conversational-person-acquaintance` 和 `speaker-identity-fusion` 处理。

## Scope Boundary

### 本 feature 负责

- ReSpeaker DoA 采样与稳定化
- 硬件 speech activity / VAD 采样
- 声音方向与视觉 track 关联
- 当前说话者 track 的短期状态
- 听觉驱动的头部注视请求
- 视觉确认后的持续追踪
- 固定波束的选择、更新和释放
- 运动、TTS、音乐和噪声情况下的门控与降级

### 本 feature 不负责

- 语音转文字
- 声纹识别或真实姓名判断
- 长期人物记忆
- 人脸强身份录入
- 对多人重叠语音做完整源分离
- 从四路原始麦克风重新实现阵列 DSP

## Delivery Strategy

采用 **Lite first, WiFi second**：

```text
Lite / USB
  ReSpeaker USB DoA + 本地音频 + 本地视觉 + 本地电机
  -> 单机时钟下完成空间闭环
  -> 验证行为和标定模型
  -> 固化 SpatialListeningService

WiFi
  机器人端 DoA + WebRTC 音频 + 远程视觉/电机
  -> 增加带时间戳的远程 SpatialAudioSource
  -> 复用同一融合与仲裁逻辑
```

Lite 优先能先解决真正困难的部分：坐标标定、信号稳定化、注视切换和行为节奏。WiFi 版主要增加跨设备传输和时钟对齐。

## Design Index

- Design entry: `design/README.md`
- Lite Phase 0/1 implementation spec: `design/lite-phase-0-1.md`
- Reachy SDK DoA：当前环境 `reachy_mini/media/audio_doa.py`
- XVF3800 参数控制：当前环境 `reachy_mini/media/audio_control_utils.py`
- 音频采集：`.moss_ws/apps/sensors/audio_capture/main.py`
- Listener：`.moss_ws/apps/sensors/listener/main.py`
- 视觉感知：`src/framework/vision/perceiver.py`
- 视觉人物模型：`src/framework/vision/models.py`
- 当前人脸追踪：`src/moss_in_reachy_mini/components/head_tracker.py`
- 头部状态与动作：`src/moss_in_reachy_mini/components/head.py`
- 运动事件门控：`src/moss_in_reachy_mini/state/waken.py`
- 后续说话人身份：`speaker-identity-fusion` feature
- 共享视觉实体契约：`visual-track-foundation` feature

## Current Foundations

### 已经具备

| 基础 | 当前能力 | 可复用价值 |
|------|---------|-----------|
| ReSpeaker XVF3800 | 四麦阵列、硬件 DoA、speech activity | 直接提供空间听觉观测 |
| Reachy SDK | `get_DoA()` 返回角度和语音活动 | Lite 可直接轮询 |
| XVF3800 控制接口 | 固定波束、方向能量、AEC、AGC、NS 参数 | 可做波束聚焦和诊断 |
| AudioTransport | 单采集源、多消费者、时间戳 | 可发布空间音频 Topic |
| Perceiver | 每帧人脸 bbox、center、短期 `visitor_N` | 可把方向关联到视觉人物 |
| FaceTracker | 陌生人短期跨帧跟踪 | 不要求先录入人脸 |
| HeadTracker | 视觉伺服、平滑滤波、丢失恢复 | 可复用转头后的持续注视 |
| Motion Gate | 机器人运动时抑制错误视觉事件 | 可扩展到空间听觉 |
| TTS Gate | Lynn 说话时阻止 ASR | 可作为自声门控基础 |

### 当前缺口

1. DoA 没有进入项目的 Topic、Signal 或 context。
2. 没有对 DoA 做圆形平滑、跳变过滤、稳定性评分和 utterance 聚合。
3. 没有 microphone coordinate、head coordinate、camera coordinate 和 world coordinate 的明确变换。
4. 当前 `Position` 没有独立稳定 `track_id`；该缺口由 `visual-track-foundation` 统一解决。
5. `HeadTracker` 仍按姓名追踪；按 track_id 的迁移由共享基础 feature 负责。
6. Head 只有 hold / breathing / head_tracking 三种模式，没有音频注视状态。
7. Ghost 命令、呼吸动作、视觉追踪和未来声音转头没有统一电机仲裁。
8. 固定波束参数已在 SDK 暴露，但没有安全 preset、生命周期和恢复机制。
9. 头部转动后麦克风和相机方向一起变化，DoA 与视觉映射必须考虑当前姿态。
10. TTS 和音乐播放时，DoA 可能主要指向机器人自己的扬声器或反射声。

## Hardware Capabilities

当前 SDK 的 XVF3800 控制表已经暴露：

- `DOA_VALUE_RADIANS`：当前方向和 speech activity
- `AEC_AZIMUTH_VALUES`：多方向角度
- `AEC_SPENERGY_VALUES`：各方向语音能量
- `AEC_FIXEDBEAMSAZIMUTH_VALUES`：固定波束方位
- `AEC_FIXEDBEAMSELEVATION_VALUES`：固定波束仰角
- `AEC_FIXEDBEAMSGATING`：固定波束门控
- `AEC_FIXEDBEAMSONOFF`：固定波束开关
- `AEC_FIXEDBEAMNOISETHR`：波束噪声阈值
- `AEC_RT60`：环境混响时间
- `AEC_AECCONVERGED`：AEC 收敛状态
- `AEC_ASROUTONOFF` / `AEC_ASROUTGAIN`：ASR 专用输出
- `AUDIO_MGR_MIC_GAIN`：麦克风增益
- `PP_AGC*`：自动增益
- `PP_MIN_NS` / `PP_MIN_NN`：噪声抑制相关参数

第一版只读取 DoA、speech activity 和诊断状态。固定波束必须在基线测试完成后再开启，不能直接修改未知默认参数。

## Key Decisions

### 1. 空间听觉是连续状态服务，不是单次命令

DoA 会快速抖动，单次读取没有足够语义。需要 `SpatialListeningService` 持续维护：

- 最近方向样本
- speech active 状态
- 稳定方向
- 方向置信度
- 当前候选视觉 track
- 当前说话者 track
- 当前注视目标
- 波束目标和状态

Ghost 不直接调用 `get_DoA()` 并自行解释原始角度。

### 2. 区分 observation、attention 和 identity

```text
SpatialObservation
  “1.2 rad 方向检测到语音”

AttentionTarget
  “应该看向 track_4”

SpeakerIdentity
  “track_4 是 Alice”
```

本 feature 只产生前两层。它可以声明 `active_speaker_track_id=track_4`，但不能自行填入 Alice。

### 3. 使用稳定窗口，不跟随瞬时 DoA 乱转

建议状态机：

```text
idle
  -> candidate: 连续检测到 speech + 方向样本
  -> stable: 方向在窗口内足够集中
  -> attending: 已选定 track 或方向并发起注视
  -> holding: 短暂停顿仍保持当前目标
  -> released: 超时或新说话者稳定出现
```

关键规则：

- 短促噪声不转头
- 同一方向的小抖动不重复下发动作
- 句间停顿不立即释放
- 新方向必须持续稳定一段时间才能抢占
- 左右来回切换要有滞回和冷却

### 4. 优先关联可见 track，再决定是否纯方向转头

优先级：

1. DoA 与唯一视觉 track 高度吻合：注视该 track
2. DoA 区域有多个 track：保持候选，不强选
3. DoA 方向当前无可见人脸，但方向稳定：发布空间线索，等待 `person-reacquisition` 判断是否寻找
4. 超出安全运动范围或机器人忙碌：只记录方向，不动作

若 Reacquisition Service 批准转头并发现人物，则从“方向目标”切换到“track 目标”，由视觉伺服持续跟随。

### 5. 建立统一 Attention Arbiter

头部控制至少有这些请求源：

- 安全停止和用户显式命令
- Ghost 正在执行的 head_move / dance / emotion
- 当前说话者空间注视
- 已选人物的视觉追踪
- 主动互动
- breathing idle

建议优先级：

```text
safety / explicit command
  > active blocking motion
  > current speaker attention
  > explicit face tracking
  > proactive glance
  > breathing
```

每个请求带：

- owner
- priority
- target type
- acquired_at / expires_at
- interruptible
- release callback

Spatial Listening 不直接绕过 Head/HeadTracker 调电机，而是提交 attention request。

Attention Arbiter 的首次实现由本 feature 驱动并拥有；`proactive-interaction` 后续迁移为它的消费者。这样避免主动动作和空间注视各自实现一套抢占规则。

### 6. “转向声音”与“持续看人”使用不同控制器

- 初始方向转头：由 spatial orientation controller 使用 DoA 角度
- 看见人后持续注视：交给 HeadTracker 使用视觉 bbox

DoA 适合快速粗定位，视觉适合稳定精跟踪。不要持续用噪声较大的 DoA 驱动头部微调。

### 7. 固定波束跟随已稳定的 AttentionTarget

固定波束的推荐生命周期：

```text
stable speaker direction
  -> attention target acquired
  -> head movement completed
  -> beam target updated
  -> conversation hold
  -> target lost / speaker switch / mode exit
  -> restore adaptive/default beam
```

波束不应在头部运动过程中高频更新，也不应因每个 DoA 样本切换。

第一版先验证“固定方向是否改善 ASR/SNR”，再决定是否长期启用。硬件自适应波束可能已经优于错误的固定波束。

### 8. 使用机器人自身播放状态做声学门控

以下状态默认不触发声音转头：

- TTS 正在播放
- 音乐正在播放
- 大幅度电机动作正在执行
- AEC 尚未收敛

紧急停止词是例外：可以由现有安全输入链路处理，但不依赖 DoA 转头。

未来 AEC 实测稳定后，可逐步允许 TTS 期间的外部人声打断。

### 9. 头部姿态必须进入坐标变换

ReSpeaker 与相机都安装在机器人头部。DoA 是头部局部坐标，视觉 bbox 也是当前相机坐标；转动头和身体后，世界方向会变化。

建议同时维护：

```text
local_doa_angle
head_yaw
body_yaw
world_sound_bearing
```

比较 DoA 与当前画面人物时使用 head-local/camera-local 坐标；需要记住“声音来自房间哪个方向”时才转换到 world bearing。

### 10. 所有硬件调参使用命名 preset

禁止在业务逻辑中散落 XVF3800 magic numbers。建议：

```text
adaptive_default
conversation_focus
noisy_show
diagnostic_raw
```

每个 preset：

- 明确参数和值
- 记录固件版本
- 应用后 readback 验证
- 支持恢复默认
- 有对应实机测量结果

## Proposed Data Model

```text
SpatialAudioSample
  timestamp
  local_angle_rad
  speech_detected
  source_device
  head_yaw
  body_yaw

SpatialAudioObservation
  window_started_at / ended_at
  stable_angle_rad
  angular_variance
  speech_ratio
  confidence
  world_bearing

VisualTrackDirection
  track_id
  camera_angle_rad
  bbox
  visible
  observation_age

SpatialTargetCandidate
  target_type: track | direction
  track_id
  angle_rad
  alignment_score
  visual_score
  confidence

AttentionRequest
  owner
  priority
  target
  acquired_at
  expires_at
  interruptible

ActiveSpeakerTrack
  track_id
  started_at
  last_speech_at
  confidence
  evidence

BeamState
  mode: adaptive | fixed | disabled
  target_azimuth
  applied_at
  preset
```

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
  ├─ active speaker track              │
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
  start()
  samples() -> SpatialAudioSample
  capabilities()

SpatialListeningService
  observe_visual(perception)
  set_playback_state(tts, music)
  set_motion_state(moving)
  current_state()
  subscribe_events()

AttentionArbiter
  acquire(request)
  update(owner, target)
  release(owner)
  current_owner()

BeamController
  apply_preset(name)
  focus(angle)
  restore_default()
  status()
```

## Audio-Visual Association

### Camera angle estimation

第一版可以从 bbox 中心的归一化横坐标估计相机角度：

```text
camera_angle = normalized_x * horizontal_fov / 2
```

但最终应优先复用 Reachy SDK 相机内参或 `look_at_image(..., perform_movement=False)` 的几何结果，避免手写错误 FOV。

### Association score

建议组合：

- DoA 与 track 方位角差
- track 是否新出现
- track bbox 大小和检测置信度
- observation 时间接近程度
- 当前 attention target 的滞回加分
- track 是否正在离开画面边缘

当最佳和次佳候选差距不足时，保持 ambiguous，不切换。

### No-face direction

声音方向没有可见人脸时：

1. Spatial Listening 产生稳定方向 observation
2. `person-reacquisition` 判断是否存在寻找意图和预算
3. Attention Arbiter 允许后执行受限 yaw glance
4. 等待视觉出现人物
5. 找到则 handoff 给 track
6. 未找到则由 Reacquisition Service 结束或规划下一步

Spatial Listening 不自行创建找人意图，不能持续旋转追逐噪声。

## Behavioral Policy

空间听觉的行为应像自然注意力，而不是雷达：

- 对短促声音只轻微偏头或天线响应
- 对持续讲话再完整转头
- 当前交流对象句间停顿时保持注视
- 新人打断时先眼神/小幅转头，再决定是否完全切换
- 多人快速轮流说话时减少机械式左右摆动
- 同方向多人无法区分时看向群体中心，而不是随机挑人

建议层级：

| 层级 | 条件 | 行为 |
|------|------|------|
| L0 | 无 speech | 保持当前状态 |
| L1 | 短促 speech、低置信度 | 天线或微偏头 |
| L2 | 稳定方向、无视觉匹配 | 提供空间线索；经 Reacquisition 批准后小幅转向 |
| L3 | 高置信度 track | 完整注视并视觉跟踪 |
| L4 | 当前对话持续 | 保持注视和波束 |

## Events and Context

内部事件建议：

```text
spatial:speech_started
spatial:direction_stable
spatial:active_track_changed
spatial:target_ambiguous
spatial:target_lost
spatial:beam_changed
```

大多数事件不需要触发 Ghost 推理。只有以下情况适合进入 MOSS Signal：

- 稳定声音方向出现但无人可见，通知 Reacquisition 判断是否存在搜索意图
- 多人方向歧义，需要语言确认
- 当前说话者发生有意义的变化
- 持续有人呼叫但视觉无法发现

Context 只注入精炼状态：

```text
当前说话者候选：track_4（画面左侧，置信度高）
当前注视：track_4
空间听觉：稳定；固定波束已对准
```

不注入原始角度样本或 DSP 参数。

## Delivery Phases

### Phase 0：Lite 测量与标定

- 验证 ReSpeaker 固件版本与 `get_DoA()`
- 测量 DoA 采样率、延迟、跳变和 speech activity
- 采集左/中/右及不同距离的标定数据
- 验证头部 yaw、body yaw 和相机画面的坐标关系
- 测量 TTS、音乐、电机运动对 DoA 的影响
- 读取 AEC 收敛、RT60 和方向能量作为诊断
- 不开启固定波束，只测默认 adaptive 行为

### Phase 1：只观察，不驱动电机

- 建立 `LiteSpatialAudioSource`
- 发布带时间戳的 SpatialAudioSample
- 实现 DoA 稳定窗口和 confidence
- 与 Perceiver track 做离线/在线关联
- 提供 debug 日志或可视化
- 统计方向命中率和 ambiguous 比例

这一阶段必须证明数据可信，才允许机器人自动转头。

### Phase 2：听觉注视闭环

- 实现 AttentionArbiter
- 消费 Visual Track Foundation 的稳定 track_id
- 使用已迁移的 HeadTracker 追踪陌生 track
- 稳定声音方向触发受限转头
- 视觉发现目标后 handoff 给 HeadTracker
- 实现滞回、冷却、句间保持和目标释放
- 接入 TTS、音乐和运动门控

### Phase 3：固定波束实验

- 建立 XVF3800 配置 preset 和 readback
- 对比 adaptive 与 fixed beam 的 SNR、ASR 和声纹表现
- 只在 attention target 稳定后启用 fixed beam
- 目标切换或异常时恢复 adaptive default
- 建立固件版本和参数兼容检查

### Phase 4：为 Speaker Identity Fusion 提供证据

- 对每个 utterance 聚合 DoA observation
- 输出 active_speaker_track_id 和置信度
- 通过 utterance ID 对齐 ASR、声纹和视觉
- 冲突或歧义时输出 unknown，不强行绑定

### Phase 5：WiFi 版适配

- 机器人端采集 DoA 和 DSP 状态
- 设计远程 SpatialAudio Topic
- 处理机器人与 Mac 时钟偏差
- 与 WebRTC PCM 对齐
- 网络断开或 DoA 缺失时退化为纯视觉/ASR

## Lite MVP

第一版范围：

- DoA + hardware speech activity 采样
- 稳定方向和置信度
- DoA 与可见 face track 关联
- Attention Arbiter
- 转向稳定说话方向
- handoff 给视觉跟踪
- TTS / 音乐 / 运动门控
- 不启用固定波束，只保留实验接口

第一版不包含：

- 声纹和真实姓名
- 多人重叠语音分离
- WiFi 远程 DoA
- 自动修改 AGC/NS/AEC 参数
- 用空间听觉控制安全关键行为

## Lite MVP Exit Criteria

1. DoA 采集连续运行 30 分钟不影响音频和视觉。
2. 安静环境左/中/右方向分类达到可用准确率，并报告角度误差分布。
3. 展会背景噪声录音回放或实景测试中，不因短噪声频繁转头。
4. 单人说话时，系统能从 DoA 粗定位并 handoff 到正确 face track。
5. 两人分居不同方向轮流讲话时，注视切换自然且无高频摆头。
6. 两人靠近同一方向时，系统保持 ambiguous，不随机选择。
7. TTS 和音乐期间不会被自身声音驱动转头。
8. Ghost 明确 head_move 或 dance 时，Spatial Listening 不抢控制权。
9. 当前说话者短暂停顿后继续讲话，注视不会错误释放。
10. Spatial Listening 停用或异常时，现有 ASR、视觉和 breathing 行为不受影响。

## Acceptance Scenarios

1. 一个人从左侧持续说话，Lynn 小幅转左，看到其人脸后稳定注视。
2. 当前看着左侧 Alice，右侧 Bob 开始持续讲话，达到切换门槛后自然看向 Bob。
3. 右侧传来一次杯子碰撞声，speech activity 或稳定窗口不足，Lynn 不完整转头。
4. 画面外有人呼叫，Spatial 提供稳定方向；Reacquisition 批准后 Lynn 寻找一次，无人出现后回到原目标。
5. 两个人并排站在同一方向，系统报告方向明确但人物不明确，不随机认定说话者。
6. Lynn 正在播放 TTS，扬声器声音不触发 attention switch。
7. Ghost 执行舞蹈期间空间事件继续记录，但不控制电机；舞蹈结束后基于新状态恢复。
8. 当前 speaker track 短暂检测丢失，系统保持方向和注视一段时间，不立即跳回 neutral。
9. 固定波束实验开启后，目标释放或服务关闭会恢复默认 adaptive 配置。

## Risks and Mitigations

| 风险 | 缓解 |
|------|------|
| DoA 抖动导致机械摆头 | 稳定窗口、滞回、冷却、最小运动阈值 |
| TTS/音乐误触发 | playback gate、AEC 状态、speech activity、例外策略 |
| 头部运动改变坐标 | 姿态入模、运动期间冻结关联、运动后重新观测 |
| 同方向多人无法区分 | ambiguous 状态，不随机选择 |
| 固定波束配置错误降低质量 | preset、readback、A/B 测量、自动恢复 |
| Attention 请求互相抢占 | 单一 AttentionArbiter |
| DoA 服务故障影响聊天 | 完全可降级，ASR 不依赖 Spatial Listening |
| WiFi 时间不同步 | Lite 先验证；WiFi 使用时间戳和偏差估计 |

## Testing Strategy

### 纯逻辑测试

- 圆形角度平均和跨 `-π/π` 边界
- 稳定窗口、VAD 比例和置信度
- 候选 track 排序与 ambiguous 判定
- 状态机切换、滞回、冷却和释放
- AttentionArbiter 优先级与抢占
- playback / motion gate
- beam lifecycle 和恢复默认

### 仿真测试

- 录制 DoA + perception 时间序列回放
- 两人轮流、短噪声、同方向多人
- 视觉丢帧、DoA 缺帧、时间戳偏移
- Ghost 命令与声音注视冲突

### 实机测试

- 角度、距离、噪声、混响矩阵
- 头部静止与运动
- TTS、音乐和外部语音同时存在
- adaptive / fixed beam A/B
- 30 分钟稳定运行

## Implementation Notes

- 当前 SDK `get_DoA()` 返回角度范围和“左/前/右”的定义需要实机标定，不应只依赖注释。
- XVF3800 `DOA_VALUE_RADIANS` 返回两个值，SDK 已解释为 `(angle, speech_detected)`；第一阶段应同时记录原始 readback 便于核对固件行为。
- `HeadTracker` 按稳定 `track_id` 的演进归属 `visual-track-foundation`，本 feature 不重复实现。
- `Head._current_body_yaw` 是组件内部缓存，空间坐标服务需要可靠读取实际 body yaw；如果 SDK 没有直接 getter，需要建立统一姿态状态源。
- 当前 Motion Gate 主要保护视觉 presence event；空间听觉需独立 motion gate，但观测可以继续采样，动作请求应被冻结。
- Fixed beam 参数有两个方位和两个仰角值，具体通道语义必须参考 XVF3800 文档并实机 readback，不在 feature 阶段假定。
- Spatial Listening 应作为独立 service/provider 存在，不应写进 Listener 主循环或 Perceiver 摄像头线程。
- 该 feature 完成 Phase 2 后，`speaker-identity-fusion` 才应开始使用 DoA/track 证据。
