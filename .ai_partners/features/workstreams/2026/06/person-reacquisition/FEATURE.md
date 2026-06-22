---
title: Person Reacquisition
status: draft
priority: P1
created: 2026-06-19
updated: 2026-06-19
depends:
- visual-track-foundation
- spatial-listening
milestone:
description: >-
  用交互意图、当前任务、声音线索和有限搜索预算，替代“认识的人一离开视野就找”的粗糙逻辑，让 Lynn 只在现实场景确有必要时重新获得交流对象。
---

# Person Reacquisition

## Motivation

当前找人链路是：

```text
已知人脸消失
  -> PresenceDetector.person_left
  -> WakenState 告诉 Ghost“可以左右转头寻找”
  -> 15 秒后仍未出现
  -> person_not_found
```

这套逻辑把三个不同问题混在一起：

1. **视觉事实**：刚才的人暂时不在画面中
2. **交互意图**：Lynn 是否仍在和这个人交流
3. **行为决策**：现在是否适合转头寻找

“认识的人消失”并不意味着“应该找”：

- Lynn 可能正在跳舞、唱歌、回答别人或执行用户命令
- 对话可能已经自然结束
- 人脸可能只是短暂遮挡或检测丢帧
- 当前有另一位正在讲话的人
- Show 现场普通观众频繁进出画面很正常

本 feature 将“找人”重新定义为 **Person Reacquisition：重新获得仍然重要的交互对象**。自动行为应短暂、克制、有证据、有预算；完整找人只在用户明确发起任务时进行。

## Scope Boundary

### 本 feature 负责

- 判断丢失人物是否仍是当前交互目标
- 区分短暂视觉丢失、离开视野和真正离场
- 综合最后位置、DoA、说话者 track 和任务状态
- 申请有限的重新注视或搜索动作
- 搜索预算、冷却、取消和结果
- 自动重新捕获与显式找人任务

### 本 feature 不负责

- 视觉 track 的生成与生命周期
- DoA 稳定化和声音方向关联
- 人物真实姓名判断
- 长期跨房间追踪
- 无人监督的大范围巡航
- 因为一个人“认识”就持续监控其位置

## Design Index

- Design entry: `design/README.md`
- MVP contracts: `design/mvp-contracts.md`
- 当前人物离开事件：`src/framework/vision/presence_detector.py`
- 当前粗糙 Signal：`src/moss_in_reachy_mini/state/waken.py`
- 当前追踪丢失逻辑：`src/moss_in_reachy_mini/components/head_tracker.py`
- 共享视觉实体：`visual-track-foundation` feature
- DoA 与 Attention Arbiter：`spatial-listening` feature
- 情境人物和 PersonCard：`conversational-person-acquaintance` feature
- 主动交互：`proactive-interaction` feature

## Current Problems

### 1. PresenceDetector 擅自决定了寻找语义

`person_not_found` 当前只是“person_left 后又过了 15 秒”，并不能证明：

- Lynn 已经搜索过
- 当前仍有寻找意图
- 目标还在附近
- 现在适合执行动作

因此它不应该代表搜索结果。

### 2. WakenState 把事件描述写成行为建议

当前：

```text
“Alice 离开了你的视野，你可以左右转动头部尝试重新找到他”
```

这会推动 LLM 在缺少任务上下文时执行 head_move。视觉层应该只报告事实，不能默认建议找人。

### 3. HeadTracker 与 PresenceDetector 使用两套独立超时

- HeadTracker：2 秒后回正，10 秒后清 target
- PresenceDetector：消失阈值后 left，再过 15 秒 not_found

两套状态不知道彼此是否正在寻找，也不知道当前动作和对话状态。

### 4. 当前没有“交互目标”概念

已注册人脸、正在注视的人、刚才说话的人、用户要求寻找的人是不同概念。只有后面三类可能产生 reacquisition intent。

## Key Decisions

### 1. “看不见”是事实，“要不要找”是策略

视觉层只产生：

```text
track_temporarily_lost
track_reappeared
track_ended
```

Reacquisition Service 根据交互状态决定是否行动。

`person_not_found` 将被弃用为自动时间事件。新的 `reacquisition_failed` 只能在确实执行了搜索计划且预算耗尽后产生。

### 2. 明确区分两种模式

#### Automatic Reacquisition

用于当前交流对象短暂丢失：

- 不经过完整 LLM 推理
- 小范围、短时、最多一次或两次
- 优先等待、声音定位和最后位置
- 随时可被更高优先级任务打断
- 失败后安静释放，不反复提醒

#### Explicit Person Search

用户明确说“帮我找 Alice”：

- 是一个正式任务
- 可使用更大搜索范围和更长预算
- 可以询问、转向多个区域、报告结果
- 仍受安全、隐私和场景边界限制

两者不能共用同一默认预算。

### 3. 自动重新捕获必须有 Reacquisition Intent

只有以下来源可以创建 intent：

- 当前 active speaker track 暂时丢失
- 当前 AttentionTarget 暂时丢失
- 正在进行的对话明确指向该 PersonCard
- 用户明确要求继续看着或跟随某人
- 对方从画面外继续讲话或呼叫

以下情况不创建 intent：

- 仅仅因为 FaceRecognizer 认识此人
- 普通 `person_left`
- 活动候选人物曾经出现在画面
- 对话已结束或当前目标已切换

### 4. 使用 Opportunity Gate 判断现在能否找

每次动作前检查：

```text
允许：
  waken / 可交互状态
  Attention Arbiter 可授予控制权
  无 blocking command
  无舞蹈、音乐主表演或录入流程
  当前没有更高优先级说话者
  搜索预算和冷却允许

禁止或延迟：
  face enrollment
  dance / emotion / explicit head_move
  正在回答另一位用户
  safety event
  asleep / shutdown
  Show 的关键表演段落
```

禁止时不是立即失败，而是：

- intent 仍有效：短暂 defer
- intent 已过期：静默取消

### 5. 证据优先于扫描

重新捕获策略按成本递增：

1. **Hold**：保持最后姿态，等待视觉恢复
2. **Last Position**：看向最后 bbox/角度附近
3. **Spatial Cue**：若听到目标方向的声音，向该 DoA 请求注视
4. **Local Glance**：围绕最后方向做一次小范围扫描
5. **Explicit Search Only**：用户明确任务时才扩大范围

无新证据时不做连续左右摇头。

### 6. 搜索预算是结构化状态

```text
SearchBudget
  max_duration
  max_attention_moves
  max_scan_span
  cooldown
  expires_at
```

自动模式建议：

- 总时长数秒级
- 1 次主动作，必要时 1 次微调
- 围绕最后位置的小角度范围
- 失败后较长冷却

具体数值必须实机调节，feature 不提前写死。

### 7. 搜索行为通过 Attention Arbiter

Reacquisition Service 不直接控制电机。它提交：

```text
AttentionRequest
  owner: person_reacquisition
  target: track | direction | scan_pattern
  priority
  expires_at
  interruptible: true
```

优先级建议：

```text
safety / explicit motion
  > active speaker
  > explicit person search
  > automatic reacquisition
  > proactive glance
  > breathing
```

### 8. 找到后重新绑定 track，而不是恢复旧显示字符串

重新出现时：

- 原 track 尚在 temporarily_lost 窗口：直接恢复
- 原 track 已 ended，但有强身份/情境确认：建立新的 Encounter Binding
- 只有外貌或位置相似：保留候选，不静默确认

Visual Track Foundation 决定 track 生命周期；Encounter Identity 决定人物绑定。

### 9. 失败是搜索计划结果，不是时间流逝

只有满足以下条件才产生：

```text
reacquisition_failed
  intent 曾被接受
  至少执行过一个 search step
  预算已耗尽或环境明确否定
```

自动模式失败通常不需要触发 Ghost，只释放目标。显式找人任务失败才需要告诉用户。

### 10. 场景策略可配置

| 场景 | 自动重新捕获 | 显式找人 |
|------|-------------|---------|
| home | 温和允许 | 允许有限范围 |
| default | 允许当前交流对象 | 允许 |
| show 表演中 | 默认禁止 | 延迟到段落结束或拒绝 |
| show 会面/交流 | 允许，预算较小 | 允许 |
| live_stream | 通常禁止找线下人物 | 按明确命令 |
| face enrollment | 禁止 | 禁止直到流程结束 |

Mode 只提供 policy，不自己实现搜索。

## Proposed Data Model

```text
InteractionTarget
  target_type: track | person
  track_id
  person_id
  reason: active_speaker | conversation | explicit_follow | explicit_search
  importance
  established_at
  last_confirmed_at

ReacquisitionIntent
  id
  target
  mode: automatic | explicit
  trigger
  state
  created_at / expires_at
  last_visual_position
  last_world_bearing
  evidence[]
  budget

SearchStep
  type: hold | last_position | spatial_cue | local_glance | explicit_scan
  target
  started_at / ended_at
  result

ReacquisitionResult
  status: reacquired | cancelled | deferred | failed
  track_id
  person_id
  reason
  attempts
```

## State Machine

```text
inactive
  -> pending
       ├─ visual returns -> reacquired
       ├─ opportunity blocked -> deferred
       ├─ intent expires -> cancelled
       └─ opportunity allowed -> holding
              ├─ visual returns -> reacquired
              └─ hold timeout -> seeking_cue
                     ├─ spatial cue -> orienting
                     ├─ no cue + budget -> local_glance
                     └─ no budget -> failed
                            │
              orienting / local_glance
                     ├─ matching track -> reacquired
                     ├─ preempted -> deferred/cancelled
                     └─ budget exhausted -> failed
```

状态机只消费单调时间、事实事件和 policy，便于确定性测试。

## Proposed Architecture

```text
Visual Track Foundation
  └─ track lost / reappeared / ended

Spatial Listening
  └─ active speaker track / stable direction

Encounter Identity
  └─ PersonCard / Encounter Binding

Task & Mode Context
  └─ blocking motion / performance / enrollment / conversation target
                         │
                         ▼
              PersonReacquisitionService
                ├─ intent manager
                ├─ opportunity gate
                ├─ search planner
                └─ budget / cooldown
                         │
                         ▼
                  Attention Arbiter
                         │
                         ▼
              orient controller / HeadTracker
```

## Suggested Interfaces

```text
PersonReacquisitionService
  set_interaction_target(target)
  clear_interaction_target(reason)
  on_track_event(event)
  on_spatial_event(event)
  request_explicit_search(person_ref)
  cancel_search(intent_id)
  current_state()

ReacquisitionPolicy
  can_create_intent(context, target)
  can_execute_now(context, intent)
  budget_for(mode, trigger)

SearchPlanner
  next_step(intent, observations)
  record_result(step, result)
```

## Integration Rules

### Visual Track Foundation

- 提供 stable `track_id` 和 lost/reappeared/ended
- 不产生“应该寻找”的建议
- 不实现搜索超时

### Spatial Listening

- 提供 active speaker track 和稳定方向
- 画面外声音可成为 reacquisition cue
- “无脸声音方向的一次寻找”由本 feature 规划；Spatial 只执行 attention target

### Conversational Person Acquaintance

- 提供当前 PersonCard 和 Encounter Binding
- 人物姓名不是创建自动 intent 的充分条件
- 明确的当前对话对象可以提高 intent 重要度

### Speaker Identity Fusion

- 声纹可证明画面外声音可能来自目标人物
- 低置信度声纹只增加候选，不直接扩大搜索预算

### Proactive Interaction

- `person_left` 可用于调整氛围，但不再附带寻找建议
- reacquisition 失败不会默认触发主动搭话
- 主动 glance 的优先级低于自动重新捕获

### Face Enrollment

- 进入录入状态时暂停并取消自动 reacquisition
- 录入流程自身管理目标人脸，不复用搜索状态机

## Delivery Phases

### Phase 0：移除错误语义

- 将 `person_left` 描述改为纯事实
- 停止用 15 秒超时自动生成搜索语义
- 将 `person_not_found` 标记为 deprecated
- 保持旧行为可配置回退，便于迁移

### Phase 1：Interaction Target 与无动作状态机

- 建立 InteractionTarget / Intent / Budget 模型
- 接入 track lost/reappeared/ended
- 接入 mode、blocking motion、music、enrollment 状态
- 只记录 would-search 决策，不驱动电机
- 用日志验证何时应找、何时不应找

### Phase 2：自动重新捕获

- 接入 Attention Arbiter
- 实现 hold、last position 和一次 local glance
- 接入 Spatial cue
- 找到后 handoff 给 HeadTracker
- 实现抢占、取消、冷却和预算

### Phase 3：显式找人任务

- 增加 `find_person(person_ref)` 高层命令
- 支持更大但有限的扫描范围
- 支持查询结果、取消和用户反馈
- 未明确授权时不进行跨空间持续追踪

### Phase 4：身份和声音增强

- 使用 Encounter Binding 恢复情境人物
- 使用强身份作为高置信度重绑定证据
- 使用 Speaker Identity 的声纹 evidence
- 多人候选时主动询问，不静默选择

## MVP

MVP 只实现自动重新捕获：

- 当前 interaction target 的短暂丢失
- Opportunity Gate
- hold + last position + 一次 local glance
- Attention Arbiter
- 小预算、可抢占、冷却
- 找到后恢复视觉跟踪
- 找不到后静默释放

MVP 不包含：

- 用户显式大范围找人
- 声纹
- WiFi 特殊适配
- 跨房间搜索
- 长期人员监控

## Acceptance Scenarios

1. 正在与 Alice 对话时 Alice 被短暂遮挡，Lynn 保持注视；Alice 很快恢复后继续交流。
2. Alice 向画面右侧移动并暂时离开，最后位置和 DoA 都指向右侧，Lynn 只做一次小范围转向并重新获得她。
3. 认识的 Bob 从背景经过后离开，但不是当前交互目标，Lynn 不寻找。
4. Lynn 正在跳舞，当前目标离开画面；搜索 intent 被延迟，舞蹈结束时若意图已过期则取消。
5. 当前 Alice 丢失，但 Bob 正在正面讲话；Bob 的 active speaker attention 优先，Lynn 不找 Alice。
6. Show 表演中观众频繁进出画面，不产生自动搜索。
7. 自动尝试一次仍未找到目标，Lynn 停止并恢复当前活动，不反复左右摆头。
8. 用户明确说“帮我找 Alice”，系统创建显式任务；找不到时向用户报告，而不是静默失败。
9. Face enrollment 开始时，已有 reacquisition intent 被取消，录入流程独占视觉目标。
10. 只有视觉检测抖动而 track 尚未 ended 时，不启动扫描动作。

## Testing Strategy

### 纯逻辑

- intent 创建和拒绝条件
- opportunity gate
- 状态机、预算、过期和冷却
- 高优任务抢占
- automatic 与 explicit policy
- reacquired / cancelled / failed 语义

### 回放

- track lost/reappeared 时间序列
- 当前说话者切换
- DoA 有/无/冲突
- 舞蹈、音乐、TTS、enrollment 状态
- 两人位置交换和候选歧义

### 实机

- 遮挡、走出视野、从侧面继续说话
- 当前人物与背景人物同时存在
- 任务执行期间目标离开
- 多次失败后的冷却
- 搜索动作自然度和机械摆头频率

## Implementation Notes

- `PresenceDetector.person_not_found` 当前没有记录实际搜索动作，不能复用为新结果事件。
- HeadTracker 的 2 秒 hold 和回正动画可保留为底层伺服行为，但 10 秒清目标应与 Reacquisition Service 的 intent 生命周期协调。
- `suppress_track_lost()` 当前只是布尔门控；后续应由 Attention Arbiter 和 Opportunity Gate 替代其策略职责。
- 自动重新捕获不需要 LLM 逐步决定；显式找人任务可由 Ghost 发起，但搜索执行仍由确定性服务完成。
- “画面外有人呼叫时转向声音”在 Spatial Listening 中只提供空间 observation 和执行器，搜索意图与预算归本 feature。
