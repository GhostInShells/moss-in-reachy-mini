---
title: Person Reacquisition
status: draft
priority: P1
created: 2026-06-19
updated: 2026-07-01
depends:
- visual-track-foundation
- spatial-listening
milestone:
description: >-
  用交互意图、当前任务、声音线索和有限搜索预算，替代"认识的人一离开视野就找"的粗糙逻辑，让 Lynn 只在现实场景确有必要时重新获得交流对象。
---

# Person Reacquisition

## 目标

把"找人"重新定义为 **Person Reacquisition：重新获得仍然重要的交互对象**。自动行为短暂、克制、有证据、有预算；完整找人只在用户明确发起任务时进行。

## 实现状态（2026-07-01）

本文档描述的是长期蓝图（确定性 `PersonReacquisitionService` + Intent/Budget/OpportunityGate/AttentionArbiter 状态机）。当前**实际落地的是一个更轻的过渡实现——ghost 自主找人**，未建上述任何服务/状态机。

已落地：

- **Phase 0 完成**：`person_left` 描述改为纯第三人称客观事实（无祈使指令，避免模型把系统感知误当用户发话）；移除 shell 层"检到已知人离开就命令式扫视"的闭环（原 `_run_search`/`_synth_event`/`_send_signal` 全删）；`person_not_found` 不再由 `PresenceDetector` 计时器产生。
- **Ghost 自主重新捕获（替代确定性 Service 路线）**：不做专门的 `search_person` 命令（预设性太强、失去自主感）。改为让 ghost 用**现有**头部命令自己找：
  - 新增传感器查询命令 `can_see(name) -> bool`（`head.py`）——只读感知、不含行为策略，可作 `branch` 条件。
  - 全局 manifests 注入 `branch`/`condition` 原语（`.moss_ws/src/MOSS/manifests/channels.py`，单独 import，不引入 loop/sample/wait 等其余 extended 原语）。
  - `person_left` 的 `<vision>` 信号内嵌一段**可照抄的 branch one-shot 范例**：`set_idle('hold')` 锁姿态 → `head_move` 转向 → `sleep` 等稳 → `branch(can_see → start_tracking_face / 否则换方向继续)`，几轮没找到 `head_reset('breathing')` 回中位。找不找、找几轮、找到锁定/找不到放弃，全由 ghost 决定。`hold` 模式解决了"看完被呼吸拉回中位"的回正问题，无需新命令。
- **自运动误报修复**：机器人自己做动作扭头期间视觉走 `update_silent()`（不发事件）；运动→idle 边沿调用 `PresenceDetector.resume_after_motion()` 重置在世 track 的消失计时，消除"退出自运动瞬间突刺出假 `person_left`"（此前 bad case：跳舞/emotion 扭头后误报"某人暂时离开"）。

尚未实现（仍为本文档蓝图）：InteractionTarget/ReacquisitionIntent/SearchBudget 数据模型、Opportunity Gate、Attention Arbiter 优先级仲裁、确定性搜索状态机、多人边界与 active-speaker 优先、显式找人任务（`find_person`）、DoA/声纹证据链、场景 policy 表。当前"要不要找、找多久"完全交给 ghost 的实时判断，而非结构化预算。

## 为什么现在做

当前找人链路：

```text
已知人脸消失
  -> PresenceDetector.person_left（presence_detector.py:120）
  -> WakenState 告诉 Ghost"可以左右转头寻找"
  -> 15 秒后仍未出现 -> person_not_found（presence_detector.py:130）
```

把三个不同问题混在一起：

1. **视觉事实**：刚才的人暂时不在画面
2. **交互意图**：Lynn 是否仍在和这人交流
3. **行为决策**：现在是否适合转头找

"认识的人消失"≠"应该找"：Lynn 可能在跳舞/唱歌/回答别人/执行命令；对话可能已结束；人脸可能只是短暂遮挡；当前有另一位正在讲话；Show 现场观众频繁进出很正常。

## 多人场景：边界（正式决策）

- 多人在场时，**只有当前 interaction target 丢失才产生自动 reacquisition intent**。背景人物（包括认识的人）离开不触发。
- 当前有另一位 active speaker 正在讲话时，**不**为丢失目标发起搜索（active speaker attention 优先）。
- 找到后**按 track_id 重新绑定**，不恢复旧显示字符串。原 track 仍在 temporarily_lost 窗口 → 直接恢复；原 track 已 ended 但有强身份/情境确认 → 建新 EncounterBinding；只有外貌/位置相似 → 保留候选，不静默确认。
- 多人候选时主动询问，不静默选择（依赖 `conversational-person-acquaintance`）。

## Scope

### 负责

- 判断丢失人物是否仍是当前交互目标
- 区分短暂视觉丢失、离开视野、真正离场
- 综合最后位置、DoA、说话者 track、任务状态
- 申请有限的重新注视或搜索动作（经 Attention Arbiter）
- 搜索预算、冷却、取消、结果
- 自动重新捕获与显式找人任务

### 不负责

- 视觉 track 生成与生命周期（→ visual-track-foundation）
- DoA 稳定化和声音方向关联（→ spatial-listening）
- 人物真实姓名（→ conversational-person-acquaintance）
- 长期跨房间追踪
- 无人监督大范围巡航
- 因为一个人"认识"就持续监控其位置

## Design Index

- `design/README.md` — 文档索引与 spec 状态
- `design/mvp-contracts.md` — MVP intent/gate/budget/result 契约
- 当前人物离开事件：`src/framework/vision/presence_detector.py`
- 当前粗糙 Signal：`src/moss_in_reachy_mini/state/waken.py`
- 当前追踪丢失逻辑：`src/moss_in_reachy_mini/components/head_tracker.py`
- 共享视觉实体：`visual-track-foundation` feature
- DoA 与 Attention Arbiter：`spatial-listening` feature
- 情境人物和 PersonCard：`conversational-person-acquaintance` feature
- 主动交互：`proactive-interaction` feature

## Current Problems

### 1. PresenceDetector 擅自决定寻找语义

`person_not_found` 只是"person_left 后又过 15 秒"，不能证明：Lynn 已搜索过 / 仍有寻找意图 / 目标还在附近 / 现在适合动作。不该代表搜索结果。

### 2. WakenState 把事件描述写成行为建议

当前"Alice 离开了你的视野，你可以左右转动头部尝试重新找到他"会推动 LLM 在缺任务上下文时执行 head_move。视觉层只应报告事实。

### 3. HeadTracker 与 PresenceDetector 两套独立超时

- HeadTracker：2 秒回正，10 秒清 target（`head_tracker.py:27-29`）
- PresenceDetector：消失阈值后 left，再过 15 秒 not_found

两套状态互不知道是否在寻找，也不知道当前动作和对话状态。

### 4. 没有"交互目标"概念

已注册人脸 / 正在注视的人 / 刚才说话的人 / 用户要求找的人是不同概念。只有后三类可能产生 reacquisition intent。

## Key Decisions

### 1. "看不见"是事实，"要不要找"是策略

视觉层只产生 `track_temporarily_lost` / `track_reappeared` / `track_ended`。Reacquisition Service 根据交互状态决定是否行动。`person_not_found` 弃用为自动时间事件；新 `reacquisition_failed` 只能在确实执行了搜索计划且预算耗尽后产生。

### 2. 区分两种模式

**Automatic Reacquisition**（当前交流对象短暂丢失）：不经完整 LLM 推理；小范围、短时、最多一两次；优先等待/声音定位/最后位置；随时可被打断；失败后安静释放。

**Explicit Person Search**（用户明确"帮我找 Alice"）：正式任务；更大范围更长预算；可询问/转向多区/报告结果；受安全隐私场景边界限制。

两者不共用同一默认预算。

### 3. 自动重新捕获必须有 Reacquisition Intent

可创建 intent 的来源：

- 当前 active speaker track 暂时丢失
- 当前 AttentionTarget 暂时丢失
- 正在进行的对话明确指向该 PersonCard
- 用户明确要求继续看着/跟随某人
- 对方从画面外继续讲话或呼叫

**不**创建 intent：仅仅因为 FaceRecognizer 认识此人、普通 `person_left`、活动候选人物曾出现、对话已结束或目标已切换。

### 4. Opportunity Gate 判断现在能否找

每次动作前检查：

```text
允许：waken/可交互状态、Attention Arbiter 可授控制权、无 blocking command、
      无舞蹈/音乐主表演/录入、当前无更高优先级说话者、预算和冷却允许
禁止/延迟：face enrollment、dance/emotion/explicit head_move、正在回答另一位用户、
           safety event、asleep/shutdown、Show 关键表演段落
```

禁止时：intent 仍有效 → 短暂 defer；intent 已过期 → 静默取消。

### 5. 证据优先于扫描

按成本递增：

1. **Hold**：保持最后姿态，等视觉恢复
2. **Last Position**：看向最后 bbox/角度附近
3. **Spatial Cue**：听到目标方向声音，向该 DoA 请求注视
4. **Local Glance**：围绕最后方向一次小范围扫描
5. **Explicit Search Only**：用户明确任务才扩大范围

无新证据不连续左右摇头。

### 6. 搜索预算是结构化状态

```text
SearchBudget
  max_duration / max_attention_moves / max_scan_span / cooldown / expires_at
```

自动模式：总时长数秒级、1 次主动作（必要时 1 次微调）、围绕最后位置的小角度、失败后较长冷却。具体数值实机调节，feature 不写死。

### 7. 搜索行为通过 Attention Arbiter

Reacquisition Service 不直接控制电机，提交：

```text
AttentionRequest
  owner: person_reacquisition
  target: track | direction | scan_pattern
  priority / expires_at / interruptible: true
```

优先级：

```text
safety / explicit motion
  > active speaker
  > explicit person search
  > automatic reacquisition
  > proactive glance
  > breathing
```

### 8. 找到后重新绑定 track，不恢复旧显示字符串

见多人边界。Visual Track Foundation 决定 track 生命周期；Encounter Identity 决定人物绑定。

### 9. 失败是搜索计划结果，不是时间流逝

`reacquisition_failed` 只在：intent 曾被接受 ∧ 至少执行过一个 search step ∧ 预算耗尽或环境明确否定。自动模式失败通常不触发 Ghost，只释放目标；显式找人失败才告诉用户。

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
  track_id / person_id
  reason: active_speaker | conversation | explicit_follow | explicit_search
  importance / established_at / last_confirmed_at

ReacquisitionIntent
  id / target / mode(automatic|explicit) / trigger / state
  created_at / expires_at
  last_visual_position / last_world_bearing
  evidence[] / budget

SearchStep
  type: hold | last_position | spatial_cue | local_glance | explicit_scan
  target / started_at / ended_at / result

ReacquisitionResult
  status: reacquired | cancelled | deferred | failed
  track_id / person_id / reason / attempts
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

- 提供稳定 `track_id` 和 lost/reappeared/ended
- 不产生"应该寻找"建议
- 不实现搜索超时

### Spatial Listening

- 提供 active speaker track 和稳定方向
- 画面外声音可成为 reacquisition cue
- "无脸声音方向的一次寻找"由本 feature 规划；Spatial 只执行 attention target
- Spatial 报 `ambiguous` 时，本服务不据此强选目标

### Conversational Person Acquaintance

- 提供当前 PersonCard 和 EncounterBinding
- 人物姓名不是创建自动 intent 的充分条件
- 明确当前对话对象可提高 intent 重要度

### Speaker Identity Fusion

- 声纹可证明画面外声音可能来自目标人物
- 低置信度声纹只增加候选，不直接扩大搜索预算

### Proactive Interaction

- `person_left` 可用于调整氛围，不再附带寻找建议
- reacquisition 失败不默认触发主动搭话
- 主动 glance 优先级低于自动重新捕获

### Face Enrollment

- 进入录入状态暂停并取消自动 reacquisition
- 录入流程自管目标人脸，不复用搜索状态机

## Delivery Phases

### Phase 0：移除错误语义

- `person_left` 描述改为纯事实
- 停止 15 秒超时自动生成搜索语义
- `person_not_found` 标 deprecated
- 旧行为可配置回退，便于迁移

### Phase 1：Interaction Target 与无动作状态机（见 mvp-contracts.md）

- 建 InteractionTarget / Intent / Budget 模型
- 接入 track lost/reappeared/ended
- 接入 mode、blocking motion、music、enrollment 状态
- 只记录 would-search 决策，不驱动电机
- 日志验证何时应找/不应找

### Phase 2：自动重新捕获

- 接入 Attention Arbiter
- 实现 hold、last position、一次 local glance
- 接入 Spatial cue
- 找到后 handoff 给 HeadTracker
- 抢占、取消、冷却、预算

### Phase 3：显式找人任务

- 增加 `find_person(person_ref)` 高层命令
- 更大但有限的扫描范围
- 查询结果、取消、用户反馈
- 未明确授权不跨空间持续追踪

### Phase 4：身份和声音增强

- 用 EncounterBinding 恢复情境人物
- 用强身份作高置信度重绑定证据
- 用 Speaker Identity 声纹 evidence
- 多人候选主动询问，不静默选择

## MVP

只实现自动重新捕获：

- 当前 interaction target 的短暂丢失
- Opportunity Gate
- hold + last position + 一次 local glance
- Attention Arbiter
- 小预算、可抢占、冷却
- 找到后恢复视觉跟踪
- 找不到静默释放

**不**含：用户显式大范围找人、声纹、WiFi 特殊适配、跨房间搜索、长期人员监控。

## Acceptance Scenarios

1. 正与 Alice 对话时 Alice 被短暂遮挡，Lynn 保持注视；Alice 恢复后继续交流。
2. Alice 向画面右侧移动并暂时离开，最后位置和 DoA 都指向右侧，Lynn 只做一次小范围转向并重新获得她。
3. 认识的 Bob 从背景经过后离开，但不是当前交互目标，Lynn 不寻找。
4. Lynn 正在跳舞，当前目标离开画面；搜索 intent 延迟，舞蹈结束时若意图已过期则取消。
5. 当前 Alice 丢失，但 Bob 正在正面讲话；Bob 的 active speaker attention 优先，Lynn 不找 Alice。
6. Show 表演中观众频繁进出画面，不产生自动搜索。
7. 自动尝试一次仍未找到目标，Lynn 停止并恢复当前活动，不反复左右摆头。
8. 用户明确"帮我找 Alice"，系统创建显式任务；找不到向用户报告，不静默失败。
9. Face enrollment 开始时，已有 reacquisition intent 被取消，录入流程独占视觉目标。
10. 只有视觉检测抖动而 track 尚未 ended 时，不启动扫描动作。
11. 多人在场，背景人物离开不触发 intent；只有当前交互目标丢失才触发。

## Testing Strategy

### 纯逻辑

- intent 创建和拒绝条件
- opportunity gate
- 状态机、预算、过期、冷却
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
- 多次失败后冷却
- 搜索动作自然度和机械摆头频率

## Implementation Notes

- `PresenceDetector.person_not_found`（`presence_detector.py:130`）当前没记录实际搜索动作，不能复用为新结果事件。
- HeadTracker 的 2 秒 hold 和回正动画可保留为底层伺服行为，但 10 秒清 target（`head_tracker.py:29`）应与 Reacquisition Service 的 intent 生命周期协调。
- `suppress_track_lost()`（`head_tracker.py:44`）当前只是布尔门控；后续由 Attention Arbiter 和 Opportunity Gate 替代其策略职责。
- 自动重新捕获不需 LLM 逐步决定；显式找人可由 Ghost 发起，但搜索执行仍由确定性服务完成。
- "画面外有人呼叫时转向声音"在 Spatial Listening 只提供空间 observation 和执行器，搜索意图与预算归本 feature。