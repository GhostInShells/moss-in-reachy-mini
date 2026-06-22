# MVP Contracts

## Preconditions

- Visual Track 生命周期事件存在（`track_temporarily_lost` / `track_reappeared` / `track_ended`）。
- Spatial Listening 暴露 AttentionArbiter 与稳定方向 observation、active speaker track。

## Service Boundary

```text
PersonReacquisitionService
  set_interaction_target(target: InteractionTarget)
  clear_interaction_target(reason: str)
  on_track_event(event: VisualTrackEvent)
  on_spatial_event(event: SpatialEvent)
  cancel(intent_id: str)
  current_state() -> ReacquisitionState
```

服务**只**消费单调时间、事实事件和 policy，**不**调电机 API、**不**发自由文本 prompt。所有动作经 AttentionRequest，所有用户沟通经 Signal/事件由 Ghost 决定。

## Required Context Inputs

- current mode
- current channel state
- blocking command active
- TTS / music / performance active
- active speaker track（含 `ambiguous`）
- current Attention Arbiter owner
- face enrollment active

## Intent 创建规则（确定性）

创建 intent（自动模式）当且仅当：

- 存在 InteractionTarget，且
- target 对应的 track 产生 `track_temporarily_lost` 或 `track_ended`，且
- target.reason ∈ {active_speaker, conversation, explicit_follow}，且
- 当前无更高优先级 active speaker，且
- policy.can_create_intent(context, target) == True

**不**创建：仅因 FaceRecognizer 认识此人、普通 person_left、候选人物曾出现、对话已结束、目标已切换。

`ambiguous` 的 spatial 事件**不**作为强选目标的依据。

## Deterministic Outputs

服务只发：

```text
ReacquisitionIntentChanged
AttentionRequest
ReacquisitionResult
```

## MVP Search Steps

```text
hold
last_position
spatial_cue
local_glance
```

`explicit_scan` 排除在 MVP 外。

SearchPlanner 顺序：

1. `hold`：保持最后姿态，等视觉恢复（budget 内一段时间）。
2. `last_position`：提交 AttentionRequest(target=direction, 角度=最后 bbox/角度)。
3. `spatial_cue`：若 on_spatial_event 收到与 last_world_bearing 一致的稳定方向，提交 direction 注视。
4. `local_glance`：围绕最后方向一次小范围 scan_pattern（受 max_scan_span 限制）。

每步 record_result；匹配 track 出现 → 立即 reacquired 并 handoff（AttentionRequest target=track）。

## Budget

```text
SearchBudget
  max_duration: float         # 自动模式数秒级，实机定
  max_attention_moves: int    # 默认 1，必要时 +1 微调
  max_scan_span: float        # 弧度，小角度
  cooldown: float             # 失败后较长冷却
  expires_at: float           # intent 过期时间
```

`budget_for(mode, trigger)` 由 policy 按 mode 给出（home/default/show/...）。具体数值不写死。

## Result Semantics

- `reacquired`：获得有效 track（handoff 给 HeadTracker）。
- `cancelled`：intent 不再重要或被显式停止。
- `deferred`：opportunity 临时阻塞（intent 仍有效，等待）。
- `failed`：至少执行过一个 step 且预算耗尽。

**纯时间流逝永不产生 `failed`。**

自动模式 `failed` 默认不触发 Ghost，只释放目标。显式找人 `failed` 发事件让 Ghost 告知用户。

## State Machine（确定性）

见 FEATURE.md §State Machine。所有转移由（事实事件, 单调时间, policy）决定，可纯逻辑测试。

## Test Matrix

- 当前对话目标丢失（hold 期间视觉恢复 → reacquired）。
- 已认识旁观者丢失但非交互目标（不创建 intent）。
- 舞蹈 / enrollment / TTS / 另一位 active speaker 期间（deferred 或不创建）。
- hold 超时 → seeking_cue → spatial cue 出现 → orienting → reacquired。
- 无 cue + 有预算 → local_glance → 匹配 track → reacquired。
- 预算耗尽 → failed + cooldown。
- AttentionRequest 被高优抢占 → deferred/cancelled。
- `ambiguous` spatial 事件不触发强选。
- 多人在场，背景人物离开不创建 intent。
- track 仅抖动未 ended（temporarily_lost 窗口内）→ 不启动 scan。

## Completion Criteria（MVP）

- 上述测试矩阵全过（纯逻辑 + 回放）。
- 服务故障不影响 ASR、视觉、breathing。
- 自动模式不产生连续左右摆头（max_attention_moves 受限）。
- `person_not_found` 在新链路中不再被自动产生。