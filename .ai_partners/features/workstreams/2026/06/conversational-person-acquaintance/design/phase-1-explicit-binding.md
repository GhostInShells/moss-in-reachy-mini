# Phase 1 Explicit Binding Spec

## Objective

让 Lynn 记住用户**显式确认**的现场姓名与事实，并绑到视觉 `track_id`。不依赖自动语言抽取、声纹、DoA。

## Preconditions

- `visual-track-foundation` Phase 1 完成（`Position.track_id` 可用）。
- 陌生人 appeared/left 事件可被本服务消费（见下"事件接入"）。

## Non-Goals

- 不做自动自我介绍抽取（Phase 2）。
- 不用声纹/DoA 证据。
- 不持久化人脸 embedding。
- 不自动长期保存 PersonCard。
- 不做手势归属（依赖独立 feature）。

## Models

`src/moss_in_reachy_mini/identity/contracts.py` 实现：

```text
Encounter
  id / scope / started_at / ended_at / status / visible_track_ids[]

PersonRef
  person_id / canonical_name / aliases[]

PersonCard
  person_id / canonical_name / aliases[] / preferred_address
  role / organization / expertise[] / notes[]
  memory_scope: encounter (默认)

EncounterBinding
  encounter_id / track_id / person_id
  state: candidate | probable | confirmed | rejected
  evidence_ids[] / established_at / last_confirmed_at
  allow_direct_address

IdentityEvidence
  id / type / source_utterance / source_actor / target_hint
  observed_at / weight / revoked_by
```

Phase 1 证据类型仅：

```text
user_confirmation
user_correction
explicit_command
```

`target_hint` 在 Phase 1 只接受：`track_id` / `left|center|right` / `current_gaze`（手势归属不可用，见 FEATURE 多人边界）。

## 事件接入

Phase 1 需要陌生人 appeared/left。当前 `WakenState` 过滤陌生人 left/not_found Signal。两种方案二选一：

1. **优选**：让 `EncounterIdentityService` 直接订阅 Perceiver 的 `PresenceEvent`（或 visual-track-foundation Phase 2 的 `track_started/ended`），不经 Ghost Signal。
2. **回退**：新增不触发 Ghost 推理的内部事件通路。

Phase 1 先用方案 1（直接消费 `Perceiver.drain_events()` 或其 Phase 2 事件总线），避免改 mindflow Signal 语义。

## Storage

专用 encounter repository：

```text
.moss_ws/runtime/encounters/<session_scope>/
```

- 活动 encounter 可持久化以便重启恢复。
- 视觉绑定在引用的 track ended 后失效（EncounterBinding 标 rejected，PersonCard 保留按 memory_scope）。
- PersonCard 默认 `encounter` scope，不写 SimpleMemory / FaceRecognizer。

## Commands（Ghost 入口）

```text
observe_people()
  -> 当前 track 列表 + 位置 + 现有绑定 + allow_direct_address

confirm_identity(track_id, name, preferred_address?)
  -> 建/更新 PersonCard + EncounterBinding(state=confirmed) + user_confirmation 证据
  -> 同一 encounter 内同 person_id 不允许绑两个可见 track（除非显式同名）

correct_identity(track_id, name)
  -> 旧 binding 标 rejected + 撤销证据 + 新建 binding + user_correction 证据

remember_person_fact(track_id, fact)
  -> 追加 PersonCard.notes（对方主动公开的职位/擅长等）

get_person_context(track_id)
  -> {display_label, person_id?, canonical_name?, allow_direct_address, confidence, facts[]}

forget_encounter_person(person_id)
  -> 删除 PersonCard 与相关 binding/证据
```

`confirm_identity` / `correct_identity` 必须接收 `track_id`（来自 visual-track-foundation），不接收裸姓名做匹配。

## Context

`context.py` 渲染**只**含可见 track 与 confirmed/probable 绑定，对未确认候选显式标注"不要直接称呼姓名"。位置描述从 `Perception.positions` 的 bbox/center 生成 left/center/right。

示例输出见 FEATURE.md Context Strategy。

## Confidence（Phase 1）

Phase 1 只有用户显式操作，置信度规则简化：

- `confirm_identity` → `confirmed`，`allow_direct_address=True`
- `correct_identity` → 旧 binding `rejected`，新 binding `confirmed`
- `record`（Phase 2 起的自动证据）才引入 probable/candidate 区分；Phase 1 不产生低于 confirmed 的自动绑定

## Tests

- 确认/纠错/撤销闭环。
- 两个同名 PersonCard 保持独立（不同 person_id）。
- track ended → EncounterBinding 失效，PersonCard 按 scope 保留。
- **不**写 FaceRecognizer、不写 SimpleMemory。
- context 不称呼未确认的人。
- `confirm_identity` 拒绝把同一 person_id 同时绑两个可见 track。
- 3 人同框，各自独立绑定互不串扰。

## Completion Criteria

- 用户可识别画面中两人并纠正一次错误绑定。
- Lynn 在 encounter 内保留姓名与事实。
- 视觉 track 变化**永不**修改永久人脸身份。
- 陌生人生命周期事件能驱动 encounter 进入/离开（方案 1 接通）。
- context 输出格式稳定，可被 Ghost 直接消费。