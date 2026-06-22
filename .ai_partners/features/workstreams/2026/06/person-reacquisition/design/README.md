# Person Reacquisition Design

## Documents

- `mvp-contracts.md` — 确定性 intent / gate / budget / result 契约（MVP 自动重新捕获）

## Spec Status

- **MVP 契约**：已定义，可作为 Phase 1 实现目标。
- 文件级实现：在 Attention Arbiter（`spatial-listening` Phase 2）与 visual track 生命周期 API（`visual-track-foundation` Phase 2）存在后最终落地。
- Phase 3（显式找人任务）：MVP 验证后补 spec。

## 模块落点

```text
src/moss_in_reachy_mini/reacquisition/
  contracts.py     # InteractionTarget / ReacquisitionIntent / SearchStep / ReacquisitionResult / SearchBudget
  policy.py        # ReacquisitionPolicy（mode → can_create_intent / can_execute_now / budget_for）
  planner.py       # SearchPlanner（hold/last_position/spatial_cue/local_glance）
  service.py       # PersonReacquisitionService（状态机）
```

## 依赖前置

- `visual-track-foundation` Phase 2：track lost/reappeared/ended 事件。
- `spatial-listening` Phase 2：AttentionArbiter + 稳定方向 observation + active speaker track。
- `conversational-person-acquaintance`（可选，Phase 4 才用 PersonCard/EncounterBinding）。

MVP 若 track 事件未就绪，可先用 `PresenceDetector` 的 person_left + HeadTracker 暂时丢失信号做最小闭环，但 `person_not_found` 不得作为结果事件。