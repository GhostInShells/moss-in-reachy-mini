# Conversational Person Acquaintance Design

## Documents

- `phase-1-explicit-binding.md` — Encounter 状态与显式身份绑定/纠错实现规格

## Spec Status

- **Phase 1**：可在 `visual-track-foundation` Phase 1 完成后开始。覆盖 Encounter/PersonCard/EncounterBinding 模型、用户显式确认与纠错、context 渲染。
- Phase 2（自然语言介绍事件抽取）：Phase 1 显式绑定模型验证后再细化。
- Phase 3（主动消歧 / 人物记忆）：依赖 Phase 2，且"挥手确认"依赖独立的手势↔face 关联 feature。
- Phase 4（多模态增强）：依赖 spatial-listening 与 speaker-identity-fusion。

## 模块落点（Phase 1 起）

```text
src/moss_in_reachy_mini/identity/
  contracts.py        # Encounter / PersonRef / PersonCard / EncounterBinding / IdentityEvidence
  repository.py       # encounter 持久化（runtime/encounters/<scope>/）
  service.py          # EncounterIdentityService
  context.py          # get_person_context / context_messages 渲染
```

Ghost 调用入口：通过 channel/command 暴露 `observe_people` / `confirm_identity` / `correct_identity` / `remember_person_fact` / `forget_encounter_person` / `get_person_context`。

## 依赖前置

- `visual-track-foundation` Phase 1：`Position.track_id` 稳定可用。
- 陌生人生命周期：Perceiver 事件（appeared/left）需可达（见 Implementation Notes，可能需新增不触发 Ghost 的内部事件通路）。