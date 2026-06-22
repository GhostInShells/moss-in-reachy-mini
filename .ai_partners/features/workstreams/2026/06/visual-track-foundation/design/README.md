# Visual Track Foundation Design

## Documents

- `data-contracts.md` — 共享视觉 track 模型与生命周期语义（Position / VisualTrack / 事件）
- `phase-1-implementation.md` — Phase 1 实现规格，可直接进入开发

## Spec Status

- **Phase 1**：已可开发。覆盖 `track_id` 暴露、embedding tiebreaker、HeadTracker `isalpha` 移除、阈值 per-mode 注入、兼容迁移。
- **Phase 2**（生命周期事件、PresenceDetector 迁移、snapshot/query 接口）：在 Phase 1 契约对现有 Perceiver 测试验证通过后再细化。
- **Phase 3**（HeadTracker 全面按 track_id、消费者迁移）：依赖 Phase 2 事件 API。

## 与现有代码的对应

| 现有 | 文件 | 本 feature 改动 |
|------|------|----------------|
| `Position` 无 track_id | `src/framework/vision/models.py:9` | 增字段 + 兼容属性 |
| `FaceTracker.update` 不暴露 tid | `src/framework/vision/perceiver.py:33` | 返回 track_id + embedding tiebreak |
| `get_position_by_track_name` | `src/framework/vision/models.py:61` | 新增 `get_position_by_track_id` |
| `HeadTracker.set_target_track_name` isalpha 门 | `src/moss_in_reachy_mini/components/head_tracker.py:52` | 移除门 + 新增 `set_target_track_id` |
| `PresenceDetector.replace_id` | `src/framework/vision/presence_detector.py:77` | Phase 2 删除 |
| `Perceiver._loop` 构建 Position | `src/framework/vision/perceiver.py:288` | 写入 track_id 等新字段 |