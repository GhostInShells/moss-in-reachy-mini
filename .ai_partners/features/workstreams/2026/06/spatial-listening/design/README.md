# Spatial Listening Design

## Documents

- `lite-phase-0-1.md` — Lite Phase 0 测量 + Phase 1 只观察实现规格

## Spec Status

- **Phase 0/1**：已可开发（测量 + 只观察，不动电机）。
- Phase 2（听觉注视闭环 / AttentionArbiter）：依赖 Phase 1 测得的可信数据与 `visual-track-foundation` Phase 1 的 `track_id`，落地前需补 Phase 2 spec。
- Phase 3（固定波束）：必须从 Phase 1/2 实测数据写，不预设参数。
- Phase 5（WiFi 传输）：Phase 2 完成后再写。

## 模块落点（Phase 1 起）

```text
src/moss_in_reachy_mini/spatial/
  contracts.py       # SpatialAudioSample / SpatialAudioObservation / ActiveSpeakerTrack 等
  lite_source.py     # LiteSpatialAudioSource，轮询 get_DoA()
  stabilizer.py      # 圆形统计 / 稳定窗口 / ambiguous 判定
  service.py         # SpatialListeningService（Phase 2 起含状态机 + AttentionRequest）
  arbiter.py         # AttentionArbiter（Phase 2）
  beam.py            # BeamController（Phase 3）
```

Phase 1 只实现 `contracts.py` / `lite_source.py` / `stabilizer.py` + 一个诊断脚本。

## 依赖前置

- `visual-track-foundation` Phase 1 完成（`track_id` 可用）——关联方向到 track 时用 `track_id`，不用 name。
- ReSpeaker 固件 2.1.0+，`get_DoA()` 可读。