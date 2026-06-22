# Gesture Face Association Design

## Documents

- `phase-1-implementation.md` — Phase 1 挥手归属实现规格

## Spec Status

- **Phase 1**：已可开发。依赖 `visual-track-foundation` Phase 1（`Position.track_id` + 像素 `bbox`）。
- Phase 2（指向手势）：Phase 1 关联模型验证后再细化。
- Phase 3（多手多脸并行 / 鲁棒性）：Phase 2 后。

## 模块落点

```text
src/framework/vision/
  gesture_backend.py        # GestureDetection 数据契约 + detect_events() 协议
  gesture_associator.py     # GestureFaceAssociator（纯函数，手↔脸空间关联）
  wave_detector.py          # 暴露挥手手位置（改 detect 返回）

src/moss_in_reachy_mini/state/
  waken.py                  # user_waving Signal 映射演进为带归属描述
```

`GestureFaceAssociator` 是纯逻辑（输入手位置 + face positions，输出 `GestureEvent`），便于单测与回放。

## 依赖前置

- `visual-track-foundation` Phase 1：`Position.track_id` 与像素 `bbox` 可用。
- WaveDetector 模型已能加载（`hand_landmarker.task`，`wave_detector.py:12`）。
- 无需 spatial-listening / acquaintance 即可独立交付 Phase 1；归属事件供它们消费。