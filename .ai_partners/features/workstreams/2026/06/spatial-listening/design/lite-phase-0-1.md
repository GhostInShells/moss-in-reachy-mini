# Lite Phase 0/1 Implementation Spec

## Objective

Phase 0：测量并标定 ReSpeaker DoA 与姿态坐标关系，产出测量报告与配置默认值。
Phase 1：在不移动电机的前提下，发布稳定、带时间戳的 DoA observation，并与视觉 track 做离线/在线关联，证明数据可信。

两个 phase 合并描述，因为 Phase 1 的实现就是 Phase 0 测量工具的固化。

## Preconditions

- `visual-track-foundation` Phase 1 完成（`Position.track_id` 可用）。
- Reachy Mini Lite ReSpeaker 固件兼容 `get_DoA()`（2.1.0+）。

## Non-Goals

- 不自动转头（无 AttentionRequest 驱动电机）。
- 不改固定波束参数。
- 不做声纹。
- 不做 WiFi DoA 传输。

## Proposed Modules

```text
src/moss_in_reachy_mini/spatial/
  contracts.py       # 数据契约
  lite_source.py     # LiteSpatialAudioSource
  stabilizer.py      # DoAStabilizer
```

诊断脚本：`scripts/spatial_record.py`（或 moss 诊断命令）。

## Output Contract

使用 FEATURE.md 中的 `SpatialAudioSample` 与 `SpatialAudioObservation`。Lite 模式所有时间戳用 `time.monotonic()`。

```python
@dataclass(frozen=True)
class SpatialAudioSample:
    timestamp: float              # monotonic
    local_angle_rad: float
    speech_detected: bool
    source_device: str            # "lite_respeaker"
    head_yaw: float
    body_yaw: float

@dataclass(frozen=True)
class SpatialAudioObservation:
    window_started_at: float
    windowEnded_at: float
    stable_angle_rad: float
    angular_variance: float
    speech_ratio: float
    confidence: float
    world_bearing: Optional[float]  # 需 head/body yaw 时才填
    ambiguous: bool                 # 角度方差超阈或样本不足时 True
```

## LiteSpatialAudioSource

```text
class LiteSpatialAudioSource:
    start()
    samples() -> Iterator[SpatialAudioSample]   # 轮询 mini.media.get_DoA()
    capabilities() -> dict
```

- 轮询频率：可配，默认 ~20 Hz。
- `get_DoA()` 返回 None 或异常时跳过并计数，不抛出。
- head_yaw / body_yaw 从统一姿态状态源读取；Phase 1 若无可靠 body yaw getter，记录为 0 并在报告里标注。
- 采样不影响 `audio_capture` 的 PCM 消费。

## DoAStabilizer

```text
class DoAStabilizer:
    push(sample: SpatialAudioSample)
    current() -> Optional[SpatialAudioObservation]
```

必须支持：

- 跨 `-π/π` 边界的圆形均值与方差
- 最小 speech-active 比例门控（非 speech 样本不计入方向均值）
- 样本过期（滑动窗口，默认 ~1 s）
- 显式 `ambiguous` / `unstable` 状态（方差超阈或样本不足）
- 跳变过滤（单帧大跳不立即改变 stable_angle）

阈值全部为配置项，默认值由 Phase 0 测量决定。

## 测量工具（Phase 0）

`scripts/spatial_record.py` 记录 JSONL，每行：

```text
timestamp, raw_angle, speech_detected, head_yaw, body_yaw,
visible_track_ids[], track_centers[], stabilized_angle, confidence, ambiguous
```

- 默认**不**存原始音频。
- 支持标定模式：提示操作者"请站在左/中/右、距离 1m/2m/3m 说话 N 秒"，分段标注。

Phase 0 必须产出：

1. ReSpeaker 固件版本、`get_DoA()` 返回范围与"左/前/右"定义。
2. DoA 采样率、延迟、跳变频率。
3. 左/中/右 × 距离 的角度误差分布。
4. head yaw / body yaw / 相机画面 的坐标关系实测。
5. TTS / 音乐 / 电机运动 对 DoA 的影响。
6. AEC 收敛、RT60、方向能量诊断值。
7. 推荐的 stabilizer 阈值默认值。

## Stabilization 测试

- 圆形统计：跨边界序列均值/方差正确。
- 稳定、噪声、缺帧、跨边界四类序列。
- speech activity 门控：非 speech 不改 stable_angle。
- 时间戳过期：旧样本掉出窗口。
- JSONL 回放：录制序列回放结果可复现。
- 服务故障不影响 ASR 与 Perceiver（注入异常，断言下游不挂）。

## Completion Criteria

### Phase 0

- 测量报告（上述 7 项）入仓。
- stabilizer 默认阈值从实测数据确定，写入配置。

### Phase 1

- 30 分钟观察运行，不干扰音频与视觉。
- 左/中/右方向分类达可用准确率（报告混淆矩阵）。
- 与视觉 track 关联：单人说话时，stable_angle 落在唯一 track 的 camera_angle 容差内的比例 ≥ 目标值。
- 两人分居左右时，两段 stable_angle 分别对齐到两个 track。
- **两人同方向**时，observation 标 `ambiguous`，不产出单一 track 断言。
- 本 phase 不下发任何电机指令（断言无 `set_target` 调用）。