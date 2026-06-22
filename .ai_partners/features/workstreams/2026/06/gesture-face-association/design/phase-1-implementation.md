# Phase 1 Implementation Spec

## Objective

让挥手事件带上它属于的 `track_id`（或 ambiguous / unattributed），替换当前空 name 的 `user_waving`。

## Preconditions

- `visual-track-foundation` Phase 1 完成：`Position.track_id` 与像素 `bbox` 可用。
- WaveDetector 能加载 `hand_landmarker.task`。

## Non-Goals

- 不识别指向/其他手势（Phase 2）。
- 不做多手多脸并行归属（Phase 3）。
- 不判断姓名（→ acquaintance）。
- 不改 face 检测。

## Files

### 修改

- `src/framework/vision/gesture_backend.py` — `GestureDetection` + `detect_events()`
- `src/framework/vision/wave_detector.py` — 暴露挥手手位置
- `src/framework/vision/perceiver.py` — 帧内关联 + `GestureEvent`（`_loop` 327-334 段）
- `src/moss_in_reachy_mini/state/waken.py` — Signal 映射带归属（191 行附近）

### 新增

- `src/framework/vision/gesture_associator.py` — `GestureFaceAssociator`
- `tests/vision/test_gesture_associator.py`

## Implementation Steps

### 1. GestureDetection 契约（`gesture_backend.py`）

```python
@dataclass
class GestureDetection:
    gesture_type: str            # "wave"
    hand_center_norm: tuple[float, float]  # (wx, wy) in [0,1]
    handedness: Optional[str]
    confidence: float = 1.0

class GestureBackend(Protocol):
    def detect_events(self, frame_bgr: NDArray[np.uint8]) -> list[GestureDetection]: ...
    def prepare_async(self) -> None: ...
    def close(self) -> None: ...
    # 旧 detect(frame)->bool 保留为兼容（= bool(detect_events(frame)))
```

### 2. WaveDetector 暴露位置（`wave_detector.py`）

- 新增 `detect_events(frame_bgr) -> list[GestureDetection]`：
  - 复用现有 `detect()` 内部流程，但检测到挥手时，**返回**挥手那只手的 `(wx, wy)`（来自 `_HandState.last_x/last_y`）与 `handedness`，而不是只返 True。
  - 冷却逻辑保留：触发后设 `cooldown_until`，但位置随 `GestureDetection` 传出后再清 `_hands`。
- 旧 `detect(frame)->bool` 改为 `return bool(self.detect_events(frame))`，保持现有调用方不破。
- `confidence` 可先用挥手判定的综合强度（如 `min(1.0, dir_changes/min_direction_changes)` 或固定 1.0），不阻塞。

### 3. GestureFaceAssociator（`gesture_associator.py`，纯函数）

```python
@dataclass
class GestureEvent:
    type: str                              # "wave"
    track_id: Optional[str]                # 强归属
    candidate_track_ids: list[str]         # ambiguous 时多候选
    ambiguous: bool
    unattributed: bool
    hand_center_px: tuple[float, float]
    handedness: Optional[str]
    confidence: float
    timestamp: float

def associate(
    detection: GestureDetection,
    positions: list[Position],             # 带 track_id + 像素 bbox
    frame_shape: tuple[int, int],          # (H, W)
    margin_ratio: float = 0.08,            # bbox 外扩比例（按 W）
) -> GestureEvent:
    ...
```

逻辑：

1. `px = detection.hand_center_norm[0] * W`，`py = detection.hand_center_norm[1] * H`。
2. `margin_px = margin_ratio * W`。
3. 对每个 `Position`，把 `bbox`（像素 `[x1,y1,x2,y2]`）各边外扩 `margin_px`，判断 `(px, py)` 是否在内。
4. 命中唯一 face → `track_id` = 该 face，`ambiguous=False`，`unattributed=False`。
5. 命中 ≥2 → `candidate_track_ids = [...]`，`ambiguous=True`。
6. 命中 0 → `unattributed=True`，`track_id=None`。
7. `timestamp` 用调用方传入的 `time.monotonic()`（保持与 Perceiver 一致）。

`Position` 无 `track_id` 时（兼容期）跳过该 face 不参与归属，但不报错。

### 4. Perceiver 帧内关联（`perceiver.py:327-334`）

替换现有 wave 段：

```python
# -- gesture detection + face association (same frame) --
try:
    for det in self._gesture_backend.detect_events(frame):
        evt = gesture_associator.associate(
            det, positions, frame.shape[:2],
            margin_ratio=self._gesture_margin_ratio,
        )
        evt.timestamp = now
        self.push_event(evt)   # GestureEvent 进事件队列
except Exception:
    self.logger.warning("gesture detect/associate crashed!")
    self.logger.exception("GestureBackend crash in loop")
```

- 关联用**本帧** `positions`（同一次 `_loop` 迭代里上方刚构建的列表），保证帧对齐。
- `push_event` 队列当前是 `deque[PresenceEvent]`（`perceiver.py:160`）；扩展为 `deque[PresenceEvent | GestureEvent]`，或统一为事件基类。`drain_events()` 消费方（`waken.py`）需识别 `GestureEvent`。
- `self._gesture_margin_ratio` 加到 `Perceiver.__init__`，默认 0.08。

### 5. waken.py Signal 映射带归属（`waken.py:191` 附近）

当前：

```python
"user_waving": ("vision:user_waving", lambda e: "有人在向你挥手打招呼"),
```

演进：消费 `GestureEvent`，按归属组装描述：

```python
# 伪代码
if evt.ambiguous:
    desc = "有人挥手，但不确定是哪一位"
elif evt.unattributed:
    desc = "有人挥手（画面中未看到对应的人脸）"
elif evt.track_id:
    name = encounter_identity.get_person_context(evt.track_id).canonical_name
    pos = position_label(evt.hand_center_px, frame_shape)  # 左/中/右
    desc = f"{pos}的人{('（'+name+'）') if name else ''}在向你挥手"
```

`track_id` → 可称呼名 的解析委托 `conversational-person-acquaintance`（未就绪时只给位置描述，不取名）。Signal 名保留 `vision:user_waving` 以兼容，payload 带归属。

### 6. 坐标统一确认

- 手 [0,1] → 像素：`wx*W, wy*H`（`wave_detector.py:451` mediapipe 坐标）。
- face `Position.bbox` 像素（`insightface_backend.py:52`）。
- **不**用 `Position.center`（[-1,1]）参与关联。

## Compatibility Rules

- 旧 `GestureBackend.detect(frame)->bool` 仍可用。
- `WaveDetector` 现有参数与日志保留。
- 无手势时 `detect_events` 返回空列表，Perceiver 不推事件，行为同现状。
- `user_waving` Signal 名保留；文案演进。

## Tests

`tests/vision/test_gesture_associator.py`（纯逻辑，无需模型）：

1. 单 face，手腕在其 bbox 内 → `track_id` 命中，非 ambiguous。
2. 三 face，手腕在中间 face bbox 内 → 命中中间 track。
3. 两 face bbox 扩展区重叠，手腕同时在内 → `ambiguous`，`candidate_track_ids` 含两者。
4. 手腕不在任何 bbox 扩展区 → `unattributed`，`track_id=None`。
5. `margin_ratio` 扩展正确（手腕在 bbox 外、margin 内 → 命中）。
6. `Position` 无 `track_id`（兼容期）→ 该 face 被跳过，不报错。
7. 坐标换算：手 [0,1] × (W,H) → 像素正确。
8. 空 positions → `unattributed`。

Perceiver 集成测试（mock backend）：

9. `detect_events` 返回一检测 + 一命中 face → 队列出现对应 `GestureEvent`。
10. `detect_events` 抛异常 → 不影响 face 检测与下一帧。
11. 冷却期内同手不重复产出事件。

## Completion Criteria

- 挥手事件带 `track_id`（强归属）/ `ambiguous` / `unattributed` 三态。
- 空位置 / 空脸 / 重叠脸场景行为符合预期。
- 现有 face 检测、ASR、视觉追踪无回归。
- `waken.py` Signal 文案按归属生成。
- 关联逻辑 100% 纯函数单测覆盖。