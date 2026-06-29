# Visual Track Data Contracts

## Goal

把视觉实体身份与显示名、永久人脸身份分离，且不在一次迁移里破坏现有消费者。

## Position Contract

目标模型（`src/framework/vision/models.py`）：

```python
@dataclass
class Position:
    track_id: str                            # 稳定视觉实体，"track_<n>"
    bbox: NDArray[np.float32]
    center: NDArray[np.float32]
    roll: float = 0.0
    confidence: float = 1.0
    embedding: Optional[NDArray[np.float32]] = None   # 短期 in-memory，不持久化
    display_label: Optional[str] = None      # "visitor_3" | "Alice"
    strong_identity_name: Optional[str] = None        # 强身份匹配结果
    is_strong_identity: bool = False
```

迁移期兼容属性（保留到 Phase 3 所有消费者迁移完毕）：

```python
@property
def name(self) -> Optional[str]:
    return self.display_label

@property
def is_recognized(self) -> bool:
    return self.is_strong_identity
```

不要通过本契约持久化 `embedding`。它仍是视觉管线拥有的 in-memory 感知值。

## Track Identifier

- 格式：`track_<integer>`，由 `FaceTracker` 生成。
- tracker entry 存活期间稳定。
- 与人物姓名无关。
- 进程重启或长时间离开后**不**保证同 ID。

## Track Snapshot（Phase 2）

```python
@dataclass(frozen=True)
class VisualTrack:
    track_id: str
    position: Position          # 落地差异：内嵌 Position，不再铺平 bbox/center/...
    first_seen_at: float
    last_seen_at: float
    state: Literal["visible", "temporarily_lost"]
```

`Perception.positions` 仍是帧级表示；`VisualTrack` 是 tracker 级表示，给需要生命周期状态的服务用。

**落地差异（vs 原设计的铺平字段）**：实现里 `VisualTrack` 直接内嵌一个
`Position`，而非复制 `bbox/center/confidence/display_label/strong_identity_name`。
原因：(1) 避免与 `Position` 字段重复、两处易漂移；(2) `Perceiver` 本就缓存每个
track 最近一次可见的 `Position`（`_last_pos_by_track`），组装时直接复用。
`temporarily_lost` 的 track 没有本帧检测，`position` 取最后一次可见时的值。
显示名 / 强身份经 `track.position.display_label` / `.strong_identity_name` 读取。

## 查询函数

`src/framework/vision/models.py` 新增：

```python
def get_position_by_track_id(positions: List[Position], track_id: str) -> Position | None:
    if not track_id:
        return None
    for p in positions:
        if p.track_id == track_id:
            return p
    return None
```

新代码一律用 `get_position_by_track_id`；`get_position_by_track_name` 保留供未迁移消费者使用。

## Lifecycle Events（Phase 2）

```python
@dataclass(frozen=True)
class VisualTrackEvent:
    type: Literal[
        "track_started",
        "track_identity_matched",
        "track_temporarily_lost",
        "track_reappeared",
        "track_ended",
    ]
    track_id: str
    timestamp: float
    strong_identity_name: Optional[str] = None
```

这些是内部事实，不蕴含打招呼、寻找、记住等任何行为决策。

## FaceTracker 匹配契约（Phase 1，多人）

`FaceTracker.update()` 返回值演进为携带 `track_id`：

```python
def update(
    self,
    detections: list[tuple[float, float, Optional[str], Optional[NDArray]]],
) -> tuple[
    dict[str, bool],            # {display_label: is_known}
    list[Optional[str]],        # 与 detections 对应的 display_label
    list[Optional[str]],        # 与 detections 对应的 track_id   ← 新增
    list[VisualTrackEvent],     # 本帧生命周期事件   ← 落地差异：原设计是 merges 元组
]:
```

**落地差异（vs 原设计的 merges 元组）**：第 4 个返回值在 Phase 2 已不是
`(old_label, new_label, is_known)` 的 merges 列表，而是 `list[VisualTrackEvent]`
（started / identity_matched / temporarily_lost / reappeared / ended）。merges 当初
只为驱动 `PresenceDetector.replace_id`；Phase 2 改以 `track_id` 为 key 后 `replace_id`
被删除，merges 随之消失，visitor→known 只触发 `track_identity_matched` 事实事件。

`detections` 每项增加 embedding（`perceiver.py:281` 已有 `d["embedding"]`，直接传入）。

### 匹配得分（替代纯空间最近邻）

```text
spatial_d = euclidean(center, entry.center)               # 现有
appeal_d  = 1 - cosine_sim(detection.embedding, entry.embedding)  # 新增
score     = w_space * spatial_d + (1 - w_space) * appeal_d
```

- 取 `score` 最小且 `spatial_d < max_match_distance` 的 entry。
- 默认 `w_space = 0.7`：空间主导，外观做 tiebreak。配置项。
- **不**改变 Phase 1（已知人按名字精确匹配）与 Phase 3（新 entry）逻辑。
- embedding 缺失（`None`）时退化为纯空间匹配，保持现有行为。

### 交换防护

当两个候选 entry 对某 detection 的 `spatial_d` 差距 < `swap_guard_margin`（默认 `0.03`）时，强制用 embedding 决断。这是多人交叉场景下防 ID 互换的关键。

## Ownership

- `FaceTracker`：track ID 与空间连续性（含 embedding tiebreak）。
- `FaceRecognizer`：永久人脸身份匹配（`recognizer.py:31` `match`）。
- `Perceiver`：把帧检测与 track / 强身份 metadata 组合。
- `PresenceDetector`：消费 track 事实；**不**重命名 track（Phase 2 起删除 `replace_id`）。
- `HeadTracker`：消费 `track_id`。
- Encounter / Spatial 服务：引用 track，**永不**修改视觉身份。