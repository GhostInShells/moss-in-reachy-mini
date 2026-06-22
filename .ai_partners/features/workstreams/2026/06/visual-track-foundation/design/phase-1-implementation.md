# Phase 1 Implementation Spec

## Objective

让每个感知到的人脸都带上稳定 `track_id`，同时保留与现有 name-based 消费者的兼容；并解开多人/陌生人场景的两个执行层阻塞（track 交换、HeadTracker isalpha 门）。

## Non-Goals

- 不引入新追踪算法（embedding 只做 tiebreak，不做重识别）。
- 不建立生命周期事件总线（Phase 2）。
- 不改永久人脸录入存储。
- 不实现 Encounter Identity 或 Spatial Listening。
- 不承诺跨重启身份。

## Files

### 修改

- `src/framework/vision/models.py`
- `src/framework/vision/perceiver.py`
- `src/moss_in_reachy_mini/components/head_tracker.py`

### 审查兼容性，非必要不改行为

- `src/framework/vision/presence_detector.py`
- `src/moss_in_reachy_mini/components/vision.py`
- `src/moss_in_reachy_mini/components/head.py`

### 测试

- `tests/vision/test_perceiver.py`
- 新增 `tests/vision/test_face_tracker_multi.py`（多人 / 交叉 / tiebreak）

## Implementation Steps

### 1. Position 扩字段（`models.py`）

按 `data-contracts.md` 增加 `track_id` / `display_label` / `strong_identity_name` / `is_strong_identity`。保留 `name` / `is_recognized` 兼容属性。

构造 `Position` 时现有调用点（`perceiver.py:294`）需补 `track_id`。

### 2. 新增 `get_position_by_track_id`（`models.py`）

见 `data-contracts.md`。

### 3. FaceTracker 暴露 track_id + embedding tiebreak（`perceiver.py:19-128`）

- `FaceTracker.__init__` 增加 `w_space: float = 0.7`、`swap_guard_margin: float = 0.03`。
- `_entries` 每项增加 `track_id` 字段（值 `"track_<tid>"`，tid 即现有内部整数）。
- `update()` 签名按 `data-contracts.md` 演进：`detections` 每项 `(cx, cy, name, embedding)`，返回增加 `track_ids` 列表。
- Phase 2 空间匹配（`perceiver.py:62-91`）改用 `score = w_space*spatial_d + (1-w_space)*appeal_d`；`spatial_d` 差距 < `swap_guard_margin` 时强制 embedding 决断。embedding 为 None 时退化纯空间。
- visitor→known 提升时（`perceiver.py:87-91`）：只更新 `display_label` 与 `is_known`，**`track_id` 不变**。

### 4. Perceiver._loop 写入新字段（`perceiver.py:280-301`）

- `detections` 构造时附带 `d["embedding"]`。
- 解包 `face_ids, display_names, track_ids, merges`。
- 每个 `Position` 写入：
  - `track_id = track_ids[i]`
  - `display_label = display_names[i] or d["name"]`
  - `strong_identity_name = d["name"]`（recognizer 命中时）
  - `is_strong_identity = d["name"] is not None`
- `merges` 处理保持，但 `replace_id` 调用保留（Phase 2 才删）。

### 5. HeadTracker 解阻塞（`head_tracker.py:52-61`）

- **移除** `if track_name and (not track_name.isalpha() or track_name == "unknown"): return`（line 53-54）。
- 新增：

  ```python
  def set_target_track_id(self, track_id: str):
      self._track_id = track_id or ""
      self._track_name = ""  # 旧字段，兼容期保留
      if track_id:
          self._last_face_seen_at = time.monotonic()
  ```

- `run()` 内查找改为优先 `get_position_by_track_id`；`_track_id` 为空时回退旧 `_track_name` 路径（兼容未迁移调用方）。
- 新增 `self._track_id = ""` 到 `__init__`。

### 6. 阈值 per-mode 注入

- `FaceTracker.__init__` 与 `PresenceDetector.__init__` 的超时参数已可传入。在 `channel.py:_bootstrap_reachy_mini`（或对应构造点）按当前 mode 读取配置表（见 FEATURE.md §Key Decision #7）注入。
- 配置来源：mode manifest 或环境变量，二选一，**不在本 phase 写死新值**，仅打通注入通路并提供默认值（home/default/show 三档）。

## Compatibility Rules

- 现有 context 仍显示已知姓名（`display_label` = 名字）。
- 现有人脸录入校验仍能找到已录入名（`strong_identity_name`）。
- 现有 HeadTracker 行为不变（旧 `set_target_track_name` 仍可用，但不再拒绝 `visitor_3`/`track_3`）。
- `visitor_N` 显示标签仍可用。
- `KnownFace` 序列化数据不动。

## Tests

新增/更新：

1. 每个检测到的人脸有非空 `track_id`。
2. 同一空间人脸跨帧保持 `track_id`。
3. **两个检测得到不同 `track_id`**。
4. 两人交叉走动（中心点交换）时，启用 tiebreak 后 ID 互换次数 < 纯空间基线（用固定 seed 的合成序列）。
5. embedding 为 None 时退化为纯空间匹配，行为同旧。
6. visitor 变 known 后 `track_id` 不变。
7. `name` 返回当前 `display_label`；`is_recognized` 与强身份一致。
8. `get_position_by_track_id` 命中/未命中。
9. `HeadTracker.set_target_track_id("track_3")` 不被拒绝（单元级，mock mini）。
10. 现有 Perceiver / PresenceDetector / 人脸录入 / vision 测试全过。

## Completion Criteria

- 契约与 `data-contracts.md` 一致。
- 无消费者回归。
- 无新增身份持久化。
- 多人交叉测试数据记录在案（tiebreak vs 纯空间互换次数对比）。
- `git diff` 含对应 FEATURE.md 更新。