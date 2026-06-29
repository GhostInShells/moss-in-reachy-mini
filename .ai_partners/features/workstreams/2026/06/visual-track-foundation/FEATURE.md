---
created: 2026-06-19
depends:
- vision-optimization
description: 为每个可见人物提供与姓名无关的稳定 track_id、生命周期和位置快照，作为空间听觉、现场认识和主动交互共享的视觉事实层。支持多人同框。
milestone: null
priority: P0
status: completed
status_note: Phase 1+2+3 完成并实测通过。Phase 2 生命周期事件 + PresenceDetector 迁移
  track_id + 删除 replace_id + snapshot/query 接口；Phase 3 HeadTracker 全面按 track_id
  （删除 name 路径）、start_tracking_face 放开陌生人、Vision/Head context 按 metadata 出标签。
  实测稳定性硬化：Phase 2b 外观救援（画面内移动跳号）+ Phase 3a 离场画廊（出画面几秒回来
  跳号，TTL 内 embedding 认回原编号）。新增 MJPEG 调试画面 + CJK 字体修复。
  Spatial Listening / Encounter Identity 尚未存在，待其落地时直接基于 track_id 构建（不回迁）。
title: Visual Track Foundation
updated: '2026-06-29'
---

# Visual Track Foundation

## 目标

让画面里的每一个人都有一个**与姓名无关、跨帧稳定**的 `track_id`，并把它和"显示名"、"强身份姓名"分离。所有下游能力（空间听觉、现场认识、找人、注视）只认 `track_id`，不再靠 `Position.name` 这一个字段同时承担三件事。

本 feature 只回答一个问题：**画面中的这个人，是不是刚才那个人。** 不回答他叫什么。

## 为什么现在做

当前 `Position.name`（`src/framework/vision/models.py:16`）同时承担：

- 视觉 track 标识
- 陌生人显示名（`visitor_3`）
- 永久强身份姓名（`Alice`）

这会让下游全部打架：

- Spatial Listening 要绑"当前哪个视觉实体在说话"
- Conversational Acquaintance 要把姓名临时绑到视觉实体
- HeadTracker 要追陌生人，但 `set_target_track_name`（`head_tracker.py:52`）用 `isalpha()` 直接拒绝 `visitor_3`
- PresenceDetector 在 visitor→known 时要 `replace_id` 迁移状态——这本不该存在

## 多人场景：本 feature 的边界与天花板

本 feature **支持多人同框**：`FaceTracker` 本来就同时维护 N 个 entry（`perceiver.py:31`），Phase 1 把内部 `tid` 暴露成 `track_<n>` 后，画面里每个人各自一个 `track_id`。

但必须诚实记录多人下的两个硬限制（写入决策，不在验收里粉饰）：

1. **track 交换**：当前跨帧匹配是纯 bbox 中心最近邻（`max_dist=0.15`，`perceiver.py:75`），无外观线索。两人交叉走动会互换 ID。本 feature Phase 1 引入 **embedding tiebreaker** 缓解（见 Key Decision #6），但**不承诺彻底消除**——彻底消除需要重识别算法，超出范围。
2. **DoA 角分辨率**：同方向多人的"谁在说话"不是视觉层能解决的，由 `spatial-listening` 以 `ambiguous` 状态退化、由 `speaker-identity-fusion` 用声纹兜底。本 feature 只保证视觉实体稳定，不解决声画对应。

## Scope

### 负责

- 稳定 `track_id`（`track_<n>`，运行时 encounter 内稳定）
- track 的出现、更新、暂时丢失、恢复、结束
- bbox / center / confidence / embedding 等视觉事实
- 可选的强身份匹配结果（作为 metadata，不替换 track_id）
- 供下游查询的最新 track snapshot

### 不负责

- 情境姓名和人物知识（→ conversational-person-acquaintance）
- 声音方向或当前说话者（→ spatial-listening）
- 长期跨活动重识别
- 永久人脸录入（→ face-enrollment-state）

## Design Index

- `design/README.md` — 文档索引与 spec 状态
- `design/data-contracts.md` — 共享数据契约（Position / VisualTrack / 事件）
- `design/phase-1-implementation.md` — Phase 1 实现规格，可直接开发

## Key Decisions

### 1. track_id 与所有名字分离

```text
Position
  track_id: "track_3"                 # 视觉实体，稳定
  display_label: "visitor_3" | "Alice" # 给人看的
  strong_identity_name: "Alice" | None # 强身份，可选
```

下游只用 `track_id` 建立关联。显示名变化、强身份识别成功时，`track_id` 不变。

### 2. Perceiver 输出事实，身份服务消费事实

`Position` 演进见 `data-contracts.md`。兼容期保留 `name`（=`display_label` 的别名）和 `is_recognized`，逐步迁移消费者。

### 3. track 生命周期由视觉层拥有

事件（Phase 2）：

```text
visual:track_started
visual:track_updated
visual:track_identity_matched
visual:track_temporarily_lost
visual:track_reappeared
visual:track_ended
```

内部消费者订阅完整生命周期；只有需要 Ghost 反应的少量事件才转成 MOSS Signal。

### 4. track_id 只在运行时 encounter 内稳定

第一版不承诺：进程重启后同 ID、长时间离开回来同 ID、跨摄像头重识别。这些属于更高层 Encounter Binding 或强身份能力。

### 5. HeadTracker 按 track_id 工作

`HeadTracker` 目标从姓名字符串改为 `set_target_track_id(track_id)`。是否允许追踪由上层 Attention Arbiter 决定，**不再用"名字是不是纯字母"判断**。

> **阻塞解除**：`head_tracker.py:53` 的 `isalpha()` 门在 Phase 1 即移除（见 phase-1-implementation.md §6）。否则陌生人注视在执行层根本不通，多人注视验收无法进行。

### 6. 【多人】FaceTracker 引入 embedding tiebreaker

当前 Phase 2 空间匹配（`perceiver.py:62-91`）只用中心距离。改为：

```text
match_score = w_space * spatial_distance + (1 - w_space) * (1 - cosine_sim(embedding))
```

- 仅在空间距离打平时（或差距小于 `swap_guard_margin`）用 embedding 决断，防止交叉时 ID 互换。
- `w_space`、`swap_guard_margin` 为配置项，默认让空间主导、外观只做 tiebreak。
- embedding 已在 `Position` 中（`models.py:17`），零新增采集成本。
- **不**引入新的追踪算法、不做跨 lost_timeout 的重识别。

### 7. 【多人】lost_timeout / 阈值 per-mode 可配

`FaceTracker(lost_timeout=1.0)` 与 `PresenceDetector(disappear_threshold/lost_timeout)` 的阈值当前写死。改为从 mode 配置注入：

| mode | FaceTracker lost_timeout | PresenceDetector disappear | 适用场景 |
|------|--------------------------|----------------------------|---------|
| home | 2.0 | 8.0 | 人少、停留久，宽容遮挡 |
| default | 1.5 | 5.0 | 平衡 |
| show | 0.8 | 3.0 | 人多、流动快，但避免长 ID 拖尾 |

具体数值由实机调节，feature 只提供注入通路与默认值。

> **落地差异**：注入点在 `channel.py:_VISION_THRESHOLDS_BY_MODE`（不是设计里设想的 mode 配置文件），多出一个 `live_stream` 档（=default 数值）。`Perceiver` 新增 `face_lost_timeout` / `disappear_threshold` 形参承接。

### 8. 【落地】空间×外观匹配用「全局贪心」，非逐 entry 最近邻

Key Decision #6 描述为「逐 entry 取最近邻、打平时用 embedding tiebreak」。实际落地（`perceiver.py` FaceTracker.update Phase 2 段）改为更稳的**全局贪心**：

- 先枚举所有 (剩余 entry × 剩余 det) 候选对，各算一个 `score`，再按 score 升序贪心占用，避免「先到先得」让次优 entry 抢走某 det。
- `score` 三态：两侧 embedding 齐全且 `spatial_d < swap_guard_margin`（空间不可分辨）→ 纯外观 `1 - cosine_sim`；两侧齐全但空间可分辨 → `w_space*spatial_d + (1-w_space)*appeal_d`；任一 embedding 缺失 → 退化纯空间。
- 已识别人的「按名直配」仍在 Phase 1 段先行（同 `display_name` 直接锁定），不进贪心池。
- `_appeal_distance` 假设 insightface embedding 已 L2 归一化，但仍按 norm 兜底防零向量。

### 9. 【落地】图上 bbox + display_label 标注（合入 vision-context-annotation）

本分支合入了 `feat/vision-context-annotation`：`Vision._annotated_base64_image` 在送给多模态大模型的图上画框写名（已知绿框 `is_strong_identity`、陌生人黄框），`look()` / context 文本区分「绿框已识别用户」与「黄框陌生人，不要猜姓名」。依赖本 feature 的 `display_label` / `is_strong_identity` 字段分离才能正确着色。属相邻能力，借本分支一起落地。

### 10. 【实测硬化】Phase 2b 外观救援：画面内移动跳号

实机发现「同一陌生人在画面里一动，visitor 编号就跳」。根因：Key Decision #8 的空间门 `max_dist=0.15` 对「移动中的同一个人」太紧——人转头/走动一帧位移即超门，Phase 2 落空、Phase 3 判成新人。

新增 **Phase 2b**（在 Phase 2 之后、Phase 3 之前）：对「仍未匹配的 det × 仍存活未匹配的 entry」做**纯 embedding 关联**，`appeal_d = 1 - cosine_sim ≤ appeal_match_max`（默认 0.5）即救回原 track_id。

- 只在空间匹配失败后兜底，**不削弱** Phase 2 的防交叉互换能力（Phase 2 仍空间优先）。
- 同样用全局贪心（按 appeal_d 升序占用），多人同时移动也不会乱配。

### 11. 【实测硬化】Phase 3a 离场画廊：出画面回来跳号（有界放宽 Key Decision #4）

实机发现「人出画面几秒再回来，编号又跳」。根因不是匹配失败而是 **Phase 4 剔除**：entry 超 `lost_timeout` 被 `del`，embedding 一并丢失，回来时只能当新人。Phase 2b 救不了已删除的 entry。

新增**离场画廊**：Phase 4 剔除带 embedding 的 entry 时，把 `(tid, track_id, display_name, embedding, departed_at)` 存进画廊（仍发 `track_ended`）。新增 **Phase 3a**（mint 新人前）：按 `gallery_ttl`（默认 60s）清过期，再用纯 embedding 把未匹配的新检测与离场 track 全局贪心关联，命中即**原位重建 entry（tid 单调不复用，复用原 track_id 与 visitor 编号）**；回来时若已识别出强身份名则升级显示名。

> **有界放宽 Key Decision #4**：原决策不承诺「长时间离开回来同 ID」。Phase 3a 在**有界 TTL 窗口（默认 60s）内**提供短时重识别，超时仍彻底遗忘。这是实测驱动的小步放宽，不等于跨进程/跨摄像头重识别（那仍属更高层能力）。`gallery_ttl` 经 `Perceiver` 形参可配。

层次：Phase 2b 治「画面内移动跳号」，Phase 3a 治「出画面再回来跳号」，二者都靠同一把尺子（`appeal_match_max` / 余弦相似度），区别只在作用的生命周期阶段。

### 12. 【调试】MJPEG 加工后画面调试 UI

为无显示器的板子（RDK X5）实机看「加工后视觉」（画了 bbox+display_label 的画面），新增 `debug/vision_debug_server.py`：复用正在运行的 `Perceiver`（不开第二个相机、不做额外推理），守护线程起 stdlib `ThreadingHTTPServer`，`multipart/x-mixed-replace` 推 MJPEG。env 门控 `MOSS_VISION_DEBUG_UI`（默认 0）/ `MOSS_VISION_DEBUG_PORT`（8088），失败不影响视觉管线。标注函数 `annotate_perception` 从 `components/vision.py` 抽成模块级复用；顺手修了中文渲染豆腐块（`_FONT_CANDIDATES` 把 CJK 字体排到 Arial 之前）。

## Proposed Architecture

```text
FaceBackend detections (含 embedding)
  -> FaceTracker
       -> 稳定 track_id[]（embedding tiebreak）
       -> 生命周期事件 (Phase 2)
  -> Perception
       positions 引用 track_id
       strong identity 作为可选 metadata
```

共享消费者：`PresenceDetector` / `SpatialListeningService` / `EncounterIdentityService` / `HeadTracker` / Vision context / Proactive Interaction。

## Cross-Feature 开发顺序

```text
现有视觉与交互基础
        │
        ▼
1. visual-track-foundation   ← 本 feature
        │
        ├─────────────────────────┐
        ▼                         ▼
2A. spatial-listening   2B. conversational-person-acquaintance
        │                         │
        ▼                         │
2C. person-reacquisition          │
        │                         │
        └─────────────┬───────────┘
                      ▼
3. speaker-identity-fusion
```

1. 本 feature 最先统一 track_id、生命周期、HeadTracker 目标。
2. Spatial Listening 与 Conversational Acquaintance 可并行。
3. Person Reacquisition 在 Spatial 的 Attention Arbiter 可用后实现。
4. Speaker Identity Fusion 后置，但 Phase 0 评测可与 Spatial 并行（见其 feature）。

## Delivery Phases

### Phase 1：模型、track_id 暴露与兼容迁移 ✅ 已落地（feat/visual-track-foundation）

- ✅ `Position` 增加 `track_id` / `display_label` / `strong_identity_name` / `is_strong_identity`，`__post_init__` reconcile 旧 `name`/`is_recognized`
- ✅ `FaceTracker.update()` 返回稳定 `track_id`（签名多一路 `track_ids`），引入 embedding tiebreak（落地为全局贪心，见 Key Decision #8）
- ✅ `HeadTracker` 移除 `isalpha()` 门，新增 `set_target_track_id()` / `track_id` 属性，旧 `set_target_track_name` 保留兼容、查找优先 track_id 回退 name
- ✅ `get_position_by_track_id()` 加入 `models.py`
- ✅ 阈值 per-mode 注入通路（`channel.py:_vision_thresholds` + `Perceiver` 新形参）
- ✅ 保持旧 `name` / `is_recognized` 兼容
- 测试：`tests/vision/test_face_tracker_multi.py`、`test_perceiver.py`、`test_vision_annotation.py`

详见 `design/phase-1-implementation.md`。

### Phase 2：生命周期事件 ✅ 已落地

- ✅ track started / temporarily_lost / reappeared / ended 事件（`VisualTrackEvent`，含 `track_identity_matched`）
- ✅ `PresenceDetector` 改为消费 `track_id`，删除 `replace_id` 迁移路径
- ✅ 强身份匹配只更新 track metadata，不替换 track ID
- ✅ 提供内部 snapshot/query 接口（`Perceiver.get_tracks()` / `drain_track_events()` / `FaceTracker.lifecycle_snapshot()`）
- 测试：`tests/vision/test_face_tracker_multi.py`、`test_presence_detector.py`、`test_perceiver.py`

### Phase 3：追踪消费者迁移 ✅ 已落地

- ✅ `HeadTracker` 全面按 `track_id`：删除 `_track_name` / `set_target_track_name` / `track_name` 属性与 `run()` 的 name 回退分支
- ✅ `head.py:start_tracking_face` 把 LLM 给的 display_label 解析为当前帧 `track_id` 再 `set_target_track_id`，**放开陌生人**（visitor_N 也可追踪），去掉「必须在人脸库」硬限制（保留 `unknown` 拒绝）
- ✅ Vision / Head context 按 metadata（`display_label` / `is_strong_identity`）生成显示标签
- ✅ `NullHeadTracker` 同步 `set_target_track_id` / `track_id`；`waken.on_close` 改 `set_target_track_id("")`

> **落地差异**：设计里的「Spatial Listening / Encounter Identity 使用 track_id」无法在本 feature 内完成——这两个能力在当前代码中尚不存在（属 spatial-listening / conversational-person-acquaintance）。它们将在各自 feature 落地时直接基于 `track_id` 构建，无需回迁。

### Phase 4：实测稳定性硬化 ✅ 已落地

实机跑起来后发现两类「编号跳变」，均为 embedding 利用不足，按生命周期阶段分别补：

- ✅ **Phase 2b 外观救援**（Key Decision #10）：画面内移动超空间门时用 embedding 救回原 track_id。`FaceTracker` 新增 `appeal_match_max`。
- ✅ **Phase 3a 离场画廊**（Key Decision #11）：出画面被剔除的 track 在 TTL 内可被 embedding 认回。`FaceTracker` 新增 `_gallery` / `gallery_ttl` 与 `_revive_from_gallery`，`Perceiver` 透传 `gallery_ttl`。
- ✅ **MJPEG 调试 UI + CJK 字体**（Key Decision #12）：`debug/vision_debug_server.py`、`annotate_perception` 抽模块级、`.env.example` 增 `MOSS_VISION_DEBUG_UI` / `MOSS_VISION_DEBUG_PORT`。
- 测试：`tests/vision/test_face_tracker_multi.py`（Phase 2b ×2、Phase 3a ×4）、`test_vision_annotation.py`。

## Acceptance Scenarios

1. 陌生人 `visitor_3` 被识别为 Alice 时，`track_id` 不变。
2. **两人交叉走动**：启用 embedding tiebreaker 后，ID 互换次数显著少于纯空间匹配（记录对比数据，不要求零互换）。
3. HeadTracker 可追踪陌生 `track_id`，不需要先录入人脸（`isalpha()` 门已移除）。
4. 人物短暂丢帧（< lost_timeout）后恢复，保持 track；超过结束阈值后生成新 track。
5. Encounter Identity 删除或修改姓名绑定，不改变视觉 track。
6. 画面同时存在 3 人，各自有独立 `track_id`，互不串扰。
7. show / home / default 三个 mode 下，`lost_timeout` 取各自配置值。

## Implementation Notes

- 当前 `FaceTracker` 已有内部数值 `tid`（`perceiver.py:30`），优先复用，不重写追踪算法。
- 当前 `PresenceDetector.replace_id()`（`presence_detector.py:77`）因 visitor 名被真实姓名替换而存在；稳定 track_id 后该路径在 Phase 2 删除。
- embedding 保留在短期 Perception 中供视觉后端使用，track contract 不负责长期保存。
- 本 feature 是后续空间听觉和现场人物认识的共同前置，优先完成。
- `get_position_by_track_name`（`models.py:61`）按 `name` 查找；新增 `get_position_by_track_id` 后，新代码一律用后者。