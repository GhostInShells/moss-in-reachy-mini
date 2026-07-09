---
created: 2026-06-22
depends:
- visual-track-foundation
description: 把挥手等手势归属到具体的 face track_id，让 Lynn 知道"是谁在挥手/谁被指向"，为现场认识消歧和主动问候提供可归属的手势证据。
milestone: null
priority: P2
status: abandoned
status_note: 设计基于已删除的 WaveDetector(FFT 挥手)+detect()->bool;deploy-dev-board 已转向静态手型
  detect()->str|None(MediaPipe/HaGRID YOLO)。手势归属到 track 的意图仍有价值,但需基于新手部 bbox 重写设计,届时另开
  feature。
title: Gesture Face Association
updated: '2026-07-09'
---

# Gesture Face Association

## 关闭原因（2026-07-09，abandoned）

本 feature 写于 2026-06-22，整篇设计建立在**已被删除的挥手检测链路**上，不再可实施。

1. **地基已删除**：`WaveDetector`（FFT 挥手判定）、`MediaPipeWaveBackend` 及 `GestureBackend.detect() -> bool` 已在 deploy-dev-board 的手势转向中整体移除（2026-06-28）。本文的"当前缺口"（暴露手腕 `wx,wy`、`_hands.clear()` 时机、bool 返回值改造）全部失效。
2. **手势识别范式已变**：现方案是静态手型识别 `detect() -> str | None`（Mac: MediaPipe Gesture Recognizer；板上: HaGRID YOLOv10n 检测器）。"挥手"作为动态动作已不存在，对应静态手型 `open_palm`。
3. **核心意图仍有价值，但设计需推倒重写**：把手势归属到 face `track_id`（"是谁在挥手"）依然是多人消歧的好证据——且新的 HaGRID YOLO 是检测器，直接输出**手部 bbox**，归属计算（手 bbox × face bbox 空间关联）比原方案的 mediapipe 手腕单点更稳、更简单。届时应基于新 backend 另开 feature，本文的"手腕落 bbox 法"、坐标统一方案不再适用。
4. **主要消费方也已关闭**：`conversational-person-acquaintance`（挥手确认身份的消歧场景）已于同日 abandoned，短期内无下游需求。

以下原文保留作历史参考。

---

## 目标

让手势（先做挥手）**带上它属于哪个人**——即把一个手势事件关联到一个 `track_id`，而不只是"有人在挥手"。

这样 Lynn 才能：

- 说"请张老师挥一下手"后，知道**哪张脸**挥了手 → 直接确认身份（`conversational-person-acquaintance` 主动消歧）
- 在多人现场向**挥手的那个人**回礼/问候，而不是泛泛地说"有人在挥手"
- 第三方引荐"这是张伟"配合指向手势时，知道指向的是**哪个 track**（Phase 2）

## 为什么现在做

当前挥手链路只到"有人挥手"，丢了"是谁"：

- `WaveDetector`（`src/framework/vision/wave_detector.py`）**内部已经按手追踪**：每个 `_HandState` 有 `handedness`、手腕归一化坐标 `wx, wy`（[0,1]）、样本缓冲。但 `detect(frame_bgr) -> bool`（`gesture_backend.py:8`）只返回布尔，手位置被丢弃。
- `Perceiver._loop`（`perceiver.py:327-334`）每帧调 `gesture_backend.detect(frame)`，True 时推 `PresenceEvent("user_waving", "", now)`——**name 为空**。
- `waken.py:191` 把 `user_waving` 映射成"有人在向你挥手打招呼"——没有"谁"。

同时 `visual-track-foundation` 落地后，每个可见人脸都有稳定 `track_id` 和像素 `bbox`。把手势位置和人脸 bbox 做空间关联，就能补上"是谁"。

## 多人场景：本 feature 的价值与边界（正式决策）

### 价值

- **多人同框，一人挥手**：把手腕位置关联到对应 face `track_id`，Lynn 向**那个人**回礼。
- **消歧**：`conversational-person-acquaintance` 说"请张老师挥一下手"后，只有挥手的那个 track 被确认为张老师——这是同方向多人、声纹/DoA 都分不开时的高可解释消歧手段。
- 这是 `spatial-listening` DoA 角分辨率天花板下的**重要补充证据**。

### 边界（写入决策，不硬猜）

1. **手远离脸的挥手**（高举手、手在身侧远处）：最近人脸启发式可能误归属。MVP 用"手腕落在某 face bbox 扩展区城内"做强归属；落不进任何 face bbox → `unattributed`（`track_id=None`），**不**强行挑最近的脸。
2. **两人贴近、bbox 重叠**：手同时落在两张脸的 bbox 扩展区内 → `ambiguous`（多候选 `track_id`），不随机选。
3. **多人同时挥手**：MVP 只报一个（最显著/最近脸的）；Phase 3 再考虑多手多脸并行归属。
4. 本 feature **不**识别手势类型（除挥手外），**不**判断姓名（→ acquaintance），**不**生成 face track（→ visual-track-foundation）。

## Scope

### 负责

- 从手势检测暴露手部位置（bbox/center）
- 手部位置与 face `track_id` 的空间关联
- 结构化 `GestureEvent`（含 `track_id` / `ambiguous` / `unattributed`）
- 挥手归属 MVP（Phase 1）

### 不负责

- 手势类型识别（指向/比心/OK 等，Phase 2+ 扩展）
- face track 生成与生命周期（→ visual-track-foundation）
- 姓名/身份判断（→ conversational-person-acquaintance）
- 声音方向（→ spatial-listening）

## Design Index

- `design/README.md` — 文档索引与 spec 状态
- `design/phase-1-implementation.md` — Phase 1 挥手归属实现规格
- 挥手检测：`src/framework/vision/wave_detector.py`（`WaveDetector`，内部已有手部追踪）
- 手势后端协议：`src/framework/vision/gesture_backend.py`（`GestureBackend.detect()->bool`）
- 当前事件注入：`src/framework/vision/perceiver.py:327-334`
- 当前 Signal 映射：`src/moss_in_reachy_mini/state/waken.py:191`
- 视觉人物/位置：`src/framework/vision/models.py`（`Position.bbox` 像素、`center` [-1,1]）
- 共享视觉实体契约：`visual-track-foundation` feature
- 情境身份消歧消费方：`conversational-person-acquaintance` feature

## Current Foundations

### 已具备

| 基础 | 当前状态 | 可复用价值 |
|------|---------|-----------|
| `WaveDetector` | 内部按手追踪，有手腕 `wx,wy` [0,1] 与 `handedness` | 手部位置已存在，只需暴露 |
| InsightFace 检测 | 每帧 face bbox（像素）+ center（[-1,1]） | 关联目标 |
| `Position`（Phase 1 后） | 带 `track_id` + 像素 `bbox` | 归属主键 |
| Perceiver 帧循环 | 已每帧调手势检测 | 关联时机 |
| Motion Gate | 运动时抑制错误视觉事件 | 同样适用于手势归属 |

### 当前缺口

1. `GestureBackend.detect()` 只返 bool，丢弃手位置。
2. `WaveDetector.detect()` 检测到挥手后 `self._hands.clear()`（`wave_detector.py:241`），手位置随冷却清空，没机会输出。
3. `user_waving` 事件 name 为空，无 track 归属。
4. 没有手↔脸空间关联逻辑。
5. 坐标系不统一：手 [0,1] vs face center [-1,1] vs face bbox 像素。

## Key Decisions

### 1. GestureBackend 演进为返回结构化结果，保留 bool 兼容

```text
GestureDetection
  gesture_type: "wave"            # Phase 1 只有 wave
  hand_center_px: (x, y)          # 像素，已统一坐标系
  hand_bbox_px: (x1,y1,x2,y2) | None
  handedness: str | None
  confidence: float
```

`GestureBackend.detect(frame)` 增加 `detect_events(frame) -> list[GestureDetection]`；旧 `detect(frame)->bool` 保留兼容（可由 `detect_events` 派生）。

### 2. WaveDetector 暴露挥手手的位置

检测到挥手时，**不**立即清空 `_hands`，而是返回挥手那只手的 `wx, wy`（[0,1]）与 `handedness`。冷却逻辑保留（避免重复触发），但事件携带位置。

### 3. 空间关联：手腕落 bbox 法

关联策略（按强度递减）：

1. **强归属**：手腕像素落在**唯一** face `bbox` 扩展区（`bbox` 各边外扩 `margin_px`）内 → `track_id` = 该 face。
2. **ambiguous**：手腕同时落在 ≥2 个 face bbox 扩展区内 → 多候选 `track_id[]`，不选。
3. **unattributed**：手腕不在任何 face bbox 扩展区内 → `track_id=None`，仍报挥手（Lynn 可泛泛回应或转头寻找）。

`margin_px` 为配置项（默认约画面宽度的 5%~10%），实机调。

> **不**用"最近脸"做强选——高举手会误归属。落不进 bbox 就是 unattributed，让上层决定（转头看、追问）。

### 4. 坐标统一

- 手腕 `wx, wy`（[0,1]）→ 像素：`px = wx * W`，`py = wy * H`。
- face `Position.bbox` 已是像素 `[x1,y1,x2,y2]`，直接用。
- face `center`（[-1,1]）不参与关联，避免坐标系混用。

### 5. 关联时机与帧对齐

关联在 Perceiver 帧循环内、**同一帧**的 face 检测与手势检测之间完成。手势检测和 face 检测在同一帧调用，`Position` 列表与 `GestureDetection` 时间戳对齐，避免跨帧错配。

### 6. 事件模型

```text
GestureEvent
  type: "wave"                    # Phase 1
  track_id: str | None            # 强归属
  candidate_track_ids: list[str]  # ambiguous 时多候选
  ambiguous: bool
  unattributed: bool
  hand_center_px: (x, y)
  handedness: str | None
  confidence: float
  timestamp: float
```

替换当前空 name 的 `PresenceEvent("user_waving", "", now)`。`waken.py` 的 Signal 映射演进为带归属的描述（见下方 Context）。

### 7. 多人快速挥手不重复触发

保留 `WaveDetector` 的 `cooldown_s`。冷却期内同 hand 不再触发；但**不同** track 的挥手在冷却后可分别触发。MVP 不做多手并行，但事件结构留好 `candidate_track_ids` 以备 Phase 3。

## Proposed Architecture

```text
WaveDetector (per-frame)
  │ 挥手 + 手腕位置 (wx,wy)
  ▼
GestureBackend.detect_events(frame) -> [GestureDetection]
  │
  ▼
Perceiver._loop (同帧)
  │ face positions[] (track_id, bbox 像素)
  ▼
GestureFaceAssociator
  │ 手腕像素 vs face bbox 扩展区
  ├─ 唯一命中 -> track_id
  ├─ 多命中   -> ambiguous (candidate_track_ids)
  └─ 无命中   -> unattributed
  ▼
GestureEvent (track_id | ambiguous | unattributed)
  │
  ▼
Perceiver.push_event / Signal
  │
  ▼
消费方：
  - conversational-person-acquaintance（挥手确认身份）
  - proactive-interaction / show 问候策略（向挥手者回礼）
  - waken Signal 映射（带"谁"的描述）
```

## Context / Signal 演进

当前 `waken.py:191`：

```text
"user_waving": ("vision:user_waving", "有人在向你挥手打招呼")
```

演进为按归属生成描述：

```text
强归属 track_4：  "画面左侧的人（track_4）在向你挥手"
ambiguous：       "有人挥手，但不确定是哪一位"
unattributed：    "有人挥手（画面中未看到对应的人脸）"
```

具体 Signal 文案由 `waken.py` 按 `GestureEvent` 字段组装；`track_id` 经 `conversational-person-acquaintance` 解析成可称呼名（若已确认）。

## Delivery Phases

### Phase 1：挥手归属（见 phase-1-implementation.md）

- `GestureBackend` 增加 `detect_events() -> list[GestureDetection]`
- `WaveDetector` 暴露挥手手位置（`wx,wy` + `handedness`），不丢失即清空
- `GestureFaceAssociator`：手腕像素 vs face bbox 扩展区，强/ambiguous/unattributed
- `GestureEvent` 替换空 name `user_waving`
- `waken.py` Signal 映射带归属
- 坐标统一

### Phase 2：指向手势归属

- 扩展 `gesture_type` 增加 `point`
- 指向方向沿手指方向投射，关联落点附近的 face track
- 服务第三方引荐"这是张伟"+ 指向 → 目标 track 候选

### Phase 3：多手多脸并行与鲁棒性

- 多人同时挥手分别归属
- 高举手/手远离脸的稳健归属（结合人体姿态或上臂方向，弱证据不硬选）
- bbox 重叠场景的 ambiguous 处理实测调参

## Acceptance Scenarios

1. 单人画面挥手 → `GestureEvent.track_id` = 该人 track，Lynn 向其回礼。
2. 三人同框，中间一人挥手 → `track_id` = 中间那人的 track。
3. 两人贴近、bbox 重叠，其中一人挥手 → `ambiguous`（多候选），Lynn 追问"是哪一位"。
4. 一人高举手挥手，手腕不在任何 face bbox 扩展区内 → `unattributed`，Lynn 不乱认，可转头寻找。
5. `conversational-person-acquaintance` 说"请张老师挥一下手"后，挥手的 track 被确认为张老师（集成验收）。
6. 挥手冷却期内同手不重复触发；冷却后可再次触发。
7. 手势检测异常不影响 face 检测与 ASR（现有 try/except 保留）。
8. 无手势时，face/ASR/视觉追踪行为与现状一致。

## Risks and Mitigations

| 风险 | 缓解 |
|------|------|
| 高举手误归属 | 不用最近脸强选；落不进 bbox → unattributed |
| bbox 重叠误选 | ambiguous 多候选，不随机选 |
| 手腕坐标抖动 | 关联用 bbox 扩展区 + 边距，单像素抖动不改变命中 |
| 手势检测拖慢帧率 | 现有每帧检测保留；关联是 O(hands×faces) 廉价计算 |
| 误触发问候 | 冷却 + 强归属门槛；unattributed 不直接认人 |

## Implementation Notes

- `WaveDetector.detect()` 返回 True 后当前 `self._hands.clear()`（`wave_detector.py:241`）；改为返回挥手手的位置后再清空/进入冷却，位置随事件传出。
- `FaceDetectionResult.bbox` 是像素 `[x1,y1,x2,y2]`（`insightface_backend.py:52`，来自 `face.bbox`），`Position.bbox` 透传，直接用于关联。
- `Position.center` 是 [-1,1]（`insightface_backend.py:49-50`），关联**不**用它，只用像素 bbox。
- WaveDetector 手腕 `wx,wy` 是 [0,1]（mediapipe `h[0].x/y`，`wave_detector.py:451`），转像素 `wx*W, wy*H`。
- 关联逻辑独立为 `GestureFaceAssociator`（纯函数式，可单测），不写进 `WaveDetector`，保持检测与关联职责分离。
- Motion Gate：运动期间手势归属结果应同样被冻结（与 presence 事件一致），但可继续记录。