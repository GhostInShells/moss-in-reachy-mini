---
title: Visual Track Foundation
status: draft
priority: P0
created: 2026-06-19
updated: 2026-06-19
depends:
- vision-optimization
milestone:
description: >-
  为每个可见人物提供与姓名无关的稳定 track_id、生命周期和位置快照，作为空间听觉、现场认识和主动交互共享的视觉事实层。
---

# Visual Track Foundation

## Motivation

当前 `FaceTracker` 已在内部为人脸维护数值 tid，但对外只暴露显示字符串：

```text
已知人 -> Alice
陌生人 -> visitor_3
```

`Position.name` 因而同时承担：

- 视觉 track 标识
- 陌生人显示名
- 永久强身份姓名

这会让后续能力产生冲突：

- Spatial Listening 需要绑定“当前哪个视觉实体在说话”
- Conversational Person Acquaintance 需要把姓名临时绑定到视觉实体
- HeadTracker 需要追踪陌生人，而不能要求先有人脸强身份
- PresenceDetector 需要在人物从 unknown 变成 known 时迁移状态

本 feature 建立一个纯视觉、与身份无关的 track contract。它只回答“画面中的这个人是否还是刚才那个人”，不回答真实姓名。

## Scope Boundary

负责：

- 稳定 `track_id`
- track 的出现、更新、暂时丢失和结束
- bbox、center、检测置信度等视觉事实
- 可选的强身份匹配结果
- 供下游查询的最新 track snapshot

不负责：

- 情境姓名和人物知识
- 声音方向或当前说话者
- 长期跨活动重识别
- 永久人脸录入

## Design Index

- Design entry: `design/README.md`
- Shared data contracts: `design/data-contracts.md`
- Phase 1 implementation spec: `design/phase-1-implementation.md`

## Key Decisions

### 1. Track ID 与所有名字分离

```text
VisualTrack
  track_id: "track_3"
  display_label: "visitor_3"
  strong_identity_name: "Alice" | None
```

下游服务只使用 `track_id` 建立关联。显示名变化或强身份识别成功时，`track_id` 不变。

### 2. Perceiver 输出事实，身份服务消费事实

建议将 `Position` 演进为：

```text
Position
  track_id
  bbox
  center
  confidence
  embedding
  strong_identity_name
  is_strong_identity
  display_label
```

兼容期可以保留 `name`，但它应明确只是 `display_label` 的旧别名。

### 3. Track 生命周期由视觉层拥有

事件：

```text
visual:track_started
visual:track_updated
visual:track_identity_matched
visual:track_temporarily_lost
visual:track_ended
```

内部消费者可订阅完整生命周期；只有需要 Ghost 反应的少量事件才转换成 MOSS Signal。

### 4. Track ID 只在运行时 encounter 内稳定

第一版不承诺：

- 进程重启后保持同一 ID
- 人离开较长时间再回来仍是同一 ID
- 跨摄像头或跨活动重识别

这些属于更高层的 Encounter Binding 或强身份能力。

### 5. HeadTracker 按 track_id 工作

HeadTracker 的目标从姓名字符串改为：

```text
set_target_track_id(track_id)
```

是否允许追踪由上层 Attention Arbiter 决定，而不是通过“名字是不是纯字母”判断。

## Proposed Architecture

```text
FaceBackend detections
  -> VisualTracker
       -> stable VisualTrack[]
       -> lifecycle events
  -> Perception
       positions reference track_id
       strong identity is optional metadata
```

共享消费者：

```text
PresenceDetector
SpatialListeningService
EncounterIdentityService
HeadTracker
Vision context
Proactive Interaction
```

## Cross-Feature Development Order

```text
现有视觉与交互基础
        │
        ▼
1. visual-track-foundation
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

顺序说明：

1. Visual Track Foundation 最先统一 track_id、生命周期和 HeadTracker 目标。
2. Spatial Listening 与 Conversational Acquaintance 可并行：前者负责哪里在说话、看向哪个 track；后者负责该 track 在当前情境中叫什么。
3. Person Reacquisition 在 Spatial 的 Attention Arbiter 可用后实现，消费 track、空间线索和任务状态。
4. Speaker Identity Fusion 后置：消费 Spatial 的 active speaker track 和 Conversational 的 PersonCard，再增加声纹与匿名 cluster。
5. 固定波束是 Spatial 的后续阶段，不阻塞声纹 MVP。
6. WiFi 远程 DoA 是适配阶段，不阻塞 Lite 闭环。
7. Show Person Preparation Phase 1 可立即并行；Phase 2 再接现场人物认识，照片相似性最后评估。

## Delivery Phases

### Phase 1：模型与兼容迁移

- 给 Position 增加 `track_id`
- 将 FaceTracker 内部 tid 暴露为稳定字符串
- 分离 `display_label` 与 `strong_identity_name`
- 保持旧 `name` 兼容，逐步迁移消费者

### Phase 2：生命周期事件

- 建立 track started / lost / ended 事件
- PresenceDetector 改为消费 `track_id`
- 强身份匹配时只更新 track metadata，不替换 track ID
- 为内部服务提供 snapshot/query 接口

### Phase 3：追踪消费者迁移

- HeadTracker 改为按 track_id
- Spatial Listening 使用 track_id
- Encounter Identity 使用 track_id
- Vision context 根据 metadata 生成显示标签

## Acceptance Scenarios

1. 陌生人从 `visitor_3` 被识别为 Alice 时，`track_id` 保持不变。
2. 两个人交换画面位置时，只要空间追踪仍可信，track ID 不互换。
3. HeadTracker 可以追踪陌生 track，不需要先录入人脸。
4. 人物短暂丢帧后恢复时保持 track；超过结束阈值后生成新 track。
5. Encounter Identity 删除或修改姓名绑定不会改变视觉 track。

## Implementation Notes

- 当前 FaceTracker 已有内部数值 tid，可优先复用，不需要重写全部追踪算法。
- 当前 `PresenceDetector.replace_id()` 是因为 visitor 名称会被真实姓名替换；稳定 track_id 后这条迁移路径应逐步删除。
- embedding 仍可保留在短期 Perception 中供视觉后端使用，但 track contract 不负责长期保存。
- 本 feature 是后续空间听觉和现场人物认识的共同前置，应该优先完成。
