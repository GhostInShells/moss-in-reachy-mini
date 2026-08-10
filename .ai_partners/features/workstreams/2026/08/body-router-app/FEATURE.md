---
title: Body Router App
status: draft
priority: P3
created: 2026-08-10
updated: 2026-08-10
depends:
  - bumi-app-development
  - bumi-streaming-audio
milestone: 待 F1/F2 命令面稳定后落地
description: >-
  通用命令面 + 能力清单 + 薄路由(bodies/controller),让 MOSS 只对稳定契约说话,
  不关心具体躯体。契约从 reachy/bumi/g1_sim 真实交叉能力反推,暂保持模糊。
---

# Body Router App

> Use `moss features set-status body-router-app <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

让 MOSS/Ghost 无需关心具体躯体,通过通用命令控制任何躯体。目前 reachy_mini、g1_sim、
bumi 各说各话;目标是定义一份稳定契约 + 能力清单,中间层(bodies/controller)做翻译/门控。

**本工作流当前刻意保持模糊**: Bumi 开发过程中会暴露更多真实交叉点,契约定稿应被真实能力驱动,
而不是被架构想象驱动。当前只需守住几条边界原则,不提前造大而全的抽象。

## Design Index

- 权威开发指南: `.moss_ws/apps/bodies/bumi/docs/Bumi 综合使用文档.md`
- 主工作流: `.ai_partners/features/workstreams/2026/08/bumi-app-development/`
- 音频工作流: `.ai_partners/features/workstreams/2026/08/bumi-streaming-audio/`

## Key Decisions

- **K1(契约从能力反推)**: 通用命令面从 reachy/bumi/g1_sim 的真实交叉能力反推,不预设大而全 schema。借用 g1_sim 原则:"能力边界决定指令集"。
- **K2(命令命名铺垫)**: F1/F2 的 Bumi 命令命名沿用 g1_sim 语义约定;每稳定一个命令就进入契约草稿(见 parent feature K4)。
- **K3(边界:router 绝不碰 SDK)**: bodies/controller 只调各躯体 app 的 channel,不 import 厂商 SDK。这是防 god object 的硬边界。
- **K4(speak 是零翻译参照)**: `say` 本就框架级躯体无关,是"通用命令长什么样"的参照系。
- **K5(能力降级)**: 不支持 = 明确返回"该躯体不支持",不静默失败也不硬凑(如 Bumi 无头部,look_at 靠腰 yaw + 整机转并注明)。

## Implementation Notes

<!-- 待 F1/F2 落地后填充。当前只记录边界原则,不写实现细节。 -->
