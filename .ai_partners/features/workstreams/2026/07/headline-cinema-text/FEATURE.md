---
title: Headline Cinema Text
status: in-progress
priority: P2
created: 2026-07-29
updated: 2026-07-29
depends: []
milestone:
description: >-
  home 布局新增 headline 影院大字层：一行巨字整屏压场，新行把旧行顶到屏缘；
  舞台有内容时自动降为底部字幕条，不遮挡、不改变其他内容的布局。
---

# Headline Cinema Text

> Use `moss features set-status headline-cinema-text <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

MOSHI 课堂（Moshi课堂系统课程）需要"电影字幕卡"式的表达：开场钩子、问答揭晓时，
一行纯文字整屏出现压场；再上一行新的（如答案），旧行（如问题）被顶到屏缘缩小。
此前纯文字最大载体是 note 浮卡（xl = 24px），完全撑不起这个场面。

两个核心需求（Peter 口述）：

1. **独占压场**：像电影整屏出一行字，非常震撼；新行把旧行往上挤。
2. **共存让位**：headline 是覆盖层新增内容，**绝不能影响其他内容的布局**。
   舞台有内容时（如一张 boost 独占的图，或五张图平铺+一张独占），headline
   要自动退到不碍事的位置（如舞台下方字幕条位），其他内容的排布一个像素都不动。

## Design Index

- 设计要点直接记在本文（规模小，无独立 design/ 文档）。
- 模型向使用说明：`viewkit/layouts/home/LAYOUT.md` headline 节。

## Key Decisions

- **独立覆盖层，不进体量三级制**。headline 不是 pane：不参与 focus/boost/arrival
  推导，不产生辅点卡，z-index 30（仅次于全屏光效 40）。这保证了"绝不改变其他
  内容布局"是结构性成立的——它根本不在布局流里。
  （否决方案：做成 stage 级 pane——会抢台、参与平铺，违背需求 2。）
- **字段建模 `headlines: list[HeadlineItem{text, dock}]`**，命令面全部由
  event_generator 自动生成（append/update/pop/remove/clear_headlines），不手写命令。
  dock（top|bottom）= 被新行顶替后退居的屏缘。
- **最新行即主角**：列表最后一项渲染为 hero（居中巨字），其余行按 dock 退居屏缘
  小字。"答案把问题顶上去"= 两次 append，无需专用命令。
- **两种模式按舞台状态自动切换**（需求 2 的实现）：
  - 影院模式（stage_count == 0）：hero 居中 6.5vw 巨字 + 暗场 veil。
  - 字幕条模式（stage_count > 0）：veil 消失，hero 缩为底部字幕条大小贴屏底，
    旧行以更小字号叠在其上方。纯 CSS class 切换 + transition，位置动画平滑。
  （否决方案：让 AI 手动指定模式——多一个参数、且 AI 忘切换就遮挡内容；
  由 stage_count 推导则永远不会盖住正在展示的内容。）
- **退居动画用 top/font-size 的 CSS transition**，元素不换父不重挂
  （foreach 按索引 keyed，append 只新增末尾元素）。
  （否决方案：flex 布局 + order——reflow 位移不走 transition，动画会跳变。）

## Implementation Notes

- 位置全部走内联 style 的 top 值（str + Var 拼 calc 表达式,
  ConcatVarOperation 已验证可用）；CSS 自定义属性经 Reflex style dict
  的传递未验证，未采用。
- hero 入场动画（hl-enter）只在元素挂载时播一次；hero→docked 是 class
  切换走 transition，不重播入场动画。
- 剧本语汇：【整屏大字】=append_headlines,【收大字】=clear_headlines,
  已写进课程 COURSE.md 视觉语汇与 LAYOUT.md。
- 纪律：大字讲完必须 clear（LAYOUT.md 已写禁忌);字幕条模式只是兜底,
  不是常驻字幕机制。
- 既有测试债：tests/test_home_layout.py 的 FakeState 早于 notes 字段,
  74 例既有失败与本 feature 无关；本 feature 的一致性由
  tests/test_layout_manifest.py 兜底（9/9 通过）。