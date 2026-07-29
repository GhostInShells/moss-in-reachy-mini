---
title: Chart Series Focus
status: in-progress
priority: P2
created: 2026-07-29
updated: 2026-07-29
depends: []
milestone:
description: >-
  chart_action 新增系列级强调:focus 一条线(线/点加粗+全点数值),其余系列
  回归原样;reset 一键还原。服务讲课时"分别讲两条曲线"的节奏。
---

# Chart Series Focus

> Use `moss features set-status chart-series-focus <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

Moshi课堂系统 00 章开场用一张双折线图讲"传统讲授 vs 互动讲法"的注意力对比。
实演(debug 快照 000505–510)暴露了表达力缺口——Peter 要的五拍效果:

1. 有图例,观众知道两条线各是什么;
2. 先高亮"30秒"单点,点放大、数值浮现;
3. 讲红线:整条线加粗、点加粗、**每个点的数值都出现**;
4. 讲绿线:红线恢复正常,绿线同样加粗+全点数值;
5. 恢复正常。

现有 `set_chart_action` 只有点级 highlight/downplay(hover 语义),
没有"聚焦一整条系列"的动作;单点数值浮现其实已被 moss-dark 主题的
emphasis.label 覆盖,缺的是 3/4/5。

## Design Index

- 设计要点记在本文;模型向说明在 `viewkit/layouts/home/LAYOUT.md` chart 节。

## Key Decisions

- **扩展 chart_action 动词,不加新字段**:`chart:N focus 系列名` / `chart:N reset`。
  chart_action 已是 str 桥字段(seq 重触发机制现成),纯 orb.js 改动,
  命令面零变化,manifest 测试不受影响。
  (否决:update_charts 整 spec 重投——每拍重发全量 JSON,剧本冗长且
  CTML 出错面大,实演已因 `&` 转义炸过两轮。)
- **focus 的"其余系列恢复原样"以 pristine spec 为准**:宿主 `__ecSpec`
  留着原始 JSON,focus 时按原始值重建每个系列的 lineStyle/symbolSize/label,
  被聚焦者叠加加粗+全点 label。这样 focus 红→focus 绿 天然满足
  "红线恢复正常",不需要状态机。
- **reset = setOption(pristine, notMerge) + downplay**:一条命令回到初始画面。
  downplay 保持原语义(只取消点级高亮),不合并进 reset——两者节奏用途不同。
- **图例不做代码强制**,LAYOUT.md 写成规范:多系列图必须带 `"legend":{}`。

## Implementation Notes

- 单点"数值浮现"来自主题 line.emphasis.label(fontSize 22 bold),
  highlight 动作即触发,无需新代码——五拍中的第 2 拍是零改动。
- focus 对非聚焦系列必须显式写回默认值(width 2 / symbolSize 8 /
  label show:false 与 pristine 合并):ECharts setOption 是深合并,
  传空对象不会撤销上一次 focus 留下的加粗。
- 改 orb.js 须递增文件内 VER(布局开发纪律)。
- 剧本语汇(00-attention-hook.md):"聚焦'传统讲授'整条线(线点加粗、
  全部数值浮现)"→ focus;"图表恢复正常"→ reset。