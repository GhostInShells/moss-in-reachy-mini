---
created: 2026-07-13
depends:
- semi-scripted-course-model
description: 演出时的话筒流转：speaker 状态机（消费谱面 speaker diff）、human 拍 cue 匹配、 打断→跟随→回归闭环、显式口令交接。争论点
  2（cue 精度）在此实测。
milestone: null
priority: P2
status: abandoned
status_note: 随 SCORE 路线废止;话筒交接由 outline-five-state-course 的五状态+显式口令承载
title: 话筒交接与节奏回归
updated: '2026-07-14'
---

# 话筒交接与节奏回归

> Use `moss features set-status speaker-handoff-rhythm <status> -m "note"` to update state.

## Motivation

讲课阶段要能切换人讲/AI 讲，产生互动感的同时还能回归预设的故事节奏。《你说我画》验证了
AI 有能力语义联想**自由跟随**人类（人念"武陵人捕鱼为业"→ AI 自选素材上屏），但"跟随中
还能对上谱面 cue、岔题后能回到坐标系"尚未验证——这是剧本线三问题中唯一留有未拍板争论点
（争论点 2：cue 精度）的 feature。

完整讨论记录：[../semi-scripted-course-model/design/MOSHI_COURSE_DESIGN.md](../semi-scripted-course-model/design/MOSHI_COURSE_DESIGN.md) 第六节（speaker 双模式设计，已拍板）。

## Design Index

- 总设计：[../semi-scripted-course-model/design/MOSHI_COURSE_DESIGN.md](../semi-scripted-course-model/design/MOSHI_COURSE_DESIGN.md) 第六节（差异分析/最小格式改造/不做清单）
- Key design documents: `design/`
- Key discussion records: `discuss/`

## Key Decisions

- **本 feature 只做 speaker 的"执行"，不做"表达"**：speaker 字段、大纲 `[H]/[A]` 标记等
  数据结构归 semi-scripted-course-model；本 feature 是消费这些数据的演出运行时——
  状态机读相邻拍 speaker diff 即知交接点在哪。
- **显式口令交接先行，隐式检测后置**：谁在讲以谱面声明 + 显式口令（"交给你了"/"回来"）为准，
  AI 不猜"人好像想说话了"。**拒绝**：隐式话筒检测——不可靠且调试地狱，等显式版跑顺再议。
- **两种运行姿态的本质差异是时钟**：ai 拍 AI 自己是节拍器（自推进）；human 拍人的语音流是
  节拍器（AI 监听匹配 cue → 渲染）。视觉半边（stage/hard/soft/free）两种姿态完全共享。
- **打断→跟随→回归依赖常驻大纲坐标系**：回归的不只是位置，是"位置 + 话筒状态"——
  落点处该听还是该说，靠大纲行上的 `[H]/[A]` 一眼可知。
- **争论点 2（cue 精度）在此实测**：每拍精确 cue（可控但 AI 匹配负担重）vs 默认虚化、
  仅 hard 拍精确（松弛但可能抢拍）。无先验倾向，用人主讲拍的真实排练数据拍板，结论反写格式。

## Implementation Notes

- 排期推论：第一门端到端课是纯 AI 主讲（无 cue 匹配负担），只需 feature 1+2——
  本 feature 晚启动不阻塞主线。
- 备课阶段的"人排练 AI 跟随"用的是自由跟随（已验证能力），不依赖本 feature 的 cue 匹配；
  cue 在备课中被创造，在演出中被匹配——这是 2 和 3 不互相依赖的原因。
- ~~TRACE 里天然会录下备课排练中的"岔题→跟随→回归"样本~~（TRACE 已撤销，见总设计第九节）：
  争论点 2 与回归机制的实测依据改为排练现场的人工即时反馈（"接太慢了"当场就说），
  Conversation 认知记录可辅助回看；若将来确需跨场统计，按第九节复活条件重议。