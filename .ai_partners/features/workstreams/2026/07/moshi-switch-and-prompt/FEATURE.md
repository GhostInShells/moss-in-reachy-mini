---
created: 2026-07-19
depends:
- moshi-flow-optimization
- outline-five-state-course
description: 优化 moshi 状态切换机制（switch_state Observe 回归）与提示词行为时机明确化；重新评估 discussing 状态的保留意义
milestone: null
priority: P1
status: draft
status_note: 三问题已定位，待设计方案
title: moshi 状态切换与提示词优化
updated: '2026-07-19'
---

# moshi 状态切换与提示词优化

> Use `moss features set-status moshi-switch-and-prompt <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

`moshi-flow-optimization` 修了正确性 bug、把不变量沉进代码、重写了 authoring 纪律，
`outline-five-state-course` 建立了五状态模型本体。两轮落地后实机使用暴露出三个"想得不够细"的问题：

1. **switch_state 无 Observe**：框架 StatefulChannel 内建的 `switch_state` 只返回固定
   文案（`"started current state \`xxx\`"`），不返回新状态的纪律全文。AI 切态当轮
   看不到新状态的行为准则——虽然下一轮 context_messages 会注入新状态的 md，但切换
   那一刻的"接棒"信息为空。这是迁移到 StatefulChannel 时的已知取舍（"Observe 返回
   纪律全文钉状态红利改由 context_messages 常驻注入兼代"），但取舍本身值得重新审视：
   切态是一个信息密度极高的动作，当轮 Observe 应该有足够的上下文让 AI 立刻切换行为模式。

2. **discussing 状态保留意义不强**：discussing（自由对话）的核心场景是"讲课中暂停、
   答问展开、防剧透"。但 authoring.md 已明确"备课中人想聊/讨论不切 discussing"，
   且气闸条款已覆盖短答场景。discussing 的独立存在价值需要重新评估——保留、合并进
   其他状态、还是重新定义其职责边界。

3. **提示词行为时机不明确**：states/*.md 的出口表写了"什么时候该做什么"，但判据不够
   精确——AI 有时在 default 态直接 create_course + load_course（尽管纪律说建课属备课态），
   有时先 switch 再 create。类似地，load_course 在 authoring 态"换备另一门课"和
   "参照翻阅"是同一命令不同意图，但提示词没有给出清晰的场景区分。

三个问题共同的根因：**把机制能做的事交给提示词，提示词又写得不够精确**——与
`moshi-flow-optimization` Key Decision 3（"不变量归代码，判断归纪律"）同一模式。

## Design Index

- 前序 feature：`outline-five-state-course`（五状态模型本体）
- 前序 feature：`moshi-flow-optimization`（第一轮落地反馈，不变量沉代码 + authoring 重写）
- 前序 feature：`moshi-watchdog-debt`（看门狗回退，恢复单次 provide_channel）
- 框架 switch_state 实现：`ghoshell_moss/core/py_channel.py:554-573`

## Key Decisions

<!-- 待设计方案后填充 -->

## Open Questions

1. **switch_state Observe**：框架 `switch_state` 返回类型是 `str` 而非 `Observe`——
   是在 app 层 wrap 一层（加个自定义 `_switch_state` 包装命令），还是改框架签名？
   如果要返回纪律全文，是返回完整 md 还是摘要（出口表 + 关键纪律条款）？

2. **discussing 去留**：
   - 保留但缩小职责：只做"讲课中途暂停讨论"，与 authoring 态内聊天明确分界？
   - 合并进 narrating/following：把"暂停讨论"作为气闸条款的扩展（长答场景）？
   - 直接删除：气闸覆盖短答、authoring 覆盖备课中聊天，"暂停长讨论"作为独立状态
     的边际收益是否值得维护一个状态的开销（状态 md + context 配方 + 出口表 + 测试）？

3. **提示词行为时机**：
   - create_course 是否应该从 default 态命令表中移除（只挂在 authoring 态），
     让"备一下 X → switch → create"的编排成为唯一路径？
   - authoring 态内 load_course 的两种用途（换课 vs 翻阅）是否需要不同的提示词表述？

4. **上下文注入时机**：如果 switch_state Observe 不返回纪律全文，能否把新状态的
   context_messages 注入提前到切换当轮（目前是下一轮才生效）？这涉及框架
   StatefulChannel 的 context 刷新时序。

## Implementation Notes

- 改动范围预计：`apps/ui/moshi/main.py`（switch_state 包装/命令显隐）、
  `states/*.md`（提示词精确化、discussing 评估）、`tests/test_state_machine.py`
  （新契约测试）
- 框架层改动（如果 switch_state 返回类型从 `str` 改 `Observe`）影响面需评估：
  所有使用 StatefulChannel 的 app 都会受影响
