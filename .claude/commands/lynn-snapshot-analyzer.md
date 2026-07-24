---
description: 分析 Lynn debug 快照，对比预期与实际行为
argument-hint: "<turn> <预期描述>"
---

加载 `skills/lynn-snapshot-analyzer/SKILL.md` 并按照其中的方法论执行分析。

目标快照：$ARGUMENTS 中指定的 turn（如 #6、last、#3 #5 对比）。

若用户未提供预期，默认启用 Coverage + Contradiction + Gap 三个 lens，
先输出 turn 事实摘要，再按严重程度列出疑点。
