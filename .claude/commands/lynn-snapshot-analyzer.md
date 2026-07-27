---
description: 分析 Lynn debug 快照，对比预期与实际行为
argument-hint: "<turn> <预期描述>"
---

加载 `skills/lynn-snapshot-analyzer/SKILL.md` 并按照其中的方法论执行分析。

**首先运行解析工具**获取 ghost 视角上下文（不要直接读原始 JSON）：
- `#N` → `python skills/lynn-snapshot-analyzer/parse_snapshot.py --turn N --no-system-prompt --no-memento --max-history 4`
- `#N #M` → `python skills/lynn-snapshot-analyzer/parse_snapshot.py <path> <path> --summary --no-system-prompt --no-memento`
- `last` → `python skills/lynn-snapshot-analyzer/parse_snapshot.py --last 1 --no-system-prompt --no-memento --max-history 4`
- `all` → `python skills/lynn-snapshot-analyzer/parse_snapshot.py --last 999 --summary --no-system-prompt --no-memento`

默认跳过 system_prompt 和 memento（agent 已从 SKILL.md 和常识了解这些）。如果分析中发现某个问题需要查 system prompt 或 memento 中的具体原文，再单独跑一次不加过滤的命令取对应 section。

然后在解析输出上执行 lens 分析（Coverage/Contradiction/Gap 为默认 lens）。
