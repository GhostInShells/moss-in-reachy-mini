---
description: 分析 Lynn debug 快照，对比预期与实际行为
argument-hint: "<turn> <预期描述>"
---

加载 `skills/lynn-snapshot-analyzer/SKILL.md` 并按照其中的方法论执行分析。

**首先运行解析工具**获取 ghost 视角上下文（不要直接读原始 JSON）：
- `#N` → `python skills/lynn-snapshot-analyzer/parse_snapshot.py --turn N`
- `#N #M` → `python skills/lynn-snapshot-analyzer/parse_snapshot.py <path> <path> --summary`
- `last` → `python skills/lynn-snapshot-analyzer/parse_snapshot.py --last 1`
- `all` → `python skills/lynn-snapshot-analyzer/parse_snapshot.py --last 999 --summary`

解析工具输出完整上下文，无过滤参数。需要聚焦某 section 时直接跳读即可。

然后在解析输出上执行 lens 分析（Coverage/Contradiction/Gap 为默认 lens）。
