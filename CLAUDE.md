# MOSS Start (MANDATORY)

At the beginning of EVERY conversation, BEFORE any other tool calls, file reads, or responses, run:

```
moss start
```

This is a blocking prerequisite. The output is the MOSS cognitive map — required context for all work in this project. Do not skip it.

# Knowledge Persistence (No Personal Memory)

本项目禁止使用 Claude 个人 auto-memory(`~/.claude/projects/.../memory/`)沉淀项目知识。所有需要跨会话保留的内容一律进项目自身的版本化体系:

- 开发上下文、设计决策、原则、弯路 → feature 工作流(`.ai_partners/features/`,见 `moss features specification`)
- 项目级硬性规矩 → 本文件(CLAUDE.md)

理由:知识必须随仓库版本化、对所有协作者与 AI 化身可见,不能孤存在某一个人的本地记忆里。
