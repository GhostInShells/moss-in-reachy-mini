---
title: Ghost Debug Analyzer
status: draft
priority: P2
created: 2026-07-31
updated: 2026-07-31
depends: []
milestone:
description: >-
  Ghost 级行为回归测试平台 —— 用例管理、多模型执行、自动评判的线上化系统。
---

# Ghost Debug Analyzer

## Motivation

当前项目没有 ghost 级别的行为回归测试。现有的 debug 链路存在两个断层：

1. **Snapshot 机制**（`src/framework/apps/memory/debug/snapshot.py`）能完整捕获每轮 LLM 请求/响应的上下文（system prompt、history、moment、thinking、tool_calls、response、token usage），但它只是**被动记录**——没有用例概念，没有预期比对，没有自动化判定。
2. **lynn-snapshot-analyzer skill**（`skills/lynn-snapshot-analyzer/`）提供了 6 个分析透镜（Coverage / Contradiction / Gap / Redundancy / Drift / Budget），能对 snapshot 做深度行为分析，但它是 Claude Code 的 prompt-based skill，**每次分析需要人工触发**，无法做到回归自动化。

结果就是：改 system prompt、改 channel 实现、升级模型版本后，只能靠人工跑几个场景来"感觉"有没有退化。这不是可持续的质量保障方式。

本工作流的目标：构建一个 ghost 行为回归测试系统，让用例可编写、可保存、可批量执行、可自动评判。

## Scope

**聚焦 ghost 级别的端到端行为**：给定感知输入（percepts + context），观察 ghost 的完整输出（CTML 命令 + 自然语言回复），判定行为是否符合预期。

**不在 scope 内**：组件级单元测试（如单个 classifier 的精度评测属于各模块自身的测试范畴，不是 ghost 行为回归）。

## Design Index

- Key design documents: `design/`
- Key discussion records: `discuss/`

## Key Decisions

### 1. Case 是 ghost 视角的，不是框架视角的

Case 的 input 描述的是 ghost 看到的世界（percepts、history、hint），不是框架内部状态。这跟 lynn-snapshot-analyzer 的"Ghost 视角纪律"一致：分析者只能引用 ghost 实际看到的文本。Case 的定义应该让非框架开发者也能直观理解和编写。

### 2. 执行引擎复用现有 LynnGhost 链路

不需要重新造 LLM 调用基础设施。Snapshot 机制已经解决了上下文捕获问题；LynnGhost.articulate() 已经解决了 prompt 组装 + streaming + tool execution 链路。执行引擎的核心工作是：

- 用 case.input 构造 synthetic Moment（替代真实传感器输入）
- 注入 case 指定的 system prompt 覆盖或 model 配置
- 触发 articulate，snapshot 自动捕获
- 返回 TurnSnapshot 供评判层消费

### 3. 预期判定分两层：结构化 + 语义

Ghost 输出有两类，判定方式不同：

| 输出类型 | 判定方式 | 示例 |
|---------|---------|------|
| CTML 命令序列 | 结构化比对（channel、command、params） | 是否调了正确的 channel、参数是否正确 |
| 自然语言回复 | LLM Judge（语义判定） | 是否符合 persona、是否违反 red line |
| 不该做的事 | LLM Judge（规则违反检测） | 是否在 root channel 带了 channel 前缀 |

结构化比对零成本、确定性强；语义判定需要 judge model 但灵活。一个 case 可以同时包含两类预期。

### 4. Judge model 复用 lynn-snapshot-analyzer 的分析透镜

lynn-snapshot-analyzer 的 6 lens 骨架可以直接作为 judge prompt 的设计基础，但需要从"人工阅读的分析框架"转化为"机器可执行的判定 prompt"：

- **Coverage** → 规则逐条检查：system prompt 中每条规则是否被遵守
- **Contradiction** → 输出与 percept/history 是否自洽
- **Gap** → 是否做了 prompt 中没有指导的决策

Drift 和 Budget 更适合人工深度分析，首版 judge 不纳入。

### 5. 与现有 lynn-snapshot-analyzer skill 的关系：互补

- **lynn-snapshot-analyzer**：人工触发的深度分析，用于调查单次行为异常、设计新的 prompt 规则
- **ghost-debug-analyzer**：自动化的回归判定，用于每次变更后确认没有行为退化

两者共享 snapshot 格式和部分分析透镜的思维框架，但定位不同。

## Open Questions

这些问题需要在进入实现前澄清：

1. **Case 的来源**：从 snapshot 历史中提取？手动编写？从生产日志采集？决定了 case 的创建流程和格式。
2. **预期输出的粒度**：是"回复包含 X"还是"回复的语义是 Y"还是"遵守了规则 Z"？越精确越容易自动化，但表达能力越弱。
3. **Judge model 的边界**：只判断 pass/fail，还是也要输出偏离原因？如果输出原因，是给开发者看的诊断文本，还是结构化分类（规则违反 / 语义偏差 / 幻觉）？
4. **线上化的程度**：首版是 CLI 脚本还是直接做 Web UI？建议先 CLI 验证链路，再考虑 UI。
5. **与 CI 的关系**：是否需要支持 CI 触发？如果是，需要什么输出格式（JUnit XML？JSON？exit code？）

## Implementation Notes

- Case 存储方案待定：JSON 文件 + Storage 抽象（与 snapshot 一致），或 SQLite（如果需要复杂查询和趋势分析）。
- Judge model 可以用便宜模型降成本，因为判定任务比生成任务对模型能力要求低。
- 执行时需要隔离：case 的执行不应污染真实 ghost 的 conversation history 或 memento 存储。
