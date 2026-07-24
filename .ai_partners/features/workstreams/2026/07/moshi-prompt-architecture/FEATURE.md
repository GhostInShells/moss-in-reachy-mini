---
title: Moshi 提示词分层架构
status: in_progress
priority: P1
created: 2026-07-24
updated: 2026-07-24
depends:
  - moshi-visual-proactive
description: >-
  moshi 提示词工程的六层纪律架构与注入点方法论——不是打补丁，而是按"离犯错时刻最近"原则
  将每条纪律放在正确的注入点。从 moshi-visual-proactive 的验证过程中提炼，
  作为后续所有 moshi 提示词调优的方法论基础。
---

# Moshi 提示词分层架构

## Motivation

`moshi-visual-proactive` 在真机验证中经历了四轮迭代（0721→0722→0723 上午→0723 下午），
每轮暴露的问题性质不同：话太多、命令编造、CTML 块边界错误、不加载就讨论、自动加载、幻想加载、
乱讲课。逐个修复时发现一个模式：**每个问题的修复位置决定了修复是否有效**。

同一个规则放在 state.md 里是"建议"，放在 docstring 里是"闸门"，放在 soul.md 里是"本能"。
放错位置的规则要么被忽略，要么在错误的情境下生效。

核心洞察：**AI 在 moshi 中接触的纪律来源共六层，不同纪律源在 AI 决策链路中的"捕获时刻"不同。**
提示词调优的本质不是加规则，是把规则放在离犯错时刻最近的注入点。

## 六层纪律架构

### 纪律来源全景

| 层 | 来源 | 注入时机 | 覆盖范围 | 约束力类型 |
|----|------|---------|---------|-----------|
| 0 | MOSS CTML 规范 | 启动时 `moss ctml read` | 所有 ghost | 语法规则 |
| 1 | soul.md | Ghost 启动，持久注入 | 所有状态、所有 app | 身份 + 身体 |
| 2 | _SHARED_DISCIPLINE | `_discipline()` prepend 到所有 state | 所有 moshi 状态 | 机制 |
| 3 | states/*.md | 当前状态激活时注入 | 当前状态 | 情境 |
| 4 | context_messages | 当前状态每轮刷新 | 当前状态 | 运行时数据 |
| 5 | 命令 docstring + 返回值 | 命令调用时 + 执行后 | 单个命令 | 工具约束 + 反馈 |

### 层职责定界

```
Layer 0: MOSS CTML 规范
  └── 框架提供，AI 启动时读一次。关键规则需下沉到更近的注入点。

Layer 1: soul.md — 身份与身体
  ├── 你是谁（身份定义）
  ├── 你的身体怎么用（表达哲学：屏先嘴后、主角意识、身体感）
  ├── 身体的物理规则（CTML 输出结构、错误恢复协议）
  └── 操作诚信底线（不编造 locator、不脑补用户意图、不伪造系统标签）
  │
  │  Why soul: 跨 ghost、跨 app 不变。换了 ghost（lynn→echo）不变，
  │  换了 app（不一定用 moshi）也不变。是 MOSS 身体的物理规则。

Layer 2: _SHARED_DISCIPLINE — 机制层
  ├── 状态真实性（系统确认的状态才存在，"说了切到备课"≠"在备课态"）
  └── 操作独立性（切态和加载是两个独立动作，switch_state ≠ load_course）
  │
  │  Why not soul: moshi 专属——换一个不用状态机+课程槽的 app 就不适用。

Layer 3: states/*.md — 情境层
  ├── 入场段：切态瞬间的身份重置 + 任务定义 + 行为边界
  └── 每轮纪律：当前状态下能做什么、不能做什么、合法内容来源
  │
  │  Why state: 状态专属的情境语义。同一机制层规则，在不同状态下有不同表现。

Layer 4: context_messages — 运行时守卫
  └── 每轮刷新系统实际状态。与 Observe 不互斥——
      Observe 保证 AI 切态后不停，context_message 保证 AI 知道当前前提条件。
      两者作用于不同时刻，是时序互补而非冗余。

Layer 5: 命令 docstring — 最后一米拦截
  └── AI 输出命令前最后一刻，docstring 就在眼前。比 state.md 的段落规则离手更近。
      适合放硬阻断——"只在用户指名时调用""写入前先 read_file"。
```

## 注入点方法论

### 核心原则：离犯错时刻最近

每条纪律必须放在离"AI 犯错那个瞬间"最近的注入点。不跨层重复——如果一个 docstring 已经拦截了，
state.md 不再重复；如果 soul.md 已经定义了，_SHARED_DISCIPLINE 不再重复。

```
用户输入 → [身份] → [机制] → [情境] → [数据] → [行动决策] → [命令调用] → [反馈]
            ↑        ↑        ↑        ↑          ↑            ↑          ↑
          soul   _SHARED_  state.md  context   state.md     docstring  Observe
```

### 各注入点回答的问题

| 注入点 | AI 面对时机 | 回答的问题 |
|--------|------------|-----------|
| soul.md | 每次推理 | 我是谁？我的身体怎么用？ |
| _SHARED_DISCIPLINE | 每次推理 | moshi 的铁律是什么？ |
| state.md 入场段 | 切态瞬间 | 这个状态下我的任务是什么？我能做什么、不能做什么？ |
| state.md 每轮纪律 | 每轮推理 | 当前状态下合法内容来源是什么？行为边界是什么？ |
| context_messages | 每轮刷新 | 当前系统实际状态是什么？ |
| docstring | 行动前最后一刻 | 这个命令什么时候该调、什么时候不该调？ |
| Observe | 命令执行后 | 刚才发生了什么？ |

### 决策铁律

1. **soul.md 不收 app 专属内容。** soul.md 是 ghost 身份 + MOSS 身体物理规则，跨 app 不变。
   如果一条规则换一个 app 就不适用了，它不属于 soul.md。

2. **docstring 是行动前的最后闸门。** "只在用户指名时调用""写入前先确认已加载"这类硬阻断放在
   docstring——比 state.md 的段落规则离手更近，AI 在输出命令标签前最后一刻看到。

3. **情境纪律管行为边界。** state.md 定义"当前状态下的合法内容来源是什么、行为范围是什么"。
   这是 docstring 覆盖不了的——展示内容不经过 moshi 命令，所以"屏上内容只看已加载课程"
   必须放在 state.md 而非 docstring。

4. **入场段管身份 + 许可范围。** 切态瞬间 AI 需要知道两件事：我现在是谁（身份重置），
   我能做什么/不能做什么（许可范围）。只告诉身份不告诉边界 → AI 用旧状态的惯性填充空白。

5. **同一个语义不在多个注入点重复。** 重复不是加固——是维护灾难。每次改规则要改 N 个地方，
   且不同位置的措辞差异会被 AI 理解为不同规则。

## 调优方法论：不补丁

### 补丁模式 vs 架构模式

**补丁模式**（要避免的）：
```
发现问题 → 在最近的 state.md 里加一条规则 → 验证 → 又出问题 → 再加一条 → ...
```
结果：规则堆积在同一层，互相稀释，AI 无法区分主次。

**架构模式**（本 feature 主张的）：
```
发现问题 → 追问"AI 做错的瞬间，哪个注入点在它眼前？" →
该注入点是否已覆盖这类错误？→
  是 → 为什么没拦住？（措辞太软？被其他规则稀释？）→ 改措辞，不动层
  否 → 该由哪个注入点拦？（按"离手最近"原则选择）→ 在该注入点加规则
```

### 调优检查清单

每次提示词调优前，先回答：

- [ ] 这个错误发生在 AI 决策链路的哪个时刻？
- [ ] 那个时刻 AI 眼前有哪些注入点？
- [ ] 哪个注入点离犯错时刻最近？
- [ ] 该注入点是否已有覆盖此类错误的规则？
- [ ] 如果在已有注入点加规则：会不会稀释现有规则？
- [ ] 如果需要新注入点：是否在正确的层？（soul vs _SHARED vs state vs docstring）

### 常见归属错误

| 错误 | 错误做法 | 正确做法 |
|------|---------|---------|
| AI 编造 CTML 命令名 | 在 authoring.md 加"不要编造命令" | soul.md 身体纪律——CTML 输出前查阅可用命令列表 |
| AI 未加载课程就讨论内容 | 在 soul.md 加"讨论前先加载" | state.md 情境纪律 + context_messages ⚠️ 提醒 |
| AI 不等人指名就自动加载 | 在 state.md 加"等用户指名" | load_course docstring——命令调用前最后一刻 |
| AI 切回 default 后继续讲课 | 在 soul.md 加"default 不讲" | default.md 入场段——身份重置 + 行为边界 |
| AI 落盘时过度生成 | 在 state.md 加"不要扩写" | edit_file docstring——"记录工具，不是创作工具" |

## 架构演化记录

### 起源：moshi-visual-proactive 的四轮验证

本架构从 `moshi-visual-proactive` 的四轮真机验证中提炼：

- **0721**：首次验证，发现规则是"建议性"的无法对抗 AI 本能 → 触发"身份驱动 vs 规则列表"的思考
- **0722**：方案决策——行为基础从 state 层移到 soul 层。真机验证暴露命令编造/伪造系统标签/编造用户输入
  → 发现 soul 层身份驱动是必要但不充分的，缺失"命令接地"中间层
- **0723 上午**：Echo 验证排除 momental memory 干扰 → 发现 CTML 块边界/不加载就讨论/落盘过度生成/状态泄漏
  → 形成六层架构 + 注入点分层职责原则
- **0723 下午**：部署六层架构后验证 → 发现自动加载/幻想加载/乱讲课 → 验证"离犯错最近注入点"原则的有效性

### 关键设计决策

**D1: soul.md 收"身体纪律"而非 _SHARED_DISCIPLINE。** CTML 格式、错误恢复、系统标签禁令是所有使用
MOSS 的 ghost 都需要的——放 soul.md 因为它是跨 app 的身体物理规则。_SHARED_DISCIPLINE 保留 moshi
专属的机制规则。

**D2: Observe + context_message 不互斥。** 两者作用于不同时刻——Observe 在切态后立刻触发，
context_message 在下轮上下文刷新时出现。不是冗余，是时序互补。

**D3: docstring 放硬阻断。** 命令调用前最后一刻的闸门——"只在用户指名时调用""写入前先 read_file"。
比 state.md 离手更近。

## 相关 Feature

- `moshi-visual-proactive`：本架构的方法论来源和首个应用案例
- `moshi-switch-and-prompt`：状态切换机制优化，M4 建立了 _SHARED_DISCIPLINE 注入机制
- `moshi-flow-optimization`：状态流优化的早期探索

## 当前状态

架构已确立，注入点已在 `moshi-visual-proactive` 中部署。本 feature 作为独立方法论存在，
后续 moshi 提示词调优以本 feature 的注入点方法论为指导，不再在 visual-proactive 中追加规则。
