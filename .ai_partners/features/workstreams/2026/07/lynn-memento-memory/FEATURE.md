---
title: Lynn Memento 记忆集成
status: completed
priority: P1
created: 2026-07-19
updated: 2026-07-19
depends: []
milestone:
description: >-
  Lynn 接入 MOSShell Aurelius 风格 Memento 轨迹记忆、检索纪律和异步反思旁路。
---

# Lynn Memento 记忆集成测试方案

> 状态：2026-07-19 集成落地。本文档指导验收 Lynn 接入 MOSShell Aurelius 记忆方案
> （Memento 轨迹 + grep 检索 + 记忆纪律 + 异步反思）后的效果。
>
> 设计依据：MOSShell 仓库 `Docs/Lynn-Aurelius-Memory集成技术评审.md` 的
> "首个可交付切片"（§11）。集成保持克制：**vendor 记忆层而非升级 wheel**，
> 旧 ConversationStore 保留为一键回滚后端，Lynn 的 thinking / flash / 打断
> 取消 / tool 表达语义零改动。

## 1. 集成了什么

```text
之前: 用户输入 → LynnGhost → LocalConversationStore (最近 5 轮线性 JSON)
之后: 用户输入 → LynnGhost → LynnMemory → Memento (.moss_ws/runtime/memento/)
                                ├─ staging: 每轮立即落盘, 进程退出不丢
                                ├─ mechanical commit: 每 3 个完成帧冻结为锚点(保真摘录索引)
                                ├─ 反思旁路: 小模型异步给 commit 追加释义 note (可失败)
                                └─ 模型上下文: 近 8 帧全量 + 早期 commit 折叠摘要(带打戳)
```

模型侧新增 CTML 能力（`memento` channel，search/show/log 检索结果自动回灌下一轮）：

| 命令 | 模型可见 | 作用 |
|---|:---:|---|
| `<memento:search keyword="..." />` | 是 | 逐字检索记忆轨迹，返回稳定地址与片段 |
| `<memento:show commit="..." />` | 是 | 按 commit 序号/id 前缀展开冻结原文 |
| `<memento:log />` | 是 | 列出 commit 锚点与当前释义 |
| `<memento:inspect />` | 否（运维） | 分支/暂存/反思状态 |
| `<memento:commit summary="..." />` | 否（运维） | 显式 semantic 锚点 |
| `<memento:reinterpret commit_token="..." summary="..." />` | 否（运维） | 人工追加释义 |

系统提示注入了记忆纪律：涉及具体事实且上下文不可见时，先检索、再展开核对、
查不到就如实说记不起来。

**刻意未移植**（与上游评审文档一致的克制边界）：curation 旁路（依赖 Ground/
Desktop，本仓库 wheel 无此能力）、上下文 token 预算（窗口由 detail_n/summary_m
帧数约束兜底）、fork/switch 分叉面（需要显式产品动作）、旧对话自动导入
（`runtime/conversations/` 原样保留只读）、身份路由（首切片统一匿名 owner）。

### 1.1 改造逻辑：为什么集成是这个形态

这次集成的体量是 **2781 行新增 + 209 行既有文件改造**。看似"只是拷了几个文件"，
实际的形态由三层决策构成，评审/复盘时应按此对照：

**第一层：能干净搬运，是上游架构刻意付过的成本，不是省事。**

vendored 的契约层（`memento/abc.py` 660 行 + `fs_memento.py` 635 行 +
`FORMAT.md` 333 行）在上游 MOSShell 是按"实现可丢弃、可移植、两个独立实现可
互读字节"的纪律设计的：

- **零内部依赖**：`abc.py` 只 import `re/abc/datetime/typing/pydantic/ulid`，
  一个 MOSS 内部模块都不碰。因此搬运只改了一行（绝对 import → 相对 import）；
- **payload 不透明（信封决策）**：Memento 存 `MomentRecord{id, created, type,
  payload}` 信封，从不拆看 payload。旧 wheel 的旧版 `Moment` 与新仓库的新版
  `Moment` 序列化后对 Memento 完全等价——这就是本仓库旧依赖（0.1.0b0 wheel）
  能直接对接、且**将来升级 wheel 后磁盘数据零迁移**的原因；
- **Ghost 适配层本来就薄**：上游 `AureliusMemory` 只做"调 Memento ABC + 渲染
  窗口 + grep 检索 + 机械摘录"，不含业务逻辑，所以 `lynn_memory.py`（412 行）
  是同构重写而非发明。

**第二层：搬的是"最小可交付切片"，不是全部记忆能力。**

上游完整记忆面约 8600 行（memento 1729 + aurelius 4499 + desktop 2361）。
本仓库只取 2781 行，砍掉的每一项都有明确理由：

| 未移植 | 上游行数 | 理由 |
|---|---:|---|
| curation 旁路 + Desktop/Ground | ~2500 | 依赖认知场契约，旧 wheel 无此体系，搬它等于连根搬 Desktop |
| 上下文 token 预算（_budget.py） | 103 | 依赖新仓库 `ResolvedModel` 契约；Lynn 短对话场景由 detail_n 帧窗口兜底 |
| fork/switch 分叉 CTML 面 | ~80 | 评审文档明确：分叉需要显式产品动作，首切片禁止 |
| witness.py（git 见证层） | 101 | 上游自身尚未接调度器 |
| 身份路由（person owner） | — | 评审文档阶段 3 能力，首切片统一匿名 owner，防误识别合并隐私 |
| 旧对话自动导入 | — | 评审文档要求独立离线导入器，明令禁止启动时自动导入 |

如果全量搬运，稳定仓库会被塞进一堆没有运行条件的探索性代码——那才是错误。

**第三层：改造点收口在三个既有接缝上，旧路径一行未删。**

Lynn 原有记忆链路的接缝只有三处：读历史 `model_history()`、写历史
`_persist_turn()`、生命周期 `__aenter__/__aexit__`。改造即在这三处做
`LYNN_MEMORY_BACKEND` 后端分流（+196 行），旧 ConversationStore 路径完整保留
——所以 `legacy` 回滚是真实路径回滚，不是"理论可回"。thinking/flash/打断
取消/tool 表达与"历史存在哪"正交，零改动。

**验证兜底**：51 个测试全过（15 个新 memento 主路 + 36 个旧测试钉在 legacy
后端锁定回滚行为）；全仓测试与集成前干净树基线逐一对照，仅有的 4 个失败系
既有问题（见 §3）；端到端链路在本仓库 venv 的旧版依赖下实测通过。

一句话总结：**集成的"简单"是上游"契约冻结、实现可丢弃"哲学的兑现，加上按
评审文档裁剪出的最小切片——不是简化了能力，而是推迟了没有运行条件的能力。**

## 2. 配置面（环境变量，与 LYNN_* 家族同风格）

| 变量 | 默认 | 说明 |
|---|---|---|
| `LYNN_MEMORY_BACKEND` | `memento` | **回滚开关**：`legacy` 一键切回旧 ConversationStore 主读写 |
| `LYNN_MEMORY_DETAIL_N` | `8` | 模型上下文保留的最近完整帧数 |
| `LYNN_MEMORY_SUMMARY_M` | `12` | 进入上下文的早期 commit 摘要数（有界） |
| `LYNN_MEMORY_AUTO_COMMIT_EVERY` | `3` | staged 帧达到该值时 mechanical commit |
| `LYNN_MEMORY_REFLECTION` | 开 | `0` 关闭后台反思；模型取 `LYNN_FLASH_MODEL`，未配置退化主模型关 thinking |
| `LYNN_MEMORY_OWNER` | `lynn.anon.{scope}` | 显式 owner 覆盖（须匹配 `[A-Za-z0-9._-]{1,64}`） |

存储位置：`.moss_ws/runtime/memento/`（owner 分片 jsonl，`cat`/`grep` 可直接读）。
旧数据 `.moss_ws/runtime/conversations/` 不迁移、不删除。

## 3. L0 自动化回归（无网络、无模型凭据）

```bash
cd moss-in-reachy-mini
.venv/bin/python -m pytest tests/ghosts/ -q
```

预期：**51 passed**。其中 `test_lynn_memento.py`（15 个）是本次集成的主路回归：
写入/commit/跨重开、grep 检索与缺页展开、打断帧 failed tag、preamble 打戳与
防伪造边界、articulate 真流落盘、channel 可见性/observe 语义、纪律注入与
legacy 切换。`test_lynn_history.py`/`test_lynn_thinking.py`（36 个）钉在 legacy
后端上，保证回滚路径行为不变。

全仓基线（供对照，非本次引入）：`tests/state/test_waken_search.py` 2 个失败与
`tests/ghosts/test_lynn_history.py::TestPersistTurn` 2 个顺序依赖失败（仅全仓
串跑时出现，`local_store.py` 的 `get_event_loop` 弃用问题）在集成前的干净树上
即存在，与记忆改动无关。

## 4. 启动冒烟

```bash
# 正常配置 ANTHROPIC_* 环境后
moss-run-ghost lynn
```

检查点：
1. 启动无 import 错误；日志出现 `articulate done: ... staging=N commits=M`
   （替代旧 `turns=N`）即表示 memento 后端生效；
2. 说一句话，确认 `.moss_ws/runtime/memento/moments/lynn.anon.*/` 下出现
   jsonl 文件；
3. `grep "你说的话" .moss_ws/runtime/memento/moments/*/*/moments.jsonl` 能命中。

## 5. 人工对话验收场景

### A. 跨重启记忆（核心验收）

1. 对 Lynn 说：`请记住：我的暗号是 AMBER-731，我的猫叫雪松。只确认收到。`
2. 再随便聊 3 轮以上（确保形成 mechanical commit：默认每 3 帧一个锚点）；
3. 退出进程，重新 `moss-run-ghost lynn`；
4. 问：`我的暗号和我的猫分别是什么？记不清就直说。`

**通过**：准确答出 `AMBER-731` 和 `雪松`。旧版最近-5-轮窗口在重启后完全失忆，
这是新旧行为最直接的分界。

### B. 检索纪律（超出窗口的事实）

1. 告诉 Lynn 一个事实（如 `ORBIT-004 的校验词是"猕猴桃"`）；
2. 连续闲聊 10+ 轮，把该事实挤出 `detail_n=8` 的明细窗口；
3. 问：`ORBIT-004 的校验词是什么？`

**通过**：Lynn 发出 `<memento:search ...>` 检索（TUI/日志可见），命中后基于原文
回答"猕猴桃"；或答不出时如实说记不起来。**失败**：不检索直接编造一个值。

### C. 打断轮如实入史

1. 让 Lynn 讲一个长故事，中途打断它（新输入抢占）；
2. 下一轮问：`你刚才讲到哪了？`

**通过**：Lynn 知道自己被打断、讲了什么开头（打断轮带 `failed` tag 落盘，
部分输出入史）。磁盘对账：`grep '"threads": \["failed"\]' runtime/memento/...`
能找到该帧。

### D. 折叠摘要与展开

1. 累计 10+ 轮对话后，用运维面查看：切到 shell 调试面执行 `<memento:log />`；
2. 确认早期 commit 有摘要（初始为 `[extractive mechanical index]` 摘录，反思
   完成后变为一句中文结论）；
3. 执行 `<memento:show commit="1" />`，确认冻结原文完整可读。

### E. 反思旁路（需要模型凭据）

1. 保持 `LYNN_MEMORY_REFLECTION` 开启（建议配置 `LYNN_FLASH_MODEL` 降成本）；
2. 形成 commit 后等待片刻，`<memento:inspect />` 查看 `reflection_pending` 归 0；
3. `<memento:log />` 确认 commit 释义变为语义结论；`<memento:show ...>` 确认
   原文未被改动（note 只追加）。

**退化验收**：故意配错反思模型 → 对话完全不受影响，`inspect` 里 pending 保留，
重启后自动追赶（上限 8 条）。

### F. 回滚开关

```bash
LYNN_MEMORY_BACKEND=legacy moss-run-ghost lynn
```

**通过**：行为回到旧版（最近 5 轮、`runtime/conversations/` 继续写入），
memento 目录不再增长。切回 memento 后此前的轨迹记忆仍在。

## 6. 磁盘对账（只读）

```bash
# 轨迹原文（按 owner 分片，月份分目录）
find .moss_ws/runtime/memento -type f | head
# 检索某事实
grep -rn "AMBER-731" .moss_ws/runtime/memento/moments/
# commit 锚点与 note 版本（成员行 + 追加的释义行）
cat .moss_ws/runtime/memento/branches/*/*/commits/0001.jsonl
```

不要手工编辑这些 jsonl（破坏冻结与审计语义）；清库重测 = 停止 Lynn 后整体
删除 `.moss_ws/runtime/memento/`（下次启动自动重建空库）。

## 7. 故障排查

| 现象 | 原因 | 处理 |
|---|---|---|
| 启动报 `contract not bound: LynnMemory` | providers manifest 未生效 | 确认 `.moss_ws/src/MOSS/manifests/providers.py` 含 `lynn_memory_provider` |
| 模型不检索、答不出旧事实 | 纪律未注入 / channel 未挂载 | 确认 system prompt 含"记忆纪律"；`channels.py` 含 `lynn_memento_chan` |
| 检索后静默不回答 | search 命令 observe 失效 | 确认命令带 `always_observe=True`（tests 已锁定该语义） |
| `invalid owner` 报错 | `LYNN_MEMORY_OWNER` 含非法字符（如冒号） | owner 须匹配 `[A-Za-z0-9._-]{1,64}` |
| 反思一直 pending | 反思模型凭据/网络失败 | 看日志 `memory reflection failed`；不影响主路，修复后重启追赶 |
| 想彻底回到旧版 | — | `LYNN_MEMORY_BACKEND=legacy`，零代码回滚 |

## 8. 上游对齐说明

vendored 层（`src/framework/apps/memory/memento/`）逐字来自 MOSShell
`ghoshell_moss.core.memento`（契约冻结，FORMAT.md 同拷）。payload 类型沿用
`moss.moment/v1`——将来 wheel 升级到内置 memento 的版本时，删除 vendored 包、
改回上游 import，**磁盘数据无需迁移**。适配层（`lynn_memory.py`）与上游
`AureliusMemory` 保持同构，便于日后 Lynn 直接基于 Aurelius 重构。
