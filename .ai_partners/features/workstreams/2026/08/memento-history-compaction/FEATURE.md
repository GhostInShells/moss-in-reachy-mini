---
created: 2026-08-06
depends:
- lynn-memento-memory
description: 取消 LynnMemory 每 3 帧的 mechanical commit 与 detail_n/summary_m 固定计数。history
  改为 token 预算窗口（~10k，窗口内 staging 帧全量渲染）+ 按条数 preamble（近 N 次 commit 摘要）。 预算打满或 ghost
  退出时机械冻结（kind=mechanical，对渲染透明），LLM 摘要由现有反射循环 （LynnReflector）异步产出；启动时对残留 staging
  做追赶压缩。显式记忆意图即时 semantic commit 保留不变。
milestone: null
priority: P1
status: completed
status_note: T8/T10 完成(tests/ghosts + framework_channels 157 全绿)。T9 dogfood 前,用户手动会话
  + LYNN_DEBUG_SNAPSHOT 快照分析发现 history 非 append-only,进入 Phase 2 —— 机制已对齐并记录于「Phase
  2 — History Append-Only 稳定化」:①=Option B、②=按条数12+踢出、③=reflection 落地+免预算保护 已定;缓存代价初判(压缩=缓存失效,接受每
  compact 一次整对话重算),T17 实测推翻≈0——折叠不失效缓存前缀,见「已决—— preamble 缓存命中率」节。T11 决策 gate 收口完成
  (② 拍板=按条数12+踢出c1,不 token 化;依赖标注收敛)。T12 完成(删截断,history 全量渲染未折叠帧,预算仅触发)。T13 完成
  (max_history_tokens 默认 10000→50000,两处一致)。T14 完成(in-reflection 免预算+不踢出+落地折叠,结构性豁免已显式化+3 用例)。
  T15 完成(summary_ids/views 分离,踢出语义:超窗落地块不回退原文、memory:search 可找回;2 用例)。
  T16 完成(append-only 断言:连续两轮 model_history 只增不删、折叠后原文可检索;
  tests/ghosts 98 + framework_channels 68 全绿)。T17 完成(dogfood 实测:真实会话快照确认
  history 单调不减、无 789→790 型收缩;折叠帧 memory:search 可找回;缓存代价实测≈0——
  折叠不失效缓存前缀(cache_read 恒定 8576、cache_write=0、hit 82.9-87.4%),推翻早期
  「每 compact 整对话重算 +20-40%」预估,颠倒布局不再需要;回写本文档并关闭 T9)。
title: Memento History Token-Budget Compaction — 取消按轮次 commit，改 token 预算 + 滑动窗口 +
  异步压缩 + exit commit
updated: '2026-08-06'
---

# Memento History Token-Budget Compaction

> Use `moss features set-status memento-history-compaction <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.
> 用户口头上称本系统为「momento」（代码与旧 workstream 名 `momento-mori`），实现时按代码拼写 `memento`。

## Motivation

Lynn 记忆适配层（`src/framework/apps/memory/lynn_memory.py` 的 `LynnMemory`，构建在
`upstream_compat/memento_v2` 之上）当前的 history 渲染与 commit 机制是**帧数/时间驱动**，
与模型上下文的真实约束（token 数）无关：

1. **按轮次 commit**：`remember` 里 staging 每攒满 `auto_commit_every=3` 帧就触发一次
   mechanical commit（`_mechanical_summary` 提取式摘录）。
2. **固定计数渲染**：`history_turns` 取最近 `detail_n=8` 帧全量 + 早期 `summary_m=12` 个
   commit 折叠为 `<memento>` 摘要 preamble。
3. **帧数与 token 无相关性**：中文一句顶英文十句，tool 日志一次抵十轮。固定帧数既会
   白白烧 token（长 reply 密集时 8 帧就超预算），也会在短回合时让模型「忘记」——固定
   上限是拍脑袋的，不是对模型有意义的约束。

**边界丢帧 bug（现状真实存在）**：`history_turns` 里 detail 窗口按 **moment** 切（最后
8 帧），而摘要过滤按 **commit** 整块判断（任一 moment 落在窗口内则该 commit 整体排除出
preamble）。`commit_every=3` 与 `detail_n=8` 不对齐，跨窗口边界的 commit 其窗口外部分
**既不进 detail 也不进 summary**——上下文里丢 1-2 帧。staging 通常 0-2 帧（每到 3 就
commit），边界落不进 commit 边界的概率约 2/3。

**本次改造目标**：把上下文约束换成 token 预算窗口 + 按条数 preamble（Claude Code 同款
compacting）。commit（冻结）与压缩（LLM 摘要）解耦：commit 时机为「token 预算打满 +
ghost 退出前收尾」，纯机械冻结、对渲染透明；LLM 摘要由现有反射循环（LynnReflector）
异步产出，摘要落地后该块才在 history 中由原文切换为摘要。证据帧仍冻结可检索。

**架构事实（接手的下个 incarnation 必读）**：
- 模型上下文真实来源是 `.moss_ws/src/MOSS/ghosts/lynn.py` 的 `model_history()`
  → `_memento_history()` → `LynnMemory.history_turns()`（pydantic-ai `ModelMessage` 列表，
  每轮 articulate 前重建，`lynn.py:250-305`）。
- `LynnMemory` 是单写者适配层：`remember` 在事件循环（articulate 落盘），CTML 命令在
  to_thread 工作线程，`self._lock`（RLock）串行化。
- **帧永不丢**：`update(record)` 逐帧写 pool + `staging.jsonl` 追加 stage 标记
  （`memento/fs_memento.py:295-308`）。commit 只是聚合：写 `commits/{seq}.jsonl`（成员行
  + note 行）后**清空 staging.jsonl**（`:314-348`）。所以 exit 崩溃丢的只是聚合结果，
  不是帧。

### ⚠ 契约漂移风险 —— 接手本 feature 必读

本 feature 的 `history_turns` **完全绕过** memento 存储层的契约 API
`window(detail_n, summary_m)`（v1 `memento/` 与 v2 `upstream_compat/memento_v2/` 的
abc.py 均有，现已无任何调用方）：token 预算窗口 + 按条数 preamble 由
`LynnMemory._within_history_budget()` / `_preamble_views()` 自实现，不消费存储层 `window()`。

这是**有意的实现层取舍**（`window()` 的固定帧数/commit 数语义承载不了 token 预算），但
**与冻结契约脱钩是真实风险**：

- v1/v2 是上游 `ghoshell_moss.core.memento` 的 vendored 契约（FORMAT.md 冻结、abc.py 人类
  review 才可改）。上游 wheel 升级替换 vendored 后，本实现**没有对应的上游 `window()`
  调用可映射** —— 必须在新的存储层上重建 token 预算窗口，并逐条核对：`<memento>` preamble
  语义、`boundary_moment_id`「含 boundary 帧」语义、`_recover` 崩溃中间态剔除（这些都锚定
  v2 `_commit`）。
- **不要**再把渲染塞回 `window()` 或「修好」存储层 `window()` —— 那是往回走。维护本 feature
  时把 LynnMemory 的窗口/preamble 当作新契约，记录它偏离原 `window()` 的原因；上游替换时把
  本文档整体交给接手人。

## Design Index

- **适配层**：`src/framework/apps/memory/lynn_memory.py` — `remember`（177）、
  `history_turns`（262，interim）、`semantic_commit`（218）、`close`（578）
- **CTML 面 / 配置**：`src/framework/apps/memory/lynn_memento_channel.py` — env
  `MAX_HISTORY_TOKENS_ENV/PREAMBLE_COMMITS_ENV`（47-48）、provider 构造（146-147）
- **幽灵循环**：`.moss_ws/src/MOSS/ghosts/lynn.py` — `model_history`（250-305）、
  `_persist_turn`→`remember`（317-341）、`_schedule_reflection`（657-691）、
  反思启动追赶（695-707）、`__aexit__`（709-717）
- **存储层**：`src/framework/apps/memory/memento/fs_memento.py`（update/commit 写路径）；
  `src/framework/apps/memory/upstream_compat/memento_v2/fs_memento.py` `_commit`
  （360-395，`boundary_moment_id` 语义：frozen=`order[:idx+1]`，即**含 boundary 帧**）
- **异步反思骨架（可复用）**：`lynn_memento_channel.py` 的 `LynnReflector` +
  `lynn.py` 的 `_schedule_reflection` —— 「commit 后异步追加 LLM note、失败不影响对话」
  已被验证，压缩只是同一骨架换触发器和摘要粒度
- **前置 workstream**：`lynn-memento-memory`（2026-07-25，Lynn Memento 记忆集成，即本
  feature 改造的现状实现来源）

## Key Decisions

### K1. 取消按轮次 commit（`auto_commit_every` 机制废弃）

`remember` 里的「staging ≥ 3 → mechanical commit」整段删除（`lynn_memory.py:221-227`）。
commit 的语义收敛为三种，且互相正交：

| 触发 | kind | 说明 |
|---|---|---|
| token 预算打满（`lynn.py` articulate 开头查 staging 窗口） | `mechanical` | 冻结「近 3 轮之前」的帧；**LLM 摘要由现有反射循环产出**（`reflection_candidates()` 只认 `kind=="mechanical"` → `LynnReflector` 异步释义，见 K3） |
| ghost 退出前 | `mechanical`（收尾） | 剩余 staging 全量冻结，同样交反射循环 |
| 用户显式记忆意图 | `semantic` | **保留不变**，与上下文无关，是持久性承诺（`lynn_memory.py:197-220`） |

显式意图路径保留：`detect_memory_intent` 命中 → 立即 `commit(kind="semantic",
boundary_moment_id=record.id)` + Ground promote。`failed` 帧（`threads=("failed",)`）强制
非显式，只记录。

### K2. history 约束：token 预算窗口 + 按条数 preamble，替换 detail_n/summary_m 固定计数

`history_turns` 从「最近 8 帧全量 + 12 commit 摘要」改为 **token 预算窗口 + 按条数 preamble**：

- **窗口**：默认 **~10k tokens**（`max_history_tokens`，可配置）。窗口内 staging 帧**全量渲染**，
  从新到旧累计 token 计预算。
- **触发**：窗口打满预算 → 机械冻结「近 3 轮之前」的帧（K3）。冻结**对渲染透明**——摘要
  落地前 history 仍全量渲染那部分帧（暂时超预算，K4 余量巨大无碍）。
- **preamble**：**按条数**展示最近 N 个 commit 的 `<memento>` 摘要（preamble 条数初值 N≈12，
  可配置；语意沿用旧 `summary_m`，但参数随 T2 重命名）。每条摘要是反射循环产出的 LLM
  释义 note（`kind=mechanical` + `Reflection: llm`）。
- preamble 暂**不按 token 封顶**，先按条数实现；后续可再 token 化（证据仍在 Memento，
  `memory:search`/`describe_commit` 找回）——**先不做** summary-of-summaries 层级合并。

**窗口边界天然修复了旧的「边界丢帧」bug**：压缩时 commit 到「近 3 轮之前一帧」为止
（见 K3），staging 恰好 = 近 3 轮滚动重叠区，committed 恰好 = 窗口外，不再有跨边界
commit 被整体排除的问题。

### K3. 压缩 = 机械冻结 + 复用反射循环异步 LLM 释义（D1 定：kind=`mechanical`）

新增 `LynnMemory.compact(boundary_moment_id=None)` —— **纯冻结，不含 LLM**：

- `boundary=None`（exit 收尾）→ 冻结全部 staging；
- `boundary=<近 3 轮之前一帧的 moment_id>`（预算触发）→ 冻结 `order[:idx+1]`，近 3 轮
  保留 staged（v2 `_commit` 的 boundary 语义：**含 boundary 帧**，所以传「近 3 轮之前
  一帧」才能把近 3 轮完整留在 staging）。近 3 轮是滚动重叠区，保证最新几轮永远是原文细节。
- 冻结 commit 的 kind = `mechanical`，初始 note 用现有 `_mechanical_summary`（提取式）。
- **LLM 摘要 = 现有反射循环**：`reflection_candidates()`（`lynn_memory.py:438-449`）只认
  `kind=="mechanical"` 且无反射 note 的 commit → `LynnReflector` 异步读原文、LLM 写释义
  note（`apply_reflection`：保留 `Kind: mechanical` + 追加 `Reflection: llm`）。摘要落地后，
  该块在 history 中由原文切换为 `<memento>` 摘要。
- 总结失败/滞后 → history 保持原文全量渲染（K4 余量巨大），**不阻塞对话、不丢帧**。
- 摘要 LLM 走 `LYNN_FLASH_MODEL` 优先、主模型兜底——`LynnReflector` 已内置，无需新装配。

### K4. 纯异步 + 软阈值，不要硬顶阻塞压缩

**明确拒绝「硬顶 + 同步压缩」**。理由：目标模型（DeepSeek 系）真实上下文 200k，当前
这套模式实际用量 32-35k，history 预算 ~10k。余量巨大——即使异步压缩滞后让 history
短暂冲到 2-3 倍预算（~30k），仍远低于真实窗口。**预算管的是连贯性/成本，不是正确性**，
短暂超标无害，异步足够。

### K5. exit 收尾 commit + 启动追赶压缩（崩溃兜底）

- `lynn.py __aexit__`（709-717）：cancel 反思任务后，**await 一次最终 compact**（剩余
  staging 全量机械冻结，交反射循环异步 LLM 释义）。
- **崩溃分析（已确认）**：exit 是 best-effort（`kill -9`/断电不会跑）。但 staging 逐帧
  持久化，**帧和顺序标记不丢**，丢的只是「聚合 + 摘要」。重启后 staging 非空 →
  启动时做追赶压缩（复用 reflection 启动追赶模式，`lynn.py:695-707`）。
- 极小边界：崩溃发生在「写 commit 文件成功、清空 staging 前」窗口内，重启后 staging
  标记会引用已冻结 id。启动检查时用 `_frozen()`（加载时重建）把这类 id 从 staging
  剔除，避免重复冻结。

### K6. 其他保留项

- Ground promote（显式意图/反思）逻辑不动。
- `memory:search` 已覆盖 staging（`_records_newest_first`），长会话无 commit 期间检索
  仍可用。
- `memory:commit`/`reinterpret` CTML（人工运维面，`visible=False`）保留。

### Rejected

- **固定 detail_n/summary_m 帧数/commit 数**：帧数与 token 无相关性，被 K2 取代。
- **全量 commit 后重新聊**：破坏连续上下文，被窗口 + 近 3 轮滚动重叠区（K2/K3）取代。
- **硬顶阻塞压缩**：余量巨大，无必要（K4）。
- **summary-of-summaries**：preamble 丢最老摘要即可，证据可检索，暂不做层级合并。
- **独立 LLM 注入的压缩旁路 / 新 kind `"compaction"`**：`reflection_candidates()` 只认
  `kind=="mechanical"`，新 kind 需同步改反射过滤；复用反射循环后 D1 收敛为 `mechanical`
  （2026-08-06 定）。

### 决策记录（2026-08-06）

- **D1 — 压缩摘要 note 的 kind：`"mechanical"`**。压缩摘要 = 现有反射循环（`LynnReflector`）
  产出的 LLM 释义 note，而 `reflection_candidates()` 只认 `kind=="mechanical"` 的 commit，
  故预算触发的冻结 commit 必须用 mechanical；不新增 `"compaction"` kind。
- **D2 — 不加最低帧数门限**。token 预算即天然门限；「近 3 轮」guard 是滚动重叠区，不是门限。
- **P1 — preamble 按条数展示近 N 次 commit 摘要**（N 初值沿用 `summary_m`≈12，随 T2 重命名
  为可配置项），暂不按 token 封顶；窗口仍 ~10k token。token 化 preamble 留待后续。

## Implementation Notes

### 现状代码坐标（2026-08-06，T2 后）

- **`remember`**（`lynn_memory.py`）：写 staging → 显式意图则立即 semantic commit +
  Ground promote。按轮次 mechanical commit **已删（T2/K1）**；机械冻结由 T3 的
  `compact()` 承担。
- **`history_turns`**（`lynn_memory.py`，T4 后）：`views=_sequenced_log()` → 最近
  `preamble_commits` 个**已落地摘要** commit 折叠为 `<memento>` preamble（语义
  commit 或已反射 mechanical；未反射机械块保持原文明细）→ 其余已提交帧 + 全部
  staging 帧按 `max_history_tokens` token 预算窗口从新到旧截取（`_within_history_budget`，
  至少保留最新一帧）。**Phase 2 修订：删截断（永不硬截断）、踢出语义、in-reflection 免预算、
  默认 50000——见「Phase 2」节。**
- **env**（`lynn_memento_channel.py`）：`LYNN_MEMORY_MAX_HISTORY_TOKENS`（默认
  10000 → **Phase 2 改 50000**，T13）、`LYNN_MEMORY_PREAMBLE_COMMITS`（默认
  12，Phase 2 保持 + 踢出语义）替换旧的 DETAIL_N/SUMMARY_M/AUTO_COMMIT_EVERY（T2 完成）。
- **幽灵侧接线**：`_persist_turn`（`lynn.py:317-341`）每轮 `remember` 并把返回的
  commit 送 `_schedule_reflection`。压缩触发在 `articulate` 开头（`lynn.py:382` 附近）
  `_maybe_compact_history()` → `LynnMemory.compact_if_over_budget(recent_turns=3)`，
  先于 `model_history()` 渲染；冻结 commit 送 `_schedule_reflection([commit])`。
  boundary = 「近 3 轮之前一帧」，以 logos 为回合分割线新→旧数回合结束、恰好超过
  N 的那帧（`_compaction_boundary`，与 `Moment.to_history_turns` 同源）；不足 N 回合
  或 staging 总 token ≤ max_history_tokens 时 no-op。非致命旁路，失败只记观测。

### Token 计数

仓库**当前没有任何 token 计数工具**（grep 过，无 tiktoken/anthropic tokenizer）。引入
近似计数即可——tiktoken `o200k_base`（或字符启发式退化），误差无所谓（K4 余量巨大）。
中英混合文本：中文 1 字 ≈ 1-2 token，保守按字符数估也行。给预算留 margin 即可。

### 压缩与渲染的异步竞态

**已定（2026-08-06）：commit 对渲染透明，本回合全量渲染**。commit（冻结）不改变渲染，
只有反射摘要 note 落地后该块才在 history 中由原文切换为 `<memento>` 摘要。渲染总是
「最新原文 + 已落地摘要」，不会出现「内容消失」；暂时超预算由 K4 余量吸收。

### 验证入口

`uv run --project . python -c "..."` 是规范入口；测试跑
`uv run --project . pytest tests/framework_channels/` 与 memory 相关测试目录。

## Phase 2 — History Append-Only 稳定化(2026-08-06)

### 动机:dogfood 前置观察 —— history 非 append-only

T9 dogfood 之前,用户手动会话 + `LYNN_DEBUG_SNAPSHOT` 快照对比连续两轮模型调用,发现
**history 没有 append-only**。稳态下每轮 +2 turns(785→789),但在特定点**收缩且内容重排**:
789→790 由 64→56 turns、793→794 由 54→42 turns,且**首帧内容变化**。模型上下文在轮与轮
之间不是「只增」,而是整体重渲染。

五个根因(C1-C5)与用户判定:

| # | 根因 | 用户判定 |
|---|---|---|
| C1 | **重渲染不累计**:每轮 `history_turns()` 从 store 重建,稳定态下未折叠帧全集应相同,但窗口截断 + 折叠时机导致首帧漂移 | 可否改累计?→ 待定点① |
| C2 | **预算窗口截断丢帧**:`_within_history_budget` 超 `max_history_tokens` 丢最旧帧,无摘要 | 可改(用户:「我觉得ok」)→ 预算只触发 commit,不丢帧 |
| C3 | **窗口边界重渲染不稳定**:`Moment.to_history_turns` 分组初始态(`last_moment_has_logos=False`)导致边界帧重排 | 接受(用户:若只是模型 react 仍算同一轮,进 history 稳定即可) |
| C4 | **异步反射翻转内容**:mechanical commit 先原文全量渲染,LLM note 落地后同块切 `<memento>` 摘要——轮间内容「变」 | 澄清后定案:接受一次性全文→摘要翻转(③);不丢帧由「in-reflection 免预算 + 永不硬截断」保证 |
| C5 | **moss_dynamic perspective ~21k chars 每轮重发**:perspective 主导每轮 payload,在 history 之外 | 澄清后确认:独立架构事实,不在本 phase scope,记录为后续优化候选 |

### 新设计原则(已对齐)

history 是 **append-only 的稳定视图**,一条铁律:**一旦一帧进入 history,它就不会消失**。
每帧只可能处于两种状态——**详细帧**(原始 messages 全量)或 **摘要帧**(折叠进 `<memento>`
preamble)。**折叠 ≠ 丢失**:折叠是把详细帧变成摘要,内容以摘要形式保留。因此整个系统只有
两个动作——**追加新帧**、**把窗口外旧帧折叠成摘要**;不存在「删除轮次」的路径。

### 具体机制(已对齐)

```
每轮:
  1. 追加本轮帧                     → append-only
  2. 渲染所有未折叠帧,永不硬截断    → 删掉 _within_history_budget 截断语义
  3. 预算只作 compact 触发提示      → 总 token(排除 in-reflection 块)超 50k → 冻结「最近 N 轮之前」帧;窗口内永不折叠
  4. 折叠由 reflection 压缩落地      → in-reflection 块保留原文全文、免预算、不踢出 detailed;LLM 落地后折叠为 <memento> 摘要
  5. 掉出摘要窗口的已落地块直接踢出  → 不进 detailed、不回退原文;内容留 store 可检索
```

对照 C1-C5:机制 2 修 C2(永不硬截断);机制 3 的「窗口内永不折叠」修 C3(进入窗口即稳定);
机制 4 的「免预算 + 不截断」保证 in-reflection 块不丢,折叠由 reflection 一次性落地(翻转
被接受,见待定点③)。C1 由 ①=Option B 覆盖:渲染从 store 状态确定,只增不删,无需显式
累计缓存(见待定点①)。

### 对 Phase 1 决策的修订

- **K2 修订**:`_within_history_budget` 的**截断语义删除**——**永不硬截断**。预算只作
  compact 触发提示,绝不丢帧。`max_history_tokens` 默认 **10000 → 50000**。
- **K3/K4 修订(③已定)**:折叠由 **reflection 异步压缩**落地——in-reflection 块**免预算计算、
  保留原文全文、不踢出 detailed**,LLM note 落地后折叠为 `<memento>` 摘要。接受每个块一次性的
  「全文→摘要」翻转(用户确认,内容不丢);不丢帧由「免预算 + 永不硬截断」保证。
- **P1 修订(②已定)**:preamble 按条数 12 + **踢出语义**——已落地块超出 12 窗口后直接不在上下文
  出现(不回退原文),内容留 store 可检索。渲染修正:`summary_ids` 覆盖**所有已落地 commit**的帧
  (排除出 detailed),`summary_views`(preamble 显示)只取最近 N 个——避免第 13 块掉回 detailed
  (现实现的 bug:`summary_ids` 从显示集推导导致回退)。
- 折叠边界 =「近 N 轮之前一帧」(沿用 `_compaction_boundary`),staging 滚动重叠区完整保留
  最新几轮原文细节;窗口内永不折叠。

### 决策 gate(T11 拍板收口,2026-08-06)

- **① C1 做到什么程度** —— **已定(2026-08-06):Option B 稳定重渲染**。靠「不截断 + 窗口外折叠
  + reflection 落地折叠」让渲染从 store 状态确定,模型视角 history 只增;store 保持唯一真源、守契约。
  Option A 纯内存累计被否:折叠发生在列表中间,做不到纯 append,且引入第二个数据源/重启漂移,
  需额外 reconcile。
- **② preamble 上限** —— **已定(2026-08-06,T11 拍板):按条数 12 + 踢出语义,不 token 化**。已折叠块掉出摘要窗口时
  **直接不在上下文出现**(踢出),不回退原文、不进 detailed;内容留在 store 可检索
  (`memory:search`/`describe_commit`)。「折叠≠丢失」是 store 层面保证,不是「一直占着上下文」。
  滑动窗口语义:preamble 显示**最近 12 条已落地摘要**(c1 最旧…c12 最新);第 13 块(c13)落地
  折叠后窗口滑为 c2…c13,**c1 被踢出上下文**。token 化 preamble 留待后续。

### 已决—— preamble 缓存命中率(2026-08-06)

折叠落地时该块全文从 detailed 移除 → **history 本身改变**(不止 preamble 滚动),折叠点后的
回合缓存全部失效。压缩 = 改变模型看到的输入 = 前缀缓存失效,**不可避免**(任何压缩系统都付)。
「摘要移到 user_prompt」(方案 A)被否决:折叠仍会改 history,治标不治本。

**决策:接受每轮 compact 一次整段对话重算的 miss**。compact 预算驱动(~每 20-50 轮一次,
reflection 滞后 ~1-2 轮),命中价约 0.1x → 折算输入成本约 +20-40%。备选「颠倒布局」(近期回合
在前、旧内容区在后)只缩小爆炸半径但改阅读顺序、语义未知,留待 dogfood(T17)量化成本再议。

**T17 实测(2026-08-06,LYNN_MEMORY_MAX_HISTORY_TOKENS=250 dogfood)**:**折叠不失效缓存前缀**。9 轮
articulate 全程 cache_read 恒定 8576、cache_write=0、hit 82.9-87.4%,commits 0→5 五次折叠均无变化
——缓存前缀由系统提示主导,history 尾部本就不在缓存区,折叠改变的是 uncached tail。「每 compact
整对话重算 +20-40%」预估**未发生**;颠倒布局因缓存原因不再需要(缓存收益≈0)。注:此结论针对本
host/模型(DeepSeek V4)「system prompt 在前、history 在尾」的布局;若未来 history 移入缓存前缀区,
需重新量化。
- **③ mechanical summary 落地** —— **已定(2026-08-06):reflection 落地 + 免预算保护**。折叠不立即
  落地;in-reflection 块保留原文全文、免预算、不踢出 detailed,LLM note 落地后折叠为 `<memento>`
  摘要。接受每个块一次性的「全文→摘要」翻转(内容不丢、不是硬截断)。

## Task Breakdown

任务按依赖序编号 T1→T9（会话内 Task 列表同构，本表是持久副本）。每个任务是一个可
独立验证的提交边界；「依赖」= 前置任务，编号即执行顺序。

| # | 任务 | 依赖 | 验证 |
|---|---|---|---|
| T1 ✓ | 引入 token 计数工具（tiktoken o200k_base 或字符启发式），供 history 预算记账 | — | 中英混合串计数在容差内；无破坏性依赖引入（`token_count.py` + `test_token_count.py` 6 用例全绿，tiktoken 软依赖、启发式兜底） |
| T2 ✓ | `LynnMemory` 配置重构：删 `auto_commit_every/detail_n/summary_m`，改 `max_history_tokens`（默认 10000）+ preamble 条数（默认 12）；`lynn_memento_channel.py` env 同步替换（删 DETAIL_N/SUMMARY_M/AUTO_COMMIT_EVERY，加 MAX_HISTORY_TOKENS/PREAMBLE_COMMITS） | — | 构造参数 + env 正确；旧参数无残留引用；remember 删机械路径（K1）；history_turns 走 interim 渲染（T4 替换） |
| T3 ✓ | 新增 `LynnMemory.compact(boundary_moment_id=None)`：**机械冻结** staging 前缀（kind=`mechanical`，初始 note 用 `_mechanical_summary`），不含 LLM；反射循环现成即用 | T2 | `TestCompact` 8 用例全绿：no-boundary 全冻结/staging 空 no-op/boundary 冻结前缀含 boundary 帧保留后缀/摘要只含冻结前缀/mechanical 是 reflection_candidate/未知 boundary 抛错/semantic 交错；`_mechanical_summary` 支持 records 子集；105 相关测试全绿 |
| T4 ✓ | 重写 `history_turns`：窗口（近 ~10k token 的 staging 帧全量渲染）+ preamble **按条数 N**（近 N 个 commit 的 `<memento>` 摘要）；未落地摘要的块保持原文全量渲染（对渲染透明） | T1,T3 | 窗口/token 记账/preamble 条数测试；`TestMementoHistory` 新增 5 用例（preamble 只折叠已落地摘要/未反射机械块保持原文、反射后折叠/窗口丢最旧帧/单帧超预算仍保留/按 token 记账），37 项 memory 测试全绿 |
| T5 ✓ | 幽灵侧预算触发 commit：`articulate` 开头查 staging 窗口 token，超阈机械 compact（boundary=近 3 轮前）并入反射队列；`reflection_candidates`/`LynnReflector` 现成即用 | T3,T4 | 超预算回合不阻塞；commit 后渲染不变；反射摘要落地后 history 收缩（`TestCompactOverBudget` 8 用例 + `TestArticulateBudgetCompaction` 3 用例，48 项 memory 测试全绿） |
| T6 ✓ | exit 收尾：`lynn.py __aexit__` await 最终 compact（剩余 staging 全量机械冻结，交反射循环） | T3 | exit 后 staging 空；末 commit 覆盖会话尾部，含 LLM 摘要 note |
| T7 ✓ | 启动追赶压缩：启动时 staging 非空 → schedule compact（交反射循环）；处理 frozen-id-in-staging（崩溃中间态剔除） | T3 | `TestStartupCatchUpCompaction` 5 用例（启动冻结遗留 staging/空 staging no-op/失败不阻塞启动/追赶 commit 交反思循环含 LLM note/崩溃中间态剔除后无重复冻结）；模拟崩溃（staging 残留）→ 重启 → 追赶压缩完成 |
| T8 ✓ | 清理与测试：删 `auto_commit_every` 机械路径残留、`detail_n/summary_m` 引用（改 preamble 条数配置）；docstring 更新；新增 token 预算/窗口/preamble 条数/异步压缩/崩溃恢复测试，改写旧相关测试 | T2-T7 | 相关测试全绿（tests/ghosts 99 + framework_channels 68）；grep 无 `auto_commit_every` 残留；LynnMemory/通道/幽灵侧无 `detail_n`/`summary_m` 引用；**底层 memento v1/v2 契约层 `window()`/`BranchWindow` 保留**（FORMAT.md 冻结契约、人类 review 才可改，v1 为上游 verbatim vendored）。**⚠ 但 `history_turns` 已完全绕过 `window()` —— 契约漂移风险，接手必读「契约漂移风险」节** |
| T9 ✓ | dogfood + 关闭：真实会话观察压缩行为与 history 连贯性；确认显式记忆/Ground/搜索不受影响 | T1-T8 | 流走通 + `moss features set-status memento-history-compaction completed`（2026-08-06 完成：由 T17 dogfood 实测一并关闭——append-only 无收缩、折叠帧可检索、缓存代价≈0，见 T17 行验证） |
| T10 ✓ | 废弃 legacy 回滚路径与 ConversationStore（feature 关闭后清理）：删 `_memory_backend` 与 `LYNN_MEMORY_BACKEND`/`memory_backend()` 分支，Memento 收敛为唯一记忆后端；移除 `lynn.py` 的 `_store`/`_conversation`/`_get_conversation`/`_conversation.flush()` 与 `model_history`/`_persist_turn`/`__aexit__` 的 legacy 分支与 `_memory_backend != "legacy"` guard；删 `framework/apps/conversation/local_store.py`；删 `test_lynn_history.py`（纯 legacy 路径测试），改写 `test_lynn_thinking.py` legacy turns 断言与 `_clean_env` backend env | T9 | grep 无 `_memory_backend`/`LYNN_MEMORY_BACKEND`/`ConversationStore`/`local_store` 残留；Memento 唯一记忆后端；相关测试全绿（2026-08-06 完成：**先行于 T9 dogfood 执行**，用户决定先清理 legacy；代码残留清零、conversation 包删除、test_lynn_history.py 删除、tests/ghosts + framework_channels 157 全绿） |

### Phase 2 任务（接续 T1-T10）

| # | 任务 | 依赖 | 验证 |
|---|---|---|---|
| T11 ✓ | 决策 gate 收口：①②③ 全部定案，回写本文档与任务表 | — | ② 拍板(2026-08-06)：按条数 12 + 踢出 c1（滑动窗口,第 13 块落地踢最旧）,**不 token 化**；依赖标注收敛（T12-T15→T11、T16→T12-T15、T17→T16） |
| T12 ✓ | 删 `_within_history_budget` 截断：history_turns 渲染**所有未折叠帧**（已折叠进 preamble，其余全量），预算仅作 commit 触发判断 | T11 | 渲染不再丢帧；单帧超预算仍渲染；grep 无截断残留（2026-08-06 完成：删 `_within_history_budget` 方法，`history_turns` 全量渲染未折叠帧；3 个 dropping 测试改写为 append-only 断言（预算触发测试不受影响）+ 新增 `TestHistoryAppendOnly` 3 用例（20 帧极小预算全量渲染保序/追加帧旧帧不消失/冻结未反射块全量渲染）；tests/ghosts + framework_channels 160 全绿） |
| T13 ✓ | `max_history_tokens` 默认 **10000 → 50000**：`lynn_memory.py` 构造默认 + `lynn_memento_channel.py` env 默认 | T11 | 两处默认一致（构造 + env 均 50000，channel docstring 同步）；测试 helper 默认同步（2026-08-06 完成：tests/ghosts 92 + framework_channels 全绿） |
| T14 ✓ | ③ 定案落地：in-reflection 块**免预算计算、不踢出 detailed**（保留原文全文）；预算检查排除 in-reflection 块后作 compact 触发；LLM note 落地后折叠为 `<memento>` 摘要 | T11 | 预算检查排除 in-reflection 块；未落地块不丢、保留全文；落地后折叠（2026-08-06 完成：预算只数 staging、in-reflection 块 committed 结构性免预算——`compact_if_over_budget`/`_staging_token_total` docstring 显式化；新增 `TestInReflectionBudget` 3 用例锁定免预算/不踢出/落地折叠；tests/ghosts + framework_channels 163 全绿） |
| T15 ✓ | preamble 按②定案：保持按条数 12 + **踢出语义**；修正 `summary_ids`/`summary_views` 分离（summary_ids 覆盖所有落地 commit、preamble 显示取最近 N） | T11 | 落地块超出 12 后直接不在上下文（不回退原文）；`memory:search` 可找回（2026-08-06 完成：`history_turns` 的 `summary_ids` 改由 `_landed_views`（全部已落地 commit）推导、`summary_views` 只取最近 N 显示；新增 `_landed_views` helper、`_preamble_views` 收窄为显示集。改写 `test_landed_commits_beyond_n_kicked_out_not_fallback_to_detail`（语义路径）+ 新增 `test_reflected_mechanical_beyond_n_kicked_out_of_context`（compact→反射生产路径），2 用例断言：超窗落地块不进 preamble/不回退原文/`memory:search` 可找回；tests/ghosts 96 + framework_channels 68 全绿） |
| T16 ✓ | 测试重写 + append-only 断言：改写 3 个 dropping 测试（`test_token_window_drops_oldest_beyond_budget`/`_keeps_newest_even_over_budget`/`_counts_tokens_not_frames`，`test_lynn_memento.py:522-551`），新增「连续两轮 model_history 只增不删（折叠除外）」「折叠后原文可检索」断言 | T12-T15 | tests/ghosts + framework_channels 全绿；append-only 断言通过（2026-08-06 完成：3 个 dropping 测试已在 T12 改写为 append-only 断言；本次新增 `TestHistoryAppendOnly.test_model_history_append_only_across_two_rounds`——无新帧稳定重渲染 + 追加新帧旧帧不消失保序，与 `test_folded_block_retrievable_not_dropped`——折叠是唯一删来源 + 折叠后 `memory:search` 找回；tests/ghosts 98 + framework_channels 68 全绿） |
| T17 ✓ | dogfood 验证 append-only：真实会话 + 快照确认无 789→790 型收缩；折叠帧 `memory:search` 找回；量化缓存代价（每 compact 整对话重算是否显著抬输入成本）；关闭 T9 | T16 | 连续轮次 history 单调不减；缓存代价可接受（若显著则回看颠倒布局）；T9 关闭（2026-08-06 完成：默认 50k 预算 5 轮真实会话快照对比——history 严格前缀扩展 +2 msgs/turn、首帧稳定，无 789→790 型收缩（快照存档 /tmp/dogfood_snapshots_appendonly/ 5 个）；250 预算 9 轮 dogfood 5 次折叠后 memory:search '深夜'/'咖啡'/'咸阳' 均命中 frozen commit（seq1/4/3，cmt_01KZBV6YK2…/01KZBV8406…/01KZBV8157…），折叠帧可找回（debug_snapshots/lynn/ 9 个快照）；缓存代价实测≈0——折叠不失效缓存前缀（9 轮 articulate cache_read 恒定 8576、cache_write=0、hit 82.9-87.4%，commits 0→5），推翻「+20-40% 整对话重算」预估，颠倒布局不需回看） |