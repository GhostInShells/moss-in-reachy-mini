---
title: Interrupt Execution Progress
status: draft
priority: P2
created: 2026-07-14
updated: 2026-07-15
depends: []
milestone:
description: >-
  AI 被打断后能看到上一轮命令级的真实执行进度（success/cancelled/pending），
  据此续发未执行部分，而不是从头重发整段 CTML。
---

# Interrupt Execution Progress

> Use `moss features set-status interrupt-execution-progress <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

AI 输出一大段 CTML、执行到一半被打断（用户喊停 / 高优 impulse 抢占 / InterpretError）后，
下一轮它看到的只有统计级信息（`compiled: 3 / done: 1 / cancelled: 2 / Stop Reason: interrupted`），
既不知道自己上一轮完整输出了什么，也不知道哪些命令真正执行成功了。结果只能从头重发整段
CTML，机器人重复已做过的动作。

目标：**让 AI 打断后了解"执行进度"——命令级的真实完成状态**。

一个关键辨析（本 feature 的立足点）：现有 `Reaction.executed_logos` 是 **解释进度**，不是执行进度——
它是 Action 从 logos 队列里消费掉、feed 给解释器的**文本前缀**
（`base_attention.py: buffer_executed_logos`）。feed 过 ≠ 编译过 ≠ 执行成功：
被 `shell.clear()` 取消的命令也在这个前缀里。真正的执行进度在
`Interpretation.success_tasks / cancelled_tasks / pending_tasks / failed_tasks`，
以及 `executed_inputs`（只收集**执行成功** task 的 tokens，`interpreter.py:207`）。
只把 executed_logos 外显给模型是不够的，甚至会误导。

## Design Index

- Key design documents: `design/`
- Key discussion records: `discuss/2026-07-14-interrupt-context-mechanism.md`
  （echo/lynn 对比、打断后上下文回流全链路、Conversation/Moment/History 分工的完整调查）、
  `discuss/2026-07-15-snapshot-race-and-save-invariant.md`
  （抢占路径快照时序缺陷的发现与推演、mindflow.buffer 通道论证、保存不变量设计，
  修正 07-14 文档的两处结论）

## Topology

三条决策构成一个信息闭环：**轮 N 存"计划"（决策二）+ 轮 N+1 percepts 带"执行结局"（决策一）
+ soul.md 按 tokens 做差续发（决策三）**。两条数据流在下一轮 moment 会合：

```
                    轮 N（被打断的轮）
模型 delta ──► articulator ──► logos_queue ──► Action ──► shell 解释执行
     │                                                        │
     │ ①生成流                                          ②执行流 │
     ▼                                                        ▼
┌─ 持久化通道（决策二，项目侧）─┐        ┌─ 进度回流通道（决策一，上游）──────┐
│ 正常完成: _produce 先保存      │        │ ghost_runtime._stream_execute 结算处 │
│ (save_model_request 先于 _DONE,│        │ = 唯一同时持有 interpretation 终态   │
│  队列顺序保证 happens-before)  │        │   与 mindflow 引用的位置             │
│                                │        │                                      │
│ 异常结束: on_articulate_exit   │        │ 双路分流:                            │
│ hook 兜底 —— 保存不变量:       │        │ · 正常/InterpretError → action.outcome│
│ moment.id 未保存过 && logos    │        │   (随 Reaction.messages 入帧)        │
│ 非空 → append_with_logos       │        │ · action.is_aborted() → 额外走       │
│ + interrupted=True             │        │   mindflow.buffer([进度消息])        │
│ (轮到 hook 才保存本身即证明    │        │   ∵抢占路径 outcome 是死信           │
│  异常结束，不依赖 error 判空)  │        │ 消息 = executed_inputs 成功 tokens   │
└──────────┬─────────────────────┘        │   全文 + cancelled/pending 清单      │
           │                              └──────────┬───────────────────────────┘
           ▼                                         ▼
  Conversation 存档                     新 attention 首帧 _prepare_moment
  _TurnRecord{logos 全文/部分,          经 with_percepts_func("MindflowBuffer")
  interrupted 标记}                     弹出 → moment.percepts（入请求/入盘/入历史）
           │                                         │
           └────────────► 轮 N+1 模型上下文 ◄────────┘
                 "当时打算做什么"(logos) + "实际做成了哪些"(percepts)
                          │
                          ▼
              soul.md 续发协议（决策三，待定）:
              先判断打断意图 → 按 task tokens 做差
              (生成全文 − executed_inputs) → 只续发余量
```

各环节的推理依据见 Key Decisions 与 `discuss/2026-07-15-snapshot-race-and-save-invariant.md`。

## Key Decisions

- **执行进度的事实源是 Interpretation 的 task 级状态，不是 executed_logos 文本前缀。**
  用户显式要求"执行进度而不是 CTML 输出/解释进度"。executed_logos 作为辅助信息可以带上，
  但续发决策必须基于 success_tasks（含 tokens）/ cancelled / pending 清单。
- **进度回流通道：双路投递，abort 路径必须走 `mindflow.buffer()`，不能只靠 action.outcome。**
  （2026-07-15 定稿，推翻原"随 Reaction.messages 自然入帧"草案。）
  原案在抢占打断路径上有确定性时序缺陷：`_create_attention_from_impulse`
  在 `abort("interrupted")` 后**无 await 立即**调 `last_outcome()` 快照
  （`base_mindflow.py:606-623`），而结算消息要等被打断 action 走完
  `shell.clear()` 之后才能通过 `action.outcome(...)` 写入——三循环同在 matrix
  事件循环上，快照必然先于 outcome，消息成死信。且执行进度数据（cancelled 计数）
  本身就是 clear 结算的产物，"结算时 push 进 outcome"在抢占路径上结构性赶不上快照。
  修正方案：
  1. 落点仍在上游 `ghost_runtime._stream_execute`（唯一同时持有 interpretation
     终态与 mindflow 引用的位置）；
  2. 正常路径与 InterpretError 路径照旧走 `action.outcome`（渲染做在
     `Interpretation.status_messages()`，四个出口统一）；检测到
     `action.is_aborted()` 时额外 `mindflow.buffer([进度消息])`。
     两路按路径分流，不重复送达（abort 路径 outcome 反正是死信）；
  3. buffer 通道时序严格安全：`_main_loop` 串行消费 attention，旧 attention 要等
     `_action_stop_event`（outcome + `__aexit__` 完成）才退出，之后新 attention
     首帧 `_prepare_moment` 经 `with_percepts_func("MindflowBuffer", _pop_buffer)`
     （`base_mindflow.py:657`）弹出消息入 `moment.percepts`——入请求、入
     moment_json、入历史，无竞态；
  4. 消息内容：成功命令 tokens 全文（`"".join(executed_inputs)`，可直接做差的原料）
     + cancelled/pending caller 清单；只在 interrupted 或有 cancelled/pending
     时输出详单，控制 token 成本。
- **被打断轮的持久化：`on_articulate_exit` + 单一保存不变量，纯项目侧改动。**
  （2026-07-15 定稿。）打断传播机制已核实：不是 task cancellation，而是
  `articulator.send_nowait` 在 abort 后主动抛 `AttentionAbortedError`
  （Exception 子类，`base_attention.py:254-256`），被 `_run_articulator` 的
  `except Exception` 捕获后 finally 里以 **error 非空** 调 hook——信号可靠。
  但实现不靠 error 判空，用更稳的保存不变量：
  1. 正常完成的轮一定先由 `_produce` 保存（`save_model_request` 在 `_DONE`
     入队前执行，happens-before 由队列顺序保证，非竞态）；
  2. 规则：lynn 记录 last_saved_moment_id；hook 里若 `articulator.moment.id`
     未保存过且 logos 非空 → `append_with_logos` + `interrupted=True`。
     任何轮到 hook 才保存本身即证明异常结束，error 内容仅作附注；
  3. `thinking_effort=='none'` 路径以 `('', None)` 调 hook，被"logos 非空"自然挡掉；
     hook 在 `async with articulator` 块内触发，`articulator.moment` 可访问且
     `moment.logos` 已回填（`ghost_runtime.py:353`）；
  4. `_TurnRecord.interrupted: bool = False`，pydantic 对旧文件走默认值，无迁移。
  **语义边界：`interrupted` 标记的是"生成被打断"，不是"执行被打断"。**
  生成已完成、执行中被打断的轮（最常见场景）由 `_produce` 正常存全文
  logos、interrupted=False——该轮记录回答"当时打算做什么"，实际执行结局由
  进度回流通道在下一轮 moment.percepts 里回答，两份信息在模型上下文会合，
  `stop_reason="interrupted"` 提示模型做对齐。这是分工，不是漏洞。
- （待定）soul.md 协议：模型看到 interrupted + 成功命令清单时，只续发未执行的剩余命令；
  余量按 task tokens 做差（生成全文 − executed_inputs），不做文本前缀减法。
  续发不是默认动作：先判断打断意图（用户新输入可能是改变方向），再决定续发。
  speech 类命令注意语境衔接（说话被掐断不宜从半句硬续）。依赖前两项落地后按实际效果调。

## Implementation Notes

调查结论（详见 discuss/，代码引用以 ghoshell_moss 安装版 0.1.0b0 为准；
2026-07-15 逐环核对代码后修正了部分 07-14 结论）：

- 打断后 AI 今天能看到的（07-15 修正）：新 attention 首帧 `Moment.previous`（Reaction）里
  **通常只有 `stop_reason="interrupted"`**——结算统计消息在抢占路径上因快照时序丢失
  （见 Key Decisions 第 2 条），只有打断发生在两帧之间、或 attention 早已 abort 而新
  impulse 姗姗来迟时才赶得上快照。这解释了现状体验差的程度，建议跑一次运行时验证确认。
  `executed_logos` 字段虽随 moment_json 持久化，但 `as_request_messages` 不渲染它。
- 快照时序的两面：同一 attention 内的 observe 路径（InterpretError 自我纠正）**安全**——
  `attention._loop` 推进下一帧前显式等 `_action_stop_event`（`base_attention.py:705-719`），
  outcome 先于 `next_frame()` 快照；跨 attention 的抢占路径**不安全**——
  `_create_attention_from_impulse` 的快照无 await 紧跟 abort。这就是双路投递的依据。
- 打断传播链：abort → `send_nowait` 抛 `AttentionAbortedError` → `_run_articulator`
  捕获 → `on_articulate_exit(articulator, 部分logos, error≠None)`；action 侧
  `_stream_execute` 三阶段各有 `_check_abort_and_clear` → `shell.clear()` 结算。
  `_main_loop` 对 `impulse.interrupt=True` 的新 attention 也会先 `await shell.clear()`
  （`ghost_runtime.py:260-261`）再进 loop。待验证边角：是否所有抢占 impulse 都带
  interrupt 标记（不带也有 `_action_stop_event` 串行化兜底，结论不变）。
- 触点文件：上游 `ghost_runtime._stream_execute` + `Interpretation.status_messages()`
  （进度渲染 + abort 路径 buffer 投递，需重打 wheel，`pyproject.toml:77` 指向
  `dependencies/` 本地 wheel）；`.moss_ws/src/MOSS/ghosts/lynn.py`
  （on_articulate_exit 保存不变量 + last_saved_moment_id）、
  `src/framework/apps/conversation/local_store.py`（_TurnRecord.interrupted 字段）、
  `.moss_ws/ghosts/lynn/soul.md`（续发协议）。上游 memento.py 与 mindflow 不必改。
- 实施顺序建议：决策二（纯项目侧，先验证持久化链路）→ 决策一（动上游重打 wheel）
  → 决策三（prompt 工程，依赖前两者的数据）。
