# 快照时序缺陷与保存不变量 — 决策一/二的自洽性推演

> 2026-07-15，对 FEATURE.md 三项待定决策做原理自洽性检查的记录。
> 逐环核对了 ghoshell_moss 0.1.0b0 安装版代码，**推翻了决策一的原草案**，
> 并修正 07-14 文档的两处结论（见文末勘误）。本文是 Key Decisions
> 第 2、3 条的完整推理链。

## 1. 决策一原案的致命缺陷：快照先于结算，抢占路径消息必丢

原案：在 `_stream_execute` 结算处把进度消息经 `action.outcome(...)` 写入，
期望沿 `ctx._outcome_messages → stop_at_outcome() → Reaction.messages →
新 attention 首帧 moment.previous` 自然入帧。链路每一环都存在
（`base_attention.py:133-137, 95-105`；`memento.py:210-218`
`previous_reaction_messages` 渲染 `reaction.messages + stop_reason`）。

**但抢占打断的时序使它必然失效**（`base_mindflow.py:606-623`）：

```python
async def _create_attention_from_impulse(self, impulse):
    ...
    self._current_attention.abort("interrupted")              # ①
    inherit_outcome = self._current_attention.last_outcome()  # ② 无 await, 立即快照
```

①② 之间没有任何 await。而被打断的 action 此刻还在 `_stream_execute` 里，
要感知 abort → 退出 feed 循环/`wait_stopped` → `await shell.clear()` →
结算 `interpretation.as_messages()` → **然后才** `action.outcome(...)`，
中间隔着多个 await。三循环托管在同一个 matrix 事件循环
（`ghost_runtime.py:228-230`），所以②必然先执行；`stop_at_outcome` 是
`extend` 拷贝快照，之后写入 `_outcome_messages` 的消息永远进不了那个 Reaction。

更根本：**执行进度数据本身是 `shell.clear()` 结算的产物**（pending → cancelled
的计数在 clear 时才产生），而继承快照发生在 clear 之前。所以任何
"结算时 push 进 outcome"的设计在抢占路径上都**结构性**赶不上快照——
不是概率竞态，是确定性顺序错位。

### 快照时序的两面

| 路径 | 快照时机 | 安全性 |
|---|---|---|
| 同 attention 内 observe 推进（InterpretError 自我纠正） | `attention._loop` 先 `await _articulate_stop_event` + `await _action_stop_event` 再 `next_frame()` 快照（`base_attention.py:705-719`） | **安全**：outcome 先于快照 |
| 跨 attention 抢占继承 | `_create_attention_from_impulse` 快照无 await 紧跟 abort | **不安全**：快照先于结算 |

原案对 InterpretError 场景自洽，唯独对抢占场景失效——而抢占正是本 feature 的主场景。

## 2. 修正方案：mindflow.buffer 通道（上游现成机制）

上游存在一条专门"向下一个 moment 投递消息"、不受快照时机影响的通道：

- `mindflow.buffer(messages)` 线程安全暂存（`base_mindflow.py:225-227`）；
- 每个新 attention 在 `_set_attention` 时被注册
  `with_percepts_func("MindflowBuffer", self._pop_buffer)`（`base_mindflow.py:657`）；
- 新 attention 首帧 `_prepare_moment` 弹出 → `moment.percepts`
  （`base_attention.py:642-651`）→ 入请求、入 moment_json、入历史。

**时序严格安全的论证**：`_main_loop` 串行消费 attention
（`async for attention in mindflow.loop()`），旧 attention 的 `async with` 块
要等 `_action_stop_event`（即 `_stream_execute` 返回 + `action.outcome` +
`__aexit__` 全部完成，"即便 aborted 也要等运行结束"，`base_attention.py:702-706`）
才退出；之后新 attention 先 `await shell.clear()`（interrupt impulse，
`ghost_runtime.py:260-261`）再进 loop → `_prepare_moment` → 弹 buffer。
所以在 `_stream_execute` 结算处（interpretation 已终态）调
`self._mindflow.buffer([progress_msg])`，消息**保证**落在新 attention
首帧 percepts，无竞态。

### 双路投递设计

1. 落点在上游 `ghost_runtime._stream_execute`——唯一同时持有 interpretation
   终态与 mindflow 引用的位置。项目侧无干净替代：`on_task_done` 回调在函数内部
   注册、interpretation 不外露；子类覆写 `_stream_execute` 等于复制上游百行代码。
2. 正常 / InterpretError 路径照旧走 `action.outcome`（渲染统一做在
   `Interpretation.status_messages()`，feed/compile/execute 三个 abort 出口 +
   正常出口共四处一次覆盖）；`action.is_aborted()` 时额外 `mindflow.buffer(...)`。
   两路按路径分流不重复：abort 路径的 outcome 反正是死信。
3. 消息内容：成功命令 tokens 全文（`"".join(executed_inputs)`，
   `interpreter.py:207` 只收成功 task 的 tokens，是续发做差的直接原料）
   + cancelled/pending 的 caller 清单。只在 `interrupted` 或有 cancelled/pending
   时输出详单，控制 token 成本。
4. 待验证边角：`_main_loop` 只对 `impulse.interrupt=True` 先行 `shell.clear()`。
   若存在不带该标记的抢占 impulse，串行化仍由 `_action_stop_event` 兜底
   （旧 action 结算完 `_main_loop` 才轮到新 attention），结论不变。

代价：ghoshell-moss 以本地 wheel 锁定安装（`pyproject.toml:77` →
`dependencies/ghoshell_moss-0.1.0b0-py3-none-any.whl`），改上游需重打 wheel。
一次性摩擦，换项目侧 hook 的持续脆弱性，值得。

## 3. 决策二：打断信号勘误 + 保存不变量

**勘误（对 07-14 讨论中的口头结论）**：打断传播不是 task cancellation。
机制是 abort 置位后 `articulator.send_nowait(delta)` 主动抛
`AttentionAbortedError`（`base_attention.py:254-256`；Exception 子类，
`blueprint/mindflow.py:694`）→ `_run_articulator` 的 `except Exception` 捕获
（`ghost_runtime.py:347-348`）→ finally 里以 **error 非空** 调
`on_articulate_exit`。生成中被打断时 error 可靠非空。

但实现不必依赖 error 判空。存在一个更稳的 **happens-before 不变量**：

- lynn `_produce` 里 `save_model_request` 在 `_DONE` 入队**之前**执行
  （`lynn.py:228,235`）；`on_articulate_exit` 要等外层 async-for 消费到
  `_DONE`/异常之后才触发。**正常完成的轮必然先被 `_produce` 保存**，
  由队列顺序保证，非竞态。
- 因此规则：lynn 记录 `last_saved_moment_id`；hook 里若
  `articulator.moment.id` 未保存过且 logos 非空 →
  `append_with_logos` + `interrupted=True`。**任何轮到 hook 才保存，
  本身即证明该轮异常结束**（生成中被打断 / API 断流 / shutdown cancel），
  连 error 判空都不需要，error 内容仅作附注字段。
- 边界已核实：hook 在 `async with articulator` 块内触发，`_exited_event`
  未置位，`articulator.moment` 可访问且 `moment.logos` 已回填
  （`ghost_runtime.py:353`）；`thinking_effort=='none'` 以 `('', None)` 调 hook，
  被"logos 非空"条件自然挡掉；`_TurnRecord.interrupted: bool = False`
  对旧 convo.json 走 pydantic 默认值，零迁移。
- shutdown cancel 残留口子：`_run_articulator` 被真正 cancel 时 finally 仍跑，
  error=None 但按不变量规则会存 interrupted=True——标记恰好也对
  （确实异常结束）。写盘可能不完整属 crash 一致性范畴，本 feature 不管。

### 语义边界：interrupted 标记"生成被打断"，不是"执行被打断"

| 子场景 | 持久化结局 | 执行进度从哪来 |
|---|---|---|
| 生成中被打断（话说一半） | hook 补存部分 logos + interrupted=True | 下一轮 percepts（buffer 消息） |
| 生成完成、执行中被打断（最常见） | `_produce` 已存全文 logos + interrupted=False | 同上 |

场景 2 不是漏洞而是分工：hook 触发时 action 还在跑，执行结局在 clear 结算前
根本不存在，该轮记录只回答"当时打算做什么"。"实际做成了哪些"由决策一的通道
在下一轮 `moment.percepts` 回答，`stop_reason="interrupted"` 提示模型做对齐。
信息闭环：**轮 N 存计划全文（决策二）+ 轮 N+1 percepts 带执行清单（决策一）
+ soul.md 按 tokens 做差续发（决策三）**。

## 4. 对 07-14 文档的勘误清单

1. **第 2 节表格"被打断"行**：'新 attention 首帧 previous = Reaction{...部分结果...}'
   ——其中"部分结果"（结算统计消息）在"新输入直接抢占"场景下因快照时序**应为空**，
   模型通常只看到 stop_reason。只有打断落在两帧之间、或 attention 早已 abort
   而新 impulse 迟到时，消息才赶得上快照。建议运行时验证确认。
2. **打断传播机制**：经由 `send_nowait` 抛 `AttentionAbortedError`，
   `on_articulate_exit` 的 error **非空**（07-14 后的口头讨论一度误判为
   error=None，以此文为准）。
