---
created: 2026-07-15
depends: []
description: 修复打断场景下的执行记账缺失：模型输出 N 个 CTML、shell 执行到一半被打断时，conversation 持久化的是完整 logos
  且无任何执行状态标注，ghost 下一轮误认为全部执行完成。方案：读时注入 shell_report （stash Interpretation.task 级记账，存储零改动）。
milestone: null
priority: P1
status: in-progress
status_note: 代码+真链路单测(17例)完成;持久层注记(回退路径+stop_reason 透出)已实装,打断注记跨 turn/跨进程存活;剩实机 smoke(范围收窄)
title: Lynn Interrupted Logos Accounting
updated: '2026-07-16'
---

# Lynn Interrupted Logos Accounting

> Use `moss features set-status lynn-interrupted-logos-accounting <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## 上下文还原路径（分身必读）

按顺序读完以下内容即可还原全部推演上下文，无需重新翻上游包：

1. **本文件全文** —— 问题、机制、方案、风险都在这里。
2. **`.moss_ws/src/MOSS/ghosts/lynn.py`** —— 改动主战场。重点看：
   - `articulate()`（~L192）：producer 在 LLM 流结束瞬间调
     `save_model_request(moment, stream.response)`（~L228），此时 shell 可能还在执行；
   - `save_model_request()`（~L134）：把完整 response 文本存成 logos；
   - `model_history()`（~L115）：读历史时 `user_input` 非空就不解析
     `moment_json`，previous 信息（stop_reason 等）全丢。
3. **`src/framework/apps/conversation/local_store.py`** —— 持久化层。
   `_TurnRecord`（L58：user_input / moment_json / logos 三字段）、
   `LocalConversation.append`（L111：框架原版用 `moment.previous_executed_logos()`
   当 logos —— lynn 用 `append_with_logos` 短路了这个设计）。
4. **上游包（`.venv/lib/python3.12/site-packages/ghoshell_moss/`），只需三处**：
   - `core/blueprint/memento.py`：`Reaction`（L20，字段 `executed_logos` /
     `stop_reason` / `messages`）、`Moment.to_json`（L133，`exclude_defaults=True`
     → executed_logos 非空即序列化）、`previous_reaction_messages`（L210，
     只渲染 messages + stop_reason，**不渲染 executed_logos**）、
     `to_history_turns`（L283，`<executed>` 只在上一轮无模型 logos 时入史）；
   - `core/mindflow/base_attention.py`：`buffer_executed_logos`（L61）、
     `_logos()` 消费循环（L354/L369：每 yield 一个 delta 记一个 →
     executed_logos = 被消费的 delta 前缀）、`stop_at_outcome`（L98：
     写入 `Reaction.executed_logos`）；
   - `core/concepts/interpreter.py`：`Interpretation`（L134）——
     `executed_inputs` 只在 `task.success()` 时追加 task.tokens（`on_done_task`），
     `status_messages()` 能产出 done/cancelled/failed/ongoing 计数。
     这是方案 A 数据源失真时的备选数据源（见"风险与备选"）。
5. **实机数据样例**：`.moss_ws/runtime/conversations/default/*.convo.json` ——
   注意其中 `previous` 只有 `moment_id`、没有 executed_logos（见"必须先做的验证"）。

## Motivation

实机问题：LLM 输出 logos 含 10 个 CTML 命令，shell 执行到第 5 个时上游
（mindflow abort）打断。但 lynn 的 `save_model_request` 在 LLM 流结束时就把
**完整 10 命令文本**存成 turn record 的 logos，没有任何"哪些执行了/哪些没有"
的标注。下一轮 `model_history()` 把它原样当 assistant 历史还给模型，ghost
直接认为 10 个全执行完了 —— 系统性幻觉。

## 机制事实（已核实，2026-07-15）

1. **框架有执行记账**：mindflow 逐 delta 消费 logos 并缓冲
   （base_attention.py），打断即停止入账；`stop_at_outcome()` 把缓冲写进
   `Reaction.executed_logos`；下一个 Moment 经 `previous` 携带它。
2. **数据已在库里**：`Moment.to_json` 是 `exclude_defaults=True`，
   `previous.executed_logos` 非空就序列化 → lynn 存的 turn N+1 的
   `moment_json` 天然携带 turn N 的执行记账。**存储层零改动，旧文件天然兼容**。
3. **但没人渲染它**：`previous_reaction_messages()` 只透出 messages 和
   stop_reason；`<executed>` 仅在上一轮无模型 logos 时入史。就算走框架原路径，
   模型也看不到"执行到哪"。注记逻辑必须自己写。
4. lynn 的 `model_history()` 在 `user_input` 非空时不解析 moment_json，
   连框架本来给的 stop_reason 都丢了。

## 方案（A：读时注入，存储不动）

改动全部集中在 `.moss_ws/src/MOSS/ghosts/lynn.py`，三处：

### ① helper `_execution_report(prev_logos, previous: Reaction) -> str | None`

```
executed = previous.executed_logos
空 或 归一化后 == prev_logos        → None（正常轮，零 token 开销，行为不变）
是 prev_logos 的前缀               → remainder = prev_logos[len(executed):]
    → "<shell_report>上轮输出被打断: 以下命令未被执行:\n{remainder}</shell_report>"
对不齐                             → "<shell_report>上轮被打断, 实际执行的部分:\n{executed}</shell_report>"
```

mindflow 逐 delta 累加 → executed 理论上严格是 response 文本前缀，remainder
切法成立；对不齐时退化报全文，不会产错。

### ② `model_history()` 读时注入

每条 record 都解析 moment_json（max_turns=20，开销可忽略），report 作为
TextPart 注入**下一轮 ModelRequest 的最前面**（不改写 assistant 消息 ——
模型"确实说过"10 个命令，历史保真；"哪些没执行"是世界反馈，属 request 侧，
与框架 `<stop_reason>` 的放置一致）。顺手把 stop_reason 也透出（现在纯
user_input 路径丢了它）。

### ③ live 轮同样注入

打断后的当下这一轮，`to_model_request(moment)` 走 atom 的 adapter
（`ghoshell_moss/ghosts/atom/_runtime.py:48` → `_adapter.moment_to_request`），
同样不渲染 executed。在 articulate 里对 live moment 用同一个 helper 注入
（prev_logos 取 conversation 最后一条 record 的 logos）。历史和 live 共用 ①，
格式一致。

### 边界情况

- **LLM 流中途被打断**（非 shell 执行中断）：producer 被 cancel，
  `save_model_request` 没跑，该轮无 record。turn N+1 的 `previous.moment_id`
  对不上上一条 record 的 moment id → 用 **moment_id 对齐守卫**：对不上时不做
  前缀比较，直接注入 `<executed>` 全文（框架 to_history_turns 同款做法）。
  顺带救回"流中断轮完全失忆"的一半。
- **旧 convo 文件**：previous 无 executed_logos → helper 返回 None，行为不变。

### 预期效果

场景：10 个 CTML，执行到第 5 个被打断。改后下一轮模型看到：

```
[assistant] <cmd1/>...<cmd10/>
[user] <shell_report>上轮输出被打断: 以下命令未被执行:
       <cmd6/>...<cmd10/></shell_report>
       <stop_reason>...</stop_reason>
       新输入
```

正常未打断轮：上下文与现在逐字节一致，回归风险面为零。

## 必须先做的验证（方案地基）

打断场景加日志观察 `moment.previous`，确认两点：

1. **executed_logos 是否真的被填充**。实机样例
   （`runtime/conversations/default/*.convo.json`）里 previous 只有 moment_id ——
   可能是测试数据，也可能 lynn 运行路径没接 mindflow 的 `stop_at_outcome()`。
   没填的话方案 A 无地基，需先排查 lynn 的 moment 生成链路。
2. **乐观偏差多大**。mindflow 记的是"被消费的 delta"，消费 ≈ 喂给解释器 ≠
   执行完成。若 action 消费无背压（命令瞬间全被拉走、在 channel 队列排队），
   打断时 executed 已是全文 → 报告失真为"全执行了"。

## 风险与备选

- 验证 2 实测偏差大时：管道（①②③）不变，**数据源换成 Interpretation 的
  `executed_inputs`**（只记 `task.success()` 的 tokens，精确到命令粒度）。
  接入点待查：执行 response CTML 的 interpreter 在框架 mindflow action 内部，
  lynn 侧可通过 `shell.interpreting()` 或 `on_task_done` 回调拿。这是往
  方案 B（task 级记账）靠半步，只在必要时做。
- 相关历史包袱：Ctrl+G 打断功能曾回滚（见 auto-memory
  `project_interrupt_rollback.md`，框架 BaseAction.wait_ready 吞 None 哨兵
  致死锁）——验证打断场景时注意别踩同一个坑，当前"上游打断"具体触发路径
  需在验证阶段确认。

## TODO

- [x] 验证 1：打断场景实测 `moment.previous.executed_logos` 是否被填充（静态推演收口）
- [x] 验证 2：实测消费点滞后执行多少（乐观偏差，静态推演收口）
- [x] 实现 ①②③ + moment_id 对齐守卫（2026-07-15 lynn.py 已实装）
- [x] 单测：`tests/ghosts/` 下补打断场景测试（无 stash / interpreted / cancelled 错位 /
      normal 轮零注入 / live 轮注入）—— 20 例，全部通过
- [x] 真链路集成测试：真 CTMLShell + PyChannel + shell.clear() 打断,验证
      Interpretation 记账 + lynn stash→report 全链
      （2026-07-16 已并入 `tests/ghosts/test_interrupted_logos.py`,全部场景
      真链路构造,17 例）
- [x] 持久层注记（回退路径 + stop_reason 透出,2026-07-16）：model_history
      的 user_input 分支渲染 `previous_reaction_messages()`,打断注记跨
      turn/跨进程存活,详见同日 Implementation Note
- [ ] 实机打断验证（范围已收窄,见 2026-07-16 note）：mindflow abort 真实触发路径 +
      `_articulate_loop`/`_action_loop` 并发下 save_model_request 实际时序

## Key Decisions

### 1. 读时注入而非写时回填

存储已含全部所需数据（机制事实 2），写时回填（amend 上一条 record）反而引入
存储格式变更和 crash 一致性问题。读时注入零迁移、可随时回退。

### 2. 注记放 request 侧，不改写 assistant 历史

模型确实输出过全部命令，篡改 assistant 消息会教模型模仿注记格式，且历史失真。
执行状态是世界的反馈，语义上属于下一轮输入。

## Implementation Notes

### 2026-07-15 进场静态推演(实现前)

链路核实(全部读过源码,行号以安装版为准):

- **验证 1 的静态链路是通的**:ghost_runtime 三循环
  (`host/ghost_runtime.py` `_main_loop` L245 / `_articulate_loop` L280 /
  `_action_loop` L361)→ `articulator.send_nowait` → `ctx.logos_queue` →
  `action.received_logos()` → `buffer_executed_logos`;打断时
  `base_mindflow.py:606 _create_attention_from_impulse` abort 旧 attention 后取
  `last_outcome()`(= `ctx.stop_at_outcome()`),新 attention 首帧 moment 由
  `inherit_outcome.new_moment()` 构造(base_attention.py:501)。静态上
  previous.executed_logos **应该被填充**(正常轮=上轮全文)。
- **实机样例"全空"已解释,验证 1 收口(不需实机)**:2026-07-11 convo 的
  6 轮 previous 全部只有 moment_id —— 与 moss.log 交叉比对,6 轮的 created
  与当天 6 次短命 session(每次 ~15s 的 experiment 快跑)启停一一对应,
  **每轮都是新进程首轮**,走 `base_mindflow.py:620` 的
  `inherit_outcome = Reaction()` 兜底分支。铁证:previous.moment_id 与本轮
  moment.id 是同毫秒连续 ULID(恰差 1)—— `Reaction()` 的 default_factory 与
  紧随的 `new_moment()` 背靠背生成。机制没坏;磁盘上只是不存在任何
  "同 session 第二轮" 数据(全库扫描确认 pattern 全 F)。推论:
  ① 同 session 第二轮起 previous 会正常携带记账;② moment_id 对齐守卫
  被证实必要 —— 跨进程首轮的 previous.moment_id 是随机新 id,对不上任何
  已存 record。
- **验证 2 静态已有结论(不利于方案 A 原数据源)**:
  `_stream_execute` 阶段 1 `async for delta in action.received_logos():
  interpreter.feed(delta)` —— feed 无背压,速度=LLM 流速;命令 task 异步执行。
  ⇒ executed_logos 语义 = "被 feed 消费的 delta" ≈ "模型已流出的文本",
  **不是** "shell 已执行"。Motivating scenario(流结束后、执行第 5 个命令时打断)
  下 executed_logos == 全文 → helper 前缀比较返回 None → 主场景完全失明。
  只有"LLM 流进行中被打断"时才是真前缀(且仍偏乐观:已 feed 未执行的命令计入)。
- **新发现(备选数据源已半接入)**:打断时框架把 `interpretation.as_messages()`
  (done/cancelled 计数 + "Stop Reason: interrupted")经 `action.outcome()` →
  `Reaction.messages` 送进下一轮 moment;atom adapter 的 `as_request_messages()`
  会渲染它 —— live 轮模型其实能看到粗粒度状态。但 lynn `model_history()` 的
  user_input 短路把它和 stop_reason 一起丢了;且计数不含命令身份("哪 5 个没执行"
  说不出)。⇒ 若换数据源,Interpretation.executed_inputs(task.success 粒度)语义
  正确,且 Reaction.messages 通道已存在可参照。

推论:方案 A 管道(①②③读时注入)不变;验证 1 已收口(机制正常,样例全是
跨进程首轮);数据源因验证 2 的静态结论要走"风险与备选"里的 Interpretation
路线 —— executed_logos 在主场景(流结束后执行中被打断)恒等于全文,失明。

### 2026-07-15 Interpretation 接入通道调查(任务收口)

三个关键事实,全部源码核实:

1. **打断后 `shell.interpreting()` 拿不到 Interpretation**:
   `ctml_shell.py:521 stop_interpretation()` 置 `self._interpreter = None`,
   `old.close(cancel_executing=True)` 的返回值被丢弃(future resolve None)。
   ⇒ 下一轮再查询已晚,**必须在 turn 内 stash 引用**。
2. **stash 引用可信 —— 记账终态化是同步的**:
   `interpreter.py:476 close()` 先对全部未完成任务 `t.fail(INTERRUPTED)`
   (L499-502),后置 `interpretation.done = True`(L510);而
   `command.py:1469 _set_result()` **同步**遍历 done callbacks →
   `_task_done_callback` → `interpretation.on_done_task()`。
   ⇒ `shell.clear()` await 完成后,stash 的 Interpretation 即一致终态
   (interrupted=True、cancelled/failed/pending 记账齐全)。对象被
   done-callback 原位 mutate,turn 内早期 stash 的引用始终有效。
3. **一 turn 一 interpreter**:`ghost_runtime.py:447` 每个 action 的
   `_stream_execute` 开头 `shell.interpreter(kind='append')` 创建一次,
   L448 拿 interpretation,全程同一对象。注意 append 语义:上轮 undone_tasks
   会挂进本轮 interpreter 记账(interpreter.py:141-145 共享 task +
   done callback)—— report 列命令名时可能含上轮遗留命令,语义仍正确,可接受。

**接入设计(数据源定稿)**:

- lynn 在 `save_model_request`(LLM 流结束点)stash
  `(moment.id, shell.interpreting().interpretation())`。时序成立:
  `_action_loop` 与 `_articulate_loop` 并发,interpreter 在消费第一个
  delta 前创建,LLM 流结束时几乎必然已存在。防御:interpreting() 为
  None 或 is_closed 时不 stash。
- report 生成(下一轮,live+history 共用 helper):stash 的 moment_id
  与 record/moment 的 previous.moment_id 对齐 且 interpretation.done
  → 精确 report:success_tasks(已执行)/ cancelled+failed+pending
  的 caller 名(未执行);interrupted=False 的正常轮返回 None,零注入。
  未 done 时读快照也不产错(记账只会偏保守)。
- **回退路径**(跨进程重启 / stash 缺失 / moment_id 失配):用 moment_json
  已持久化的 `previous.messages`(status_messages 粗粒度计数)+
  `stop_reason` —— 比现状(全丢)仍是净改进。
- 不再需要 executed_logos 前缀切分:task 粒度直接列出"哪些命令没执行",
  比前缀比较更精确且无对不齐退化分支。
### 2026-07-16 真链路集成测试收口(实机验证范围收窄)

`tests/ghosts/test_interrupted_logos_integration.py`(5 例)用零 mock 的真链路
复现 motivating scenario:真 `CTMLShell`(`new_ctml_shell()`)+ 真 `PyChannel`
(blocking,5 命令 a/b/c/d/e,c 阻塞在 gate)→ feed 真 CTML → commit →
wait_compiled(= LLM 流结束点,stash 时序与 save_model_request 一致)→
c 执行中 `await shell.clear()`(与 ghost_runtime `_check_abort_and_clear` →
`stop_interpretation` → `close(cancel_executing=True)` 完全同路径)。

证实三点:

1. **数据源语义正确**:执行 2 个、第 3 个执行中打断 → 真 Interpretation
   `success={t:a,t:b}`、cancelled/failed/pending 并集 = `{t:c,t:d,t:e}`、
   `interrupted=True`、`done=True`。
2. **lynn 全链正确**:真 shell 进 container → `_stash_interpretation` stash 的
   引用即 live `interpreting().interpretation()`(`is` 同一对象),打断后被
   done-callbacks 原位终态化 → `_gen_report` 产出 "t:c/t:d/t:e 未被执行,
   已执行 2 个"。
3. **正常轮零注入**:全部执行完 `interrupted=False` → report 恒 None。

实机验证剩余面(单测构造不了的):
- mindflow abort 的真实触发路径:`action.is_aborted()` 何时置位、
  哪条用户操作路径能触发(Ctrl+G 已回滚,见 auto-memory);
- `_articulate_loop` / `_action_loop` 真并发下 `save_model_request` 的实际时序
  (LLM 流结束时 interpreter 是否必然已创建 —— 静态推演"几乎必然",实机确认)。
### 2026-07-16 持久层注记实装(回退路径 + stop_reason 透出,解除 "turn N+2 复发")

问题:stash 的精确 report 是 pop 一次性消费,只在 turn N+1 注入;N+2 起
`model_history()` 重建又是干净的完整 logos,幻觉复发;跨进程重启 stash 全空。

机制核实(源码):`ghost_runtime._action_loop` L399 **每轮**(不只打断轮)
`action.outcome(*interpretation.as_messages(), ...)` → `stop_at_outcome()` →
`Reaction.messages` → 随下一轮 moment_json 落盘。as_messages = 状态计数
(打断轮含 "Stop Reason: interrupted")+ 命令结果消息(interpreter.py L171
"运行结果中需要观察的消息体")。live 轮 `to_model_request` 经
`as_request_messages()` 本就渲染它;唯独 lynn `model_history()` 的
user_input 短路分支把它连同 stop_reason 一起丢弃。

实装:user_input 分支渲染 `moment.previous_reaction_messages()`
(messages + stop_reason,`to_content_string()` 与 adapter 同款 tag 包裹),
顺序 = 精确 report → 持久注记 → user_input。效果:

- 打断注记("Stop Reason: interrupted" + cancelled 计数)每次重建都在,
  跨 turn、跨进程存活;stash 精确层(点名命令)仍是 N+1 的增强。
- 顺带修复:正常轮的命令结果消息此前也被短路丢弃 —— 现在历史与模型当轮
  live 请求看到的内容一致(历史保真是修复而非回归;previous 为空的记录
  逐字节不变)。
- 测试:test_persisted_annotation_survives_rebuilds(两次重建,stash 耗尽后
  注记仍在)/ test_restart_without_stash_still_annotated(新 ghost 实例)/
  test_stop_reason_rendered / test_normal_turn_status_also_persisted。
