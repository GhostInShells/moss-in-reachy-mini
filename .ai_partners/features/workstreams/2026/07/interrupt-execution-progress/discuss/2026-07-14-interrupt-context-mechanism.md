# 打断后上下文机制调查 — echo/lynn、Conversation、执行进度回流全链路

> 2026-07-14，与人类工程师的对话记录蒸馏。本文是 FEATURE.md 的支撑材料：
> 记录调查得到的机制事实与推理，后续设计以此为地基。代码引用基于
> ghoshell_moss 安装版（.venv site-packages）与项目当前代码。

## 1. echo 与 lynn 的实现对比

**echo**（`.moss_ws/src/MOSS/ghosts/echo.py`，7 行）：纯 `AtomMeta` 声明，运行时是上游
`ghoshell_moss.ghosts.atom.Atom`。历史 = 内存 `_history: list[ModelMessage]`
（pydantic-ai 请求/响应对原样堆叠），无窗口裁剪、无持久化、重启即丢（原型明示范围外）。

**lynn**（`.moss_ws/src/MOSS/ghosts/lynn.py`）：继承 Atom，替换三块：

1. 持久化 — 项目侧 `LocalConversationStore`（`src/framework/apps/conversation/local_store.py`）。
   每轮 `_TurnRecord(user_input 纯文本, moment_json 完整 Moment, logos 模型正文)`，
   写 `.moss_ws/runtime/conversations/{scope}/{id}.convo.json` + `.convo_index.yml`（current 指针）
   + `conversations.jsonl`（索引）。logos 只取 TextPart，排除 ThinkingPart。
2. 历史重建 — `model_history()` 从 turns 重建，max_turns 窗口（默认 20，截断在重建时而非存储时）。
3. 打断安全的流式 articulate（producer task + queue 隔离 httpx SSE 取消问题）
   + thinking 档位路由 + interleaved 时的 `moss_execute_ctml` 工具（dry_run 门拒绝返回 Observe 的命令）。

**共同的保存时机缺陷**：都在 `run_stream` 正常走完后才保存
（lynn.py `_produce` 内流循环之后才 `save_model_request`）。中途被 cancel → 该轮不落盘。

另注：`local_store.py` 的 `Conversation.append`（无人使用的默认路径）存
`moment.previous_executed_logos()`；lynn 用的 `append_with_logos` 存模型生成正文。两条路径语义不同。

## 2. 打断/报错时的上下文回流链路

数据流：模型 delta → `articulator.send_nowait` → logos_queue → `Action.received_logos()`
每消费一个 delta 累积进 `ctx._logos`（`base_attention.py:354,369` buffer_executed_logos）
并 feed 给 shell 解释器。轮次结束/abort 时 `stop_at_outcome()`（`base_attention.py:95-105`）
生成 `Reaction{executed_logos, messages, stop_reason}`。

异常分级（`ghost_runtime.py:369-376` 注释）：

| 情况 | AI 下一轮看到什么 |
|---|---|
| InterpretError（CTML 语法/语义错） | 同 attention 下一帧：command-result + shell 状态消息（compiled/done/cancelled/failed/Stop at Exception/ongoing），observe=True 保证有下一帧 |
| 单命令失败 | failed_tasks + result.as_messages() 回流，是否 observe 由 CommandMeta 决定，不中断整体 |
| 被打断（抢占/喊停） | abort("interrupted") → mindflow 继承 `last_outcome()`（`base_mindflow.py:616-621`）→ 新 attention 首帧 previous = Reaction{executed_logos 前缀, 部分结果, stop_reason="interrupted"}。interrupt 原语还会 shell.clear() → pending 变 cancelled。**［07-15 勘误：其中"部分结果"在抢占场景下因快照先于结算而通常为空，模型实际只看到 stop_reason，详见 2026-07-15-snapshot-race-and-save-invariant.md §1/§4］** |
| articulate 异常（API 断流） | 只进 session.output('error')（TUI 通道），不进模型上下文；但 finally 里 `on_articulate_exit(articulator, 部分logos, error)` 仍被调用 —— 这是持久化钩子 |

两条并行输出通道要分清：`session.output(...)` 给人（TUI）；模型只看到回流进
Reaction.messages 的部分（interpretation.messages → action.outcome）。

## 3. 三个"进度"概念的辨析（本 feature 的核心）

| 概念 | 载体 | 语义 |
|---|---|---|
| 生成进度 | `moment.logos`（runtime 回填） | 模型这轮说了什么（全文） |
| **解释进度** | `Reaction.executed_logos` | Action 消费掉、feed 给解释器的**文本前缀**。feed ≠ 执行成功：被 clear 取消的命令也在里面 |
| **执行进度** | `Interpretation.success_tasks / cancelled / pending / failed`；`executed_inputs`（只收成功 task 的 tokens，`interpreter.py:207`） | 哪些命令真正跑完了 —— 用户要的是这个 |

人类工程师显式要求："确保 AI 被打断后还能了解之前的**执行进度**（而不是 CTML 输出/解释进度）"。

## 4. 现状的三个断点

- **断点 A：打断轮不落盘。** 模型生成的完整 CTML 丢失，下一轮连"自己原本打算做什么"都不知道。
  钩子已存在：on_articulate_exit 拿得到部分 logos + error。
- **断点 B：executed_logos 有数据不渲染。** 它随 moment_json 持久化（下一轮 moment 的 previous
  Reaction 里），但 `as_request_messages`（`memento.py:240-256`）只渲染 previous.messages +
  stop_reason；tag='executed' 渲染只在 `to_history_turns`（`memento.py:283-284`），lynn 不走。
  —— 但注意结论 3：单独渲染它不满足需求，它是解释进度。
- **断点 C：task 级执行状态没有结构化回流。** `_stream_execute` 只把统计文本
  （status_messages 的 done/cancelled 计数）塞进 outcome。精确清单（成功命令 tokens）在
  Interpretation 里躺着，Interpretation 对象用完即弃。

## 5. 设计方向（草案，未定稿）

1. 执行进度回流：把 `interpretation.executed_inputs`（或 success_tasks 的 tokens 清单）
   作为结构化消息加进 `action.outcome(...)`，随 Reaction.messages 自然入帧、随 moment_json 入盘。
   落点候选：改 `ghost_runtime._stream_execute`（上游）vs 项目侧 hook。
2. 打断轮持久化：lynn `on_articulate_exit` 在 error 非空时 `append_with_logos`
   + `_TurnRecord.interrupted` 标记。
3. 历史渲染：model_history 重建时，interrupted 轮之后的帧补渲染执行进度消息。
4. soul.md 协议：看到 interrupted + 成功清单 → 只续发剩余命令；speech 注意语境衔接
   （说话被掐断不宜从半句硬续）。
5. 未执行余量的计算：生成全文 − 成功命令集（按 task tokens 做差，而非文本前缀减法）。

## 6. 附：Conversation / Moment / History 分工（背景知识）

- **Moment** = 单帧运行时关键帧：percepts（本轮输入，source-keyed 覆盖去重，入史入盘）、
  perspectives（实时快照如 moss_dynamic，用完即弃，to_json 排除）、hint（仅本轮）、
  command_logos（思考前已执行的反射弧，tag='executing' 渲染）、
  previous: Reaction（非全双工模型的缝合层）、logos（本轮输出）。
- **History** = `Ghost.model_history()`：echo 内存原样；lynn 从 Conversation 重建 +
  max_turns 窗口。历史中 perspectives 被有意遗忘。
- **Conversation** = 持久化事实存档（scope 下多对话文件 + 索引，可 create/switch）。
  History 是它的投影（截断 + 降维 + 适配模型消息格式）。
