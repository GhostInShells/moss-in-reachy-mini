---
created: 2026-07-17
depends: []
description: Lynn 对话历史从手搓平行实现迁移回框架 memento 通道 (Moment.to_history_turns), 同时修复打断轮丢失/历史压缩/tool
  表达缺席。
milestone: null
priority: P2
status: in-progress
status_note: 代码+测试完成(36 passed), 待真机 bringup 冒烟验证
title: Chat History Memento Migration
updated: '2026-07-17'
---

# Chat History Memento Migration

> Use `moss features set-status chat-history-memento-migration <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

用户反馈多轮对话有割裂感: 历史说的话 AI 看不到, 多轮逻辑结合不起来。诊断确认
`LynnGhost.model_history()` 是绕开框架 memento 通道的手搓平行实现, 有五个具体病灶:

1. **打断轮整轮蒸发**: `save_model_request` 只在流正常结束后调用, 打断 → 该轮用户
   输入 + AI 部分输出都不落盘。mindflow 不重投递被打断轮的 percepts(已探查确认),
   语音场景打断频繁, 这是割裂感最大来源。
2. **历史轮压成裸台词**: 旧 user_input 分支只渲染纯文本, 丢 system-tag percepts、
   丢 Message meta(说话人/时间)、丢 previous_reaction_messages。
3. **思考期 tool 表达丢失**: `moss_execute_ctml` 提交的 CTML 直达 shell, 绕过
   logos_queue/executed_logos, AI 不记得自己思考期说过的填充语/做过的动作。
4. **空 logos 轮产生连续 user 消息**, 回合结构错位。
5. **max_turns=20 硬截断无标记**; `get_effective_messages` 是死代码。

框架 memento.py 已有完整设计(`as_history_messages` + `to_history_turns`: 以 logos
为回合分割线、无 logos 轮 buffer 进下一回合、缝合 executed/reaction 消息)。迁移
过去, 历史渲染与 live 轮同源, 消除平行实现漂移风险。

## Design Index

- Key design documents: `design/`
- Key discussion records: `discuss/`
- 实施计划(已批准): 见 git 记录与本文件 Key Decisions

## Key Decisions

- **打断轮入史 = 已流出文本, 不依赖 executed_logos**。曾考虑用框架
  `Reaction.executed_logos`(语义上是"已投喂执行流水线"的部分), 被否:
  存量数据显示该字段**全空**, 框架该链路在当前部署可能没工作(根因待查, 见观察项);
  且 executed_logos 语义是"已投喂"而非"已执行完成", 也不能精确表达执行状态。
  用户指出的关键约束: 流出 10 个任务可能只执行 5 个就被打断, 若按流出全记,
  下一轮模型会误以为 10 个都完成了。
- **"哪些命令没执行"由两条已有通道注记**, 与 logos 正交:
  1. 持久层 `Reaction.messages` — interpretation.as_messages()(状态计数 + 命令
     结果, 打断轮含 stop_reason)随下一轮 moment 落盘, 由 `to_history_turns`
     每次重建时渲染, 跨 turn 跨进程存活;
  2. 精确层 `<shell_report>`(lynn.py `_gen_report`)— stash 本进程
     Interpretation 引用, task 粒度点名未执行/失败命令, 紧邻的下一活轮注入一次。
- **tool 伴随表达入史**: `_ToolExpressionLog` 记账, `moss_execute_ctml` 提交成功
  (submitted)后 append CTML, 落盘时 drain 拼在该轮 logos 之前(思考期表达先于
  正文)。log 实例挂在 LynnMeta(lazy property), tool 闭包与 ghost 共享。
- **logos 写进 moment 本体存储**: `append_with_logos` 落盘前
  `moment.model_copy(update={'logos': ...})`, 存储的 moment 链可直接喂
  `to_history_turns`。存量老格式(logos 只在 record 层)读时注入
  (`LocalConversation.moments()`), 不做文件迁移(存量仅开发数据)。
- **截断加标记**: 超 max_turns 截断后, 首个 request 前插
  `<history_truncated>N earlier turns omitted</history_truncated>`。
- **打断落盘位置在 articulate 的 finally**: 消费循环累积已 yield 的 delta,
  `_produce` 正常结束置 saved 标志; finally 中未 saved(打断/异常)则
  `_persist_turn(moment, 部分文本)` + `_stash_interpretation`。
- 不新增 git 分支, 直接在 dev 上做(用户指示)。

## Implementation Notes

- `model_history` 重写后 shell_report 注入从历史路径移除 — articulate 活轮注入
  (读 turns[-1] 的 moment id)已覆盖, `_gen_report` pop 一次性消费不会重复。
- `save_model_request` 只取 TextPart: thinking 开启时 response.parts 混有
  ThinkingPart(也有 content 属性), 不能泄漏进持久化 logos。
- `_build_moss_tools` 从 staticmethod 改为实例方法(要拿 tool_expression_log),
  测试调用方式随之改为 `LynnMeta()._build_moss_tools()`。
- 删除死代码 `LocalConversation.get_effective_messages`(全仓无调用者)。
- 测试: `tests/ghosts/test_lynn_history.py`(10 例, 真 LocalConversation +
  真 Moment/Reaction, 模型边界用 pydantic_ai FunctionModel, articulate 级
  打断用真 task cancel)。回归 36 passed。
- **入参观测**: 探索过两条路都被否 — pydantic-ai OTel + Phoenix/otel-tui
  (用户看过后觉得不对), 以及 articulate 前全量 dump 到
  conversations/{scope}/inspect/(实现后用户嫌太冗余, 已删)。需求(可视化
  观测每轮模型入参)仍在, 形态待用户想清楚再做。

### 观察项(不阻塞, 待跟进)

- ~~executed_logos 存量全空的根因未查明~~ **已解除(2026-07-17)**: 迁移后真机
  产生的新 convo 数据中 executed_logos 已有值, 框架链路工作正常; 此前"全空"
  是老数据的陈旧观察。本迁移本就不依赖它, 无需跟进。
- **连续 user 消息的端点合并**: 无 logos 收尾 buffer 作为 ModelRequest 与 live
  user_prompt 相邻为连续 user 内容, 依赖 pydantic_ai/Anthropic 端点合并,
  真机冒烟时验证。
- **percepts 含 Base64 图片将随历史重放**(旧实现文本分支会丢掉), 观察 token 成本;
  必要时在 messages_to_parts 前对历史轮做图片降采样/占位。