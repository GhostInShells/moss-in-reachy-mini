---
created: 2026-07-16
depends: []
description: moshi 五状态机从手写 switch_state 命令迁移到框架 StatefulChannel： main_state 装剧情公共轴，五个
  ChannelState 装各自纪律与专属命令， 推翻 outline-five-state-course 的"手写命令"机制选型。
milestone: null
priority: P1
status: in-progress
status_note: 07-16 迁移落地：main.py 五态框架化 + test_state_machine 12 用例 + states/文档回写，82
  测试全过，待提交与端到端验证
title: Moshi 状态机迁移到框架 StatefulChannel
updated: '2026-07-16'
---

# Moshi 状态机迁移到框架 StatefulChannel

> Use `moss features set-status moshi-stateful-channel <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

推翻 `outline-five-state-course` 的 Key Decision"机制选型：手写命令，不用框架
StatefulChannel"（人拍板，2026-07-16）。

原选型的核心论据是"五状态共享同一份剧情运行时，拆成五个 ChannelState 得让剧情
数据穿过状态对象边界，把两轴重新搅在一起"。复审推翻该论据：

- **框架结构恰好表达两轴正交**：main_state（公共命令 + 公共 context）= 剧情轴
  载体，五个 ChannelState（各自纪律 md 注入 + 专属命令）= 状态轴载体。
- **剧情数据不需要穿对象边界**：`new_channel_state()` 返回 builder 式状态，
  五个状态在 `main()` 里以闭包定义，`course`/`current_id` nonlocal 照旧共享——
  与现状写法同构，无重构成本论据。
- **手写版在重复造框架已有的东西**：显隐矩阵（available= lambda 五处）重造
  "指令集随状态并入"；Layer 0【当前状态】行重造 `<states>` 块的
  current_state 观测点。

## Design Index

- 迁移方案全文：本次无独立设计文档，方案见 plan（对话内）；机制细节回写
  `outline-five-state-course/design/SWITCH_STATE_AND_WRITE.md` 第四节。
- Key discussion records: `discuss/`

## Key Decisions

- **接受框架内建 switch_state 契约，不换名包装**（人拍板）：内建命令返回固定
  文案（非纪律全文）、同名切换 no-op（"already running"）、内建同名不可覆盖
  （runtime 命令合并内建优先，py_channel.py:766-771）。丢掉手写版两个语义
  ——"Observe 返回纪律全文钉状态"与"重切同名重新钉纪律（排练探针）"。
  兼代机制：纪律 md 改由激活状态的 context_messages **每轮常驻注入**（只在
  激活时合并，py_channel.py:715-716），比一次性返回更持久；`<states>` 块
  常驻显示状态清单 + 当前状态名。
  **拒绝**：换名包装命令（enter_state 之类）——内建 switch_state 藏不掉，
  两个切换命令并存必混淆，六个状态 md 出口表全要改名。
- **命令归属下放状态，main_state 业务命令归零**：load_course 挂
  default+authoring 两态（同函数二次注册）、unload 挂 default、
  create/write/edit 挂 authoring、next/jump 挂 narrating（available=多章
  条件保留）。CTML 路径不变（状态命令并入 channel 自身命令表，无状态前缀，
  py_channel.py:780-783）→ states/*.md 出口表 `switch_state(...)` 调用形态
  零改动。
- **context 归属**：main context = 课程列表 +【当前课程】观测行（全状态
  可见）；各状态 context = 纪律 md（现读不缓存，热生效保留）+ 剧情投影
  （authoring 原文视图 / narrating+following 概况+详文 / discussing 概况）。
  原 Layer 0【当前状态】行删除——由框架 `<states>` 块承担。
- **stop_current_state 靠纪律封印**：内建命令在非 default 态可见且不可隐藏，
  行为是清空状态为 None（非回 default）——脱离五态模型。states/README 与
  纪律 md 明令"回默认态用 switch_state(default)，不要调 stop_current_state"。
- **default 态 = 框架 default state**（is_default=True）：runtime 启动自动
  切入（py_channel.py:868-882），"启动即默认态"语义免费保持；default 态下
  stop_current_state 自动隐藏（框架 available 条件）。

## Progress（2026-07-16 快照）

已落地（待提交）：

1. **main.py 迁移完成**：新工厂 `build_moshi_channel(storage, available, states,
   window) -> Channel`（main() 变薄壳）；手写 `switch_state`/`current_state`/
   显隐 lambda 矩阵全删；五状态 `new_channel_state()` 闭包定义 +
   `channel.with_state(default_state, is_default=True)` 注册；命令按归属下放
   （load 双注册 default+authoring、create/write/edit 挂 authoring、next/jump
   挂 narrating 带多章 available）；context 分形（main = 课程列表+【当前课程】行；
   各状态 = 纪律 md 现读 + 投影：authoring 原文视图 / narrating+following
   概况+详文 / discussing 详文退场）；browse 子 channel `import_channels`
   与 with_state 并存不动。
2. **tests/test_state_machine.py 新建（12 用例全过）**：真链路 harness
   （build_moshi_channel + new_ctml_shell + CTML 驱动内建 switch_state，
   从 ChannelMeta 读回 current_state/commands/context）。覆盖：启动即 default、
   default 命令集（stop_current_state 被框架隐藏）、切态命令并入/移出、
   多章条件显隐、context 按状态分形、同名 no-op、未知状态报错、切态不丢剧情槽。
3. **states/ 同步**：narrating/following/discussing 出口表加 stop_current_state
   封印条；README 补"`<states>` 块常驻显示状态清单+当前状态、纪律每轮常驻注入"。
4. **文档回写**：outline-five-state-course FEATURE.md 记录选型推翻（Key
   Decisions + Progress 7.5）；SWITCH_STATE_AND_WRITE.md 第四节选型结论重写，
   原手写实现小节标注考古。
5. **全量测试**：`.venv/bin/python -m pytest tests/` 82 passed（browse/rail/
   dock/toolbox/course_write/state_machine）。

未动：真 app 端到端（`moss apps test ui/moshi`）待 ghost 环境验证。

## Implementation Notes

- 框架事实核查记录（moshi venv 与根 venv 的 ghoshell_moss 逐字节一致）：
  内建命令注册 py_channel.py:528-535；同名切换 no-op :558-559；命令合并
  顺序（内建 > main > modules > state）:766-784；context 合并顺序
  （main → modules → current_state）:707-724；`<states>` 块渲染
  ctml/v1_0/prompts.py:171-186。
- 现成范例：reflex `moss_in_reflex.py:308-341`（with_state + 自定义命令内调
  runtime）、`viewkit/runtime/event_generator.py:86-94`（builder 式 state +
  add_command）。
- **test_course_write.py 由并行 storage feature 重建**：outline feature
  第 7/8 项声称的 16+16 用例在 merge commit a1d06cb 中无测试文件；
  `CourseResourceStorage 做实`（commit e2f3ae1）已带回 tests/test_course_write.py
  （285 行，真链路 LocalStorage over tmp_path）。本 feature 不再重复重建，
  只核实其与迁移后 main.py 并存全绿（82 passed）。
- **Storage 契约半成品已落地（原共存风险消除）**：session 立项时工作区有另一
  feature 的未提交改动（course_storage.py 改 Storage 签名、`_assets_dir` 残留、
  main.py 回退分支注释）；该 feature 已合并（commit e2f3ae1，
  `framework.resources.course.CourseResourceStorage` 干净无 `_assets_dir` 残留）。
  故原计划的 `make_course_storage` fixture 垫片**不需要**——测试直接
  `CourseResourceStorage(LocalStorage(dir))` 构造；提交也无需 add -p 摘 hunk
  （course_storage.py 已不在本次 diff）。