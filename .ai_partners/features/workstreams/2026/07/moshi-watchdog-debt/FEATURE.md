---
created: 2026-07-19
depends:
- moshi-flow-optimization
- moshi-stateful-channel
description: 复盘 moshi 看门狗机制的引入动机、解决的问题、以及它引入的新 bug——_startup_id 守卫用"第几代 channel"去区分重建自动入场 vs 运行期显式切回 default，导致重建后的 channel 永远清不掉课。最终决定回退整个看门狗机制，恢复单次 provide_channel + wait_closed。
milestone: null
priority: P1
status: completed
status_note: 已回退看门狗（删除 MoshiRuntimeState、_startup_id、watchdog loop），恢复闭包变量 + 单次 provide_channel + 无条件清课 _default_startup；69 测试全过
title: moshi 看门狗设计债——回退到单次 provide_channel
updated: '2026-07-19'
---

# moshi 看门狗设计债

> Use `moss features set-status moshi-watchdog-debt <status> -m "note"` to update state.

## Motivation

commit `8159b48`（fix:moshi lose context，2026-07-17）引入看门狗循环解决了一个真实且严重的运行时问题，但该修复带进了一个新的正确性 bug：`_startup_id` 守卫在用一种不合逻辑的代理条件（"这是第几代 channel"）去判断"这次进 default 是不是重建后的自动入场"，导致任何经历过一次看门狗重建的 channel 永远无法在运行期清课——`switch_state("default")` 从 authoring 退出后课程仍然挂在剧情槽，"硬地面态绝不挂课"不变量被静默违反，且注入给 AI 的 `default.md` 纪律文本与注入给 AI 的 `<moshi_courses>` context 块自相矛盾。

本 feature 记录三段因果链：原始问题 → 看门狗的解决 → 看门狗引入的新问题。最终决定**回退整个看门狗机制**（而非在 watch6dog 上打补丁），原因见 Key Decision 1。

## 一、原始问题：moshi channel context 静默消失

### 症状

`moss apps list` 显示 `ui/moshi` 为 `[RUNNING]`，但 Ghost/Dynamic 的输出中 `<channel name="apps.ui_moshi">` 整块缺失——moshi 的 context（课程列表、当前课程、状态纪律）对 AI 不可达。

更精确地说：Shell 的 ChannelTree 中 `ui_moshi` 项存在且标记为在线（`_list_zenoh_connections` 能找到 queryable），但 host 侧 `ChannelProxy` 无法拉取 channel meta——Zenoh 数据面已死，控制面空壳还在。

### 根因链（参见 debug-session-2026-07-17.md）

```
Zenoh duplex 连接反复 abort/重连 → 应用层 _consume_proxy_event_loop
三种 break 路径任一触发即静默退出 → provider 线程死亡 → channel 不可达
```

具体三条死亡路径（均在 `provider.py:418`）：

1. **`asyncio.CancelledError`** → `break`
2. **`ConnectionClosedError`**（Zenoh 传输层报错）→ 无 `except` → 穿透到最外层
3. **event is None**（queryable 被远端关闭）→ 静默 `break`

关键放大因素：Ghost attention abort（ESC 打断）→ `ChannelImportlib.clear` 全部 channel runtime → 触发 Zenoh 全量重连——每次 abort 都在制造 churn，moshi 作为 StatefulChannel（5 state + 子 channel + modules + context 磁盘 I/O）在重建竞赛中最脆弱。

### 框架层缺失

app 侧 `_consume_proxy_event_loop` 在以上三条路径中都没有"try to reconnect"逻辑——循环一死，app 进程虽然存活（RUNNING），但 Zenoh queryable 已注销，host 再也无法发现它。

## 二、看门狗解决的问题

commit `8159b48` 在 `main()` 中引入看门狗循环（`while matrix.is_running()`），替代原来的"单次 `provide_channel` + 死等 `wait_closed`"：

```python
# 旧（单次）：provider 死 = channel 永久消失
channel = build_moshi_channel(storage, available, states, window, _emit)
await matrix.provide_channel(channel)
await matrix.wait_closed()

# 新（看门狗）：provider 死 = 重建 channel + 重新 provide
while matrix.is_running():
    channel = build_moshi_channel(..., runtime_state=state)
    await matrix.provide_channel(channel)
    # …退出了 → 重新扫课、重建 channel、再次 provide
    await asyncio.sleep(2)
```

### 三个正确设计

| 设计 | 做了什么 | 为什么对 |
|---|---|---|
| **看门狗循环** | provider 死后自动重建 channel 并重新注册到 Zenoh | 把框架"provider 不可恢复"的局限兜在 app 层 |
| **MoshiRuntimeState 穿越重建** | 课程/章节/备课态从闭包局部变量提升为 dataclass 实例，跨 `build_moshi_channel` 调用共享 | 看门狗重建不丢剧情槽——切回 default 再切回 authoring，课程还在 |
| **重建时重扫课程列表** | `new_available = await _scan_from_storage(storage)` + 合并旧字典中未被 `create_course` 更新的条目 | 关闭期间新建/删除的课能被发现 |

### 必须保留的语义：重建后不丢课

看门狗重建 channel 时，框架会**自动切入 default 态**（`py_channel.py:879-882`：`await self.switch_state(default)`）。如果 `_default_startup` 照常清课，则每次 Zenoh churn 都会导致正在进行的课堂被意外卸载——这正是需要"跳过清课"守卫的场景。

## 三、看门狗引入的新问题

### 3.1 `_startup_id` 守卫：代理条件不合逻辑

```python
# main.py:253-254
state._startup_id += 1
_startup_id = state._startup_id   # 闭包捕获，此 channel 代数终生不变

# main.py:516-518
if _startup_id > 1:
    # 看门狗重建的 channel：保留课程状态
    return
```

`_default_startup` 钩子有两种触发场景，`_startup_id` 无法区分：

| 触发场景 | `_startup_id` | 期望行为 | 实际行为 |
|---|---|---|---|
| 首代 channel 启动框架自动切入 default | 1 | 清课（course=None 为空操作） | ✅ 正常清课 |
| 首代 channel 运行期 `switch_state("default")` 退出备课 | 1 | **清课** | ✅ 正常清课 |
| 重建代 channel 启动框架自动切入 default | ≥2 | **跳过清课**（保留穿越的课程） | ✅ 跳过清课 |
| 重建代 channel 运行期 `switch_state("default")` 退出备课 | ≥2 | **清课**（硬地面不变量） | ❌ 也跳过了 |

第 4 行是本 bug 的核心。`_startup_id` 标记的是"这是第几代 channel"，但守卫需要回答的问题却是"这次进 default 是框架自动入场，还是 AI 显式切换"——两个问题完全不同，用代数去代理只是碰巧在第 1/3 行对了。

### 3.2 为什么实际运行中几乎必定触发

看门狗 docstring 自己写着 Zenoh churn 在启动期就频繁发生："甚至启动时首次 rebuild 都在制造 churn"。这意味着实际运行中 channel 大概率是 `_startup_id ≥ 2` 的重建代。

一旦经历过任何一次重建——哪怕只是启动期的瞬时 churn——此后该 session 内**所有** `switch_state("default")` 都无法清课。default 态的"硬地面"不变量从代码保证退化为"首代 channel 才成立"——而首代 channel 在真实运行中几乎不存在。

### 3.3 下游污染

1. **AI 上下文自相矛盾**：`default.md:11-12` 注入给 AI 的文本是"这里绝不挂着课……这是代码保证的不变量"，同时 `<moshi_courses>` 块里显示 `桃花源记（1章）◀ 当前`——AI 收到两份互相打架的信息，纪律文本与观测数据冲突。
2. **没有逃生舱**：`unload_course` 命令在设计阶段就被删除了（moshi-flow-optimization Key Decision 3："自动卸载后无可达用例"），AI 无法手动修正这个状态不一致。
3. **状态污染累积**：每次从 authoring → default 再切回 authoring，课程挂在 default 一次——多轮交互中 `moshi_courses` context 在"有/无课程"之间不一致地摆动。

## Key Decisions

### 1. 回退整个看门狗机制，不做打补丁式修复（人拍板，2026-07-19）

一次性豁免闩方案（FEATURE.md 初稿中的方案）能区分"自动入场 vs 显式切换"，
但经过讨论后选择更彻底的方案：**直接删除看门狗，回归 `provide_channel` + `wait_closed`**。

**选择回退而非打补丁的理由**：

1. **看门狗是为 Zenoh churn 兜底的二级机制**：provider 死后它重建 channel，但
   这个重建又引入自己的正确性 bug（`_startup_id` 守卫）+ 样板代码（dataclass 包装、
   `_startup_id` 自增、`available` 合并逻辑）——用一个复杂机制去兜另一个机制的问题，
   不如直接修根因。
2. **根因在框架侧 Zenoh 断连恢复**，不在 moshi app 层。moshi 不应该承担
   "框架 provider 不可恢复"的补偿逻辑——那属于框架的职责范围。app 层维持简单模型
   （单次 provide + 死等），让框架层去解决断连恢复问题。
3. **回退后代码净减 55 行**：`MoshiRuntimeState`（18 行）、看门狗循环（35 行）、
   `_startup_id` 守卫（5 行）、docstring 噪声等，同时消除了 `state.xxx` 一层间接引用。
4. **`_default_startup` 恢复无条件清课**："硬地面态绝不挂课"重新成为代码保证的
   不变量——与 `moshi-flow-optimization` Key Decision 3 的设计一致，不再有
   "首代 channel 才成立"的例外。

**被拒方案**：一次性豁免闩（打补丁）。在同一个机制层级内解决问题是更优雅的做法，
但前提是这个机制本身应该存在——评估后认为看门狗不应该在 moshi 层存在。

### 2. 原始问题的后续出路

回退看门狗不意味着无视原始问题（Zenoh 断连后 context 消失）。debug session 分析
指出的框架层缺口（`_consume_proxy_event_loop` 三条死亡路径无恢复逻辑）仍然是
真实存在的 bug，改正方向应是框架层修 DuplexChannel 的断连恢复，而非每个 app
各自写看门狗。

### 3. `stop_current_state` 不修复，纪律封印继续维持

框架内建 `stop_current_state` 在非 default 态可见且行为是清空状态为 None（不进入 default），仍然不触发 `_default_startup`。走这条路退出备课同样不清课。但修复范围保持在 moshi 纪律教 AI `switch_state(default)` 这一条主路径——`stop_current_state` 的坑由 `states/README.md` 和各状态纪律 md 中的封印条款覆盖，不在此 feature 范围。

## Design Index

- 调试记录：`moshi-flow-optimization/debug-session-2026-07-17.md`（看门狗引入前的原始问题完整记录）
- 看门狗引入 commit：`8159b48 fix:moshi lose context`
- 前序 feature（不变量沉代码）：`moshi-flow-optimization` Key Decision 3
- 前序 feature（状态机迁移）：`moshi-stateful-channel`

## Progress（2026-07-19）

- [x] **看门狗回退**：删除 `MoshiRuntimeState`、`_startup_id`、watchdog loop；`main()` 恢复单次 `provide_channel` + `wait_closed`；剧情槽恢复为闭包变量
- [x] `_default_startup` 恢复无条件清课（"硬地面态"不变量回归代码保证）
- [x] `build_moshi_channel` 签名恢复（删除 `runtime_state` 参数，测试兼容）
- [x] 全量测试通过（69 passed）

## Implementation Notes

- 改动局限在 `apps/ui/moshi/main.py`：净删 55 行，从 623 行降到 568 行
- `build_moshi_channel` 签名回退后测试无感知——`test_state_machine.py` 所有调用本就不传 `runtime_state`
- `from dataclasses import dataclass, field` import 一并删除
- 原 debug session 文件 `moshi-flow-optimization/debug-session-2026-07-17.md` 保留不动，作为原始问题的考古记录
