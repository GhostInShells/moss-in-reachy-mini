# Moshi Channel 断连调试记录（2026-07-17）

## 原始问题

`moss_dynamic` 输出中 `ui/moshi` app 显示 `[RUNNING]`，但没有 `<channel name="apps.ui_moshi">` 块——上下文（context/interface/description）不可达。

## 根因分析

### 表面链路

1. attention abort（ESC 打断）→ `GhostRuntime` 清空 shell → `ChannelImportlib` clear **全部** channel runtime
2. ChannelTree 重建时，各 duplex channel 通过 Zenoh 重连
3. moshi 的 Zenoh duplex 连接在多次 abort 后永久断开，无法恢复
4. app 进程存活（显示 RUNNING），但 Zenoh queryable 已死，host 侧无法发现

### 关键 debug.log 时间线

| 时间 | 事件 |
|---|---|
| 17:11:32 | 第 1 次 abort → tree 重建 → moshi 重连成功 |
| 17:12:24 | `Channel proxy ui_moshi connection status cleared` (proxy.py:361) |
| 17:12:23-24 | app 侧 `_consume_proxy_event_loop` 检测到 `not is_connected()` → `_clear_connection_status()` → `_root_runtime.clear()` → "Channel `moshi` cleared" |
| 17:12:42 | 第 2 次 abort → `clear channel runtime ui_moshi` → host 侧 proxy 销毁 |
| 17:15:05~30 | ChannelTree refresh —— `apps.ui_moshi` 已不在树中 |
| 17:16:00 | `moss_dynamic` 快照 —— moshi channel 缺席 |

### Framework 层根因

**app 侧（provider.py:418）`_consume_proxy_event_loop`**：缺少 `except Exception` 处理器，任何意外异常都会导致循环静默退出。

```python
while not self._stopping_event.is_set():
    try:
        # ... 所有逻辑 ...
    except asyncio.CancelledError:
        break                        # ← 只处理取消
    except ConnectionNotAvailable:
        continue                     # ← 只处理连接不可用
    # ❌ 无 except Exception —— 任何意外异常 → 循环死亡
```

**断连触发点**（provider.py:422-424）：
```python
if not self._connection.is_connected():
    await self._clear_connection_status()  # → _clear_running_status() → _root_runtime.clear()
```

**host 侧 proxy 销毁**：`DuplexChannelRuntime.on_close()` → `_clear_own()` 有守卫 `if not is_connected(): return`，连接已死时静默跳过，不通知 app。

### StatefulChannel vs 简单 PyChannel

| 操作 | PyChannel（genkits_image） | StatefulChannel（moshi） |
|---|---|---|
| `_root_runtime.clear()` | 清 1 个 channel | 清 5 state + 1 子 channel + modules |
| `_get_context_messages()` | 1 个 context 函数 | `asyncio.gather()` 3+ 函数 |
| context 内部 | 纯内存 | `storage.get()` 磁盘 I/O（`0392fdc` 引入） |

**`0392fdc`（fix:moshi edit and authring）的 I/O 影响**：把 `_overview()` 和 `_detail()` 从同步内存读改为 `await storage.get()` 磁盘读。虽然 `asyncio.gather(return_exceptions=True)` 会吞掉普通异常，但 `CancelledError` 会穿透到 `_generate_own_metas()` → `_handle_sync_channel_meta()` → `_handle_default_single_event()` 重抛 → 打到 consume loop → 循环死亡。

**但实际日志中未见 I/O 异常**——根因是 Zenoh 传输层断连后无法恢复，不是存储层问题。

### 异常传播链路

```
storage.get() 异常
  → _overview() / _detail()        [无 try/except]
  → _authoring_ctx()               [无 try/except]
  → _get_context_messages()        [asyncio.gather(return_exceptions=True) → 吞为 logger.error]
  → _generate_own_metas()          [except Exception → available=False, 不崩]
  → _handle_sync_channel_meta()    [except CancelledError → pass]
  → _handle_default_single_event() [except Exception → logger.exception + raise e ← 重抛!]
  → _consume_proxy_event_loop()    [无 except Exception → 循环静默退出]
```

## 已实施的修复

### context 函数 try/except 防御（main.py）

```python
# _read_state: 读盘失败 → 返回 "" + 打堆栈
def _read_state(name: str) -> str:
    try:
        if not states.exists(f"{name}.md"):
            return ""
        return states.get(f"{name}.md").decode("utf-8")
    except Exception:
        _log.exception("读取状态纪律 %s.md 失败", name)
        return ""

# _detail: 读盘失败 → 返回失败消息 + 打堆栈（不回退内存缓存）
async def _detail() -> Message | None:
    ...
    if chap.path:
        try:
            item = await storage.get(chap.path)
            ...
        except Exception:
            _log.exception("_detail 读盘失败")
            return Message.new("moshi_chapter").with_content(
                f"...\n（磁盘读取失败，请检查 storage 状态）"
            )
```

### 用户自行修改的数据模型简化

- `Course.title` → `Course.name`（name 即目录名，也是展示名）
- `CourseMeta.title` → `CourseMeta.description`（新增可选字段）
- `_overview()` 去 I/O：同步读 `course.name` + `course.knowledge`
- `_course_name()`：直接返回 `course.name`，不再反向查 `available` 字典

## 当前状态

- 69 个测试全部通过
- 最新 session（19:02-19:07）中 moshi channel 正常加载、meta sync 成功
- 19:07:19 attention abort 后 session 全停（非 moshi 单独问题）
- 用户反馈重启后 moshi 仍不出现于 moss_dynamic —— 待继续排查

## 修复方向（按优先级）

### 一级（moshi app 仓内）

1. **main() 加 channel 看门狗**：provider 死亡后自动重建 channel ✅ **已完成（2026-07-17）**
2. context 函数 try/except 已做（本次对话完成）
3. ~~context 去 I/O~~（用户已自行完成——`_overview()` 改回同步内存读）

### 二级（需提 PR 到 ghoshell_moss）

4. `_consume_proxy_event_loop` 补 `except Exception` 防静默退出
5. `_handle_default_single_event` 的 `raise e` 改为不重抛
6. `_generate_own_metas` 异常分支补日志

---

## 续查（19:16，复盘 19:02/19:06 两个 session）

### 复现确认：19:02 session 中 moshi 再次从 moss_dynamic 消失

host 侧 `refresh duplex channel ui_moshi context meta done`（proxy.py:151）
最后一次出现在 **19:03:12**；之后 19:05:03、19:05:36 的刷新周期里
audio_player/reminder/email/genkits_image/reflex 全部在场，**唯独 ui_moshi 缺席**。
moss_dynamic 以 `available_only=True` 过滤（ctml_shell.py:179 `dynamic_messages`），
meta 不可用 → 整个 channel 块被滤掉 → RUNNING 但 context 不可见。

19:06 session 中 moshi 正常（19:07:00/02/07/09 四次 meta sync，19:07:03
switch_state 成功执行），直到 19:07:19 attention abort 全停。

### 新根因：ghost 伪造 `<result>` token = 自触发 mini-abort

本次断连的触发源**不是 ESC**，而是 ghost 模型在输出流里抢答命令结果：

| 时间 | 伪造 token | 后果 |
|---|---|---|
| 19:03:19 | `<result command="apps.ui_moshi:switch_state:0">` | InterpretError → cancel 在飞命令 |
| 19:04:15 | `<result command="apps.ui_moshi:load_course:3">` | 同上，load_course 被 cancel |
| 19:04:29 | `<result>` | 同上 |
| 19:07:03 | `<result command="apps.ui_moshi:switch_state:5">` | session 2，未致死 |

来源：CTML 系统提示词 v1_0_0.zh.md:135 明文教了
`<result command="channel.path:command:cid">...</result>` 格式，历史消息中
也以此形式注入命令结果——模型学舌。每次伪造 → parser InterpretError →
interpreter `capture command err CANCELLED` 取消全部在飞命令 →
`interpret error during stream execute`（ghost_runtime.py:519）→ 走与 ESC abort
相同的 channel runtime 全清+重建链路。19:03:19/19:04:15/19:04:29 连续三次
mini-abort，moshi duplex 在反复 clear/rebuild 中永久断开——与 17:11→17:12
"多次 abort 后永久断开"同一机制，只是 abort 由模型自己触发。

### 修正原文一处结论：consume loop 不是"无 except Exception"

wheel（0.1.0b0，未更新）的 `_consume_proxy_event_loop`（duplex/provider.py:418-500）
**有** `except Exception`（logger.exception + ProviderErrorEvent）。真正的永久死亡
路径是三个 `break`，break 后 provider 不再重建：

- `except asyncio.CancelledError: break`（有 WARNING）
- `except ConnectionClosedError: break`（有 WARNING）
- `if event is None: break`（**完全静默**）

一级修复"main() 加 channel 看门狗"依然成立，可监听 `provider.on_error` +
循环退出信号触发重建。

### cf39864 新回归：`_default_startup` 每次重建都清课

`unload_course` 命令改成 default 态 startup 钩子（main.py:452）后：
`StatefulChannelRuntime.on_startup` → `switch_state(default)` →
`default_state.on_startup()` → `_default_startup` 清空 course/current_id。
而 channel runtime **每次 clear/rebuild 都重走 on_startup**（每次 abort、每次
连接闪断——19:06:46 app 日志显示启动时即有一次 clear/rebuild）。

cf39864 之前 course 是闭包变量、可穿越 rebuild 存活；现在任何一次打断后
课程槽都被清空——即使 channel 块回来了，context 也退化为"（未加载课程）"+
default 态。表演中 ESC 打断很常见，每次打断丢课是明确行为退化。

修法：区分"显式 switch 回 default"（应清课）与"runtime 重建后的首次
startup"（应保留），如首次 startup 跳过标志，或把"default 不挂课"挪到
switch_state 显式切换路径上做。

### 次要观察

- bringup 空窗：channel start 到第一次 meta sync，session 1 为 23s
  （19:02:49→19:03:12）、session 2 为 17s（19:06:43→19:07:00）；此窗口内
  ghost 的 moss_dynamic 无 moshi 块。
- 伪造 `<result>` 的缓解方向：① 框架层 parser 对 `<result>` token 宽容处理
  （丢弃告警而非 InterpretError 全体 cancel）；② 提示词层显式禁止模型输出
  `<result>`（结果由系统注入，不许预测）。

---

## 一级修复落实：channel 看门狗（2026-07-17）

### 变更概要

`main.py` 三处改动：

1. **`MoshiRuntimeState` dataclass**——课程/章节/备课态/可用课程列表从闭包变量
   提升为 dataclass 字段，穿越 channel 重建存活。附加 `_startup_id` 计数器供
   `_default_startup` 区分首 channel 与看门狗重建。

2. **`main()` 看门狗循环**——原 `provide_channel` + `wait_closed` 的两步串行
   替换为 `while matrix.is_running()` 循环：provider 死亡（provide_channel
   返回）→ 重新扫描课程列表 → `build_moshi_channel(runtime_state=state)` →
   再次 `provide_channel`。冷却 2s 防紧循环。

3. **`_default_startup` 按 `_startup_id` 守卫**——`_startup_id == 1`（首
   channel/测试单实例）：清课正常执行（显式切回 default 仍清课）；`_startup_id > 1`
   （看门狗重建）：跳过清课，保留课程——课程/章节穿越 rebuild 存活。

### 测试

69 个测试全部通过（`uv run pytest tests/ -v`）。
