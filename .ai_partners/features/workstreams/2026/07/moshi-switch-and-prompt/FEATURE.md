---
created: 2026-07-19
depends:
- moshi-flow-optimization
- outline-five-state-course
description: 优化 moshi 状态切换机制与提示词行为时机——M3+提示词层已实施，架构层 A2/A3 待定
milestone: null
priority: P1
status: in-progress
status_note: |-
  [2026-07-21 已实施]
  M3: pin signal 机制废除 → moshi 内建 edit_file，走正常 CTML 命令路径（同轮同 Shell 不打断）
  M2: 五个状态 md 统一封印 stop_current_state
  P1-P4: 提示词层全部修复（出口表、说≠做、分步等待、create_course 仅 authoring）
  Editor channel 从 show_moshi mode 移除（代码保留，其他 mode 可复用）
  _course_file 路径改用 storage._root（与 CourseResourceStorage 内部同模式）
  [2026-07-22 已实施]
  M1: switch_state Observe — materialize monkey-patch _always_observe=True，6 行零 import
  M4: 全局铁律注入 — 系统标签禁令 + 错误响应 + 状态真实性，_discipline 统一 prepend
  authoring.md 核心铁律 +1（加载确认）
  M5: AI 幻觉 <result> 标签实录分析（不加载幻想+讲课切换错误.md）
  [远期] 框架 disabled_commands 配置
title: moshi 状态切换与提示词优化
updated: '2026-07-22'
---

# moshi 状态切换与提示词优化

> Use `moss features set-status moshi-switch-and-prompt <status> -m "note"` to update state.

## Motivation

`moshi-flow-optimization` 和 `outline-five-state-course` 两轮落地后，实机使用暴露出机制层和提示词层的一组问题。按性质分三层：**机制层**（代码保证的不变量被绕过）、**提示词层**（AI 不知道什么时候该做什么）、**架构层**（状态/命令的设计边界需要重新审视）。

## 问题总览（机制 3 + 提示词 4 + 架构 3 + 实录 2）

### 机制层

#### M1. switch_state 不触发 Observe —— AI 切态后可能停住 ✅

**症状**："一起备课，李白的静夜思" → AI 只调了 `<switch_state name="authoring"/>` 就停了，需要用户再推。

**根因**：框架内建的 `switch_state` 返回普通 `str`，不创建 `CommandTaskResult(observe=True)`。完整链路：

```
switch_state("authoring") → return "started current state `authoring`"  (py_channel.py:570)
  → CommandTaskResult 包装时 observe=False  (command.py:1563)
  → Interpretation.on_done_task: result.observe is False  (interpreter.py:219)
  → interpretation.observe 保持 False
  → Ghost: action.outcome(messages, observe=False)  (ghost_runtime.py:400)
  → Attention.outcome: observe=False, 不调用 self.observe('')  (base_attention.py:136)
  → Attention loop: get_observe_messages() is None → break  (base_attention.py:710)
  → AI 停止
```

**何时不出问题**：switch_state 后紧跟 create_course/load_course（它们返回 Observe 充当桥接），或切态后等用户下一句话。94 次调用统计无故障。

**何时出问题**：switch_state 是当轮唯一/最后一个命令，且用户已给全信息（课名等），AI 应该继续但停了。

**方案（已实施，2026-07-22）**：Materialize monkey-patch——框架 `PyCommand` 不支持 app 层覆盖
（`_own_commands` 和 `get_own_command` 双重硬编码），故在 `channel.materialize` 创建 runtime 后
将 `_switch_state_command._always_observe` 置为 `True`。多 Observe 同轮由框架 `on_done_task`
自动累积合并（`self.observe` 或运算 + `self.messages.extend`），不产生多余轮次。改动量 6 行，零 import。

**返回内容**：切态后 AI 看到 `"started current state 'authoring'"` / `"authoring is stopped. started
current state 'narrating'"` / `"authoring is already running"`——是状态的系统确认，非 AI 幻觉。

#### M2. stop_current_state 绕过 _default_startup

**症状**：AI 用 `stop_current_state` 退出 → 状态变 None（不进 default）→ `_default_startup` 不触发 → 课程未卸载。

**根因**：`stop_current_state` 是 `switch_state` 的内部实现原语，只做"脱旧态"不做"穿新态"。框架将其暴露为独立命令，moshi 无法删除或覆盖。

**框架硬编码分析**（`py_channel.py`）：

`stop_current_state` 在命令表中注入时使用直接覆盖（`=`）：
```python
commands[self._stop_current_command.name()] = self._stop_current_command
```

命令查找时框架命令短路优先：
```python
def _get_own_command(self, name):
    if name == self._stop_current_command.name():   # ← 最先检查
        return self._stop_current_command
    ...
    command = self._main_state.get_own_command(name) # ← app 命令在最后
```

唯一控制点是 `available` lambda（非 default 态显示），不能改成永远 False。

**封印覆盖现状**：

| 状态 md | 封印 |
|---------|:---:|
| narrating.md:43 | ✅ |
| following.md:34 | ✅ |
| discussing.md:23 | ✅ |
| **authoring.md** | ✅（2026-07-21 补） |
| **default.md** | ✅（2026-07-21 补） |

**实录**：`moshi-flow-optimization/切换课程没加载.md` Turn 17

**方案（已确认）**：三层防线——
1. **纪律封印**（本次）：五个 md 统一在第一段纪律写"绝对不要用 stop_current_state，切状态只用 switch_state(name)"
2. **context 守卫**（本次）：context_messages 检测到 state=None 时注入紧急指令
3. **框架改动**（远期）：给 PyChannelRuntime 加 disabled_commands 配置

#### M3. 自动命令信号产生独立 shell Observe —— 时序不可控

**症状**：`create_course` / `load_course` / authoring 进出内部发出的 `pin_dir`/`unpin` 命令信号在独立 shell 编译执行，其 Observe 到达 Ghost 的时机与主 shell 不同步，且会**中断主 shell**。

**根因（2026-07-21 深挖，已定位到框架机制）**：

pin/unpin 是**跨进程操作**。moshi 是独立 App 进程，editor channel 在 host 进程——moshi 要操作 editor 的 pinned 注册表，只能通过 Matrix 总线，即 CTML。对比 `load_course`：它操作 moshi 自己的内存（`course` 闭包变量），是同进程同步赋值，所以能自动、无副作用。**不是"不能自动 pin"，而是 pin 的通讯路径被迫跨进程。**

跨进程 CTML 走的是 `emit_signal → new_command_signal → CommandNucleus → Impulse → challenge 当前 Attention`：

```
_pin_course() → emit_signal('<editor:pin_dir .../>')
  → CommandSignalMeta(logos=CTML, messages=[])   ← 只有 logos，无 messages
  → CommandNucleus.add_signal → Impulse(logos=CTML, effort='none', mode=default)
  → mindflow.challenge(impulse) → 抢占成功 → 创建新 Attention
    → 新 Moment / 新 Articulator / 新 Action / 新 Shell / 新 Interpreter
    → 独立 shell 执行 pin_dir → 独立 Observe
```

**为什么必然独立 shell**：一个 Attention 周期 = 一个 shell session（Articulator 产 logos → Action 的 interpreter 消费，共享同一个 AttentionContext 的 logos_queue）。一个周期只有一个 logos 入口、一个执行出口，没有旁路能把 CTML 注入正在运行的 Action。所以"新 Attention"必然携带"新 shell"。

**为什么会中断主 shell**：CommandNucleus 的抢占语义是"最新指令为准"（为定时器/传感器等**独立事件**设计）。但 pin 不是独立事件，是已有命令的同步副作用——它走这条管道属于**机制误配**。实录 `cancelled: 34` 即主 shell 正在执行的任务被 cancel 为 pin 让路。

**signal 机制下无法两全**（ChallengeMode 三模式，`mindflow.py:288-316`）：

| mode | 抢占成功 | 抢占失败 |
|------|---------|---------|
| default | 创建新 attention（执行 CTML ✅，打断 ❌） | suppress（信号丢失） |
| silent | buffer messages（不打断 ✅，但 logos 被丢弃 ❌ 不执行） | suppress |
| notify | 创建新 attention | buffer messages（logos 丢弃） |

任何 buffer 路径只承载 `impulse.messages`，`logos` 被有意丢弃（安全边界：可执行代码不能跨 attention 注入）。pin 信号只有 logos 没有 messages，所以 **silent 模式下等价于"不打断但也不执行"**——signal 机制根治不了 M3。

**根治方向（见架构层 A3）**：pin 不该走 CTML/signal。让 editor 能力下沉为 IoC provider（参照记忆模块），moshi 与 editor channel 共享同一个 singleton 实例，moshi 直接同步调 `provider.pin_dir()`——同进程、无 Shell、无 Observe、无抢占。

**实录**：岳阳楼记备课（07-19 11:03），pin_dir 独立 shell（`compiled commands: 1`），主 shell 被 interrupted（`cancelled: 34`）。

**方案（已实施，2026-07-21）**：不走 A3 provider-container 重构，改为更轻量的方案——moshi 内建 edit_file 命令。

- 废除 pin/unpin signal 机制：`_pin_course`/`_unpin_course`/`emit_signal`/`_authoring_startup`/`_authoring_close` 全删
- edit_file 挂 authoring_state：走正常 CTML 命令路径（Host→Zenoh→Moshi 标准 proxy），同轮同 Shell、不打断
- 安全边界：`storage._root / course.name / name`，relative_to 防越界——等价于原 pin 模型但同步执行
- SEARCH/REPLACE 解析 + 错误处理复用 `framework.channels.text_edit`（零改动）
- 写后自动 `storage.scan()` + 重载 course 闭包，下一轮 context 即最新
- Editor channel 从 show_moshi mode 移除（代码保留，其他 mode 可复用）
- A3（editor provider 重构）需重新评估：M3 已解决，重构动机从"根治 M3"变为"消除双实例 + 解锁 write-hook"

### 提示词层

#### P1. exit trigger 覆盖不全

**症状**：用户说"退出备课模式吧"，AI 找不到匹配出口，用了 stop_current_state。

**根因**：authoring.md 出口表缺"退出备课/暂停/收工"等触发词。

**方案（已实施，2026-07-21）**：authoring.md 出口表已加：「"离开 / 退出备课 / 暂停备课 / 先不备了 / 收工" → switch_state(default)」

#### P2. LLM "说=做"心智模型（脑补命令）

**症状**：AI 说"先加载桃花源记"但从未调用 load_course，凭训练数据讲课。

**实录**：`moshi-flow-optimization/切换课程没加载.md` Turn 19、Turn 21。

**方案（已实施，2026-07-21）**：authoring.md 核心铁律第 5 条已加「说≠做。自然语言不等于命令执行。必须显式输出命令标签 < > 才生效。」

#### P3. "命令即发即走"被误解为"发完继续说"

**症状**：AI 在一次生成中同时输出命令+大量文本，命令 Observe 返回时已"自我完结"。

**根因**：authoring.md "命令即发即走……发完就停，不需要等"被 AI 理解为"发完继续说"。

**方案（已实施，2026-07-21）**：authoring.md 写文件纪律已重写为分步等待条款：「每轮只发一个关键命令，发完立即停止，等系统返回结果后再下一轮。画布命令可以同轮，但不能在命令返回前评论结果。」

#### P4. create_course 在 default 态可见性矛盾

**症状**：default.md 纪律说"建课属备课态"，但 create_course 在 default 态命令表可见。AI 有时直接 create，有时先 switch。

**方案（已实施，2026-07-21）**：create_course 从 default_state 移除，仅挂 authoring_state。"备一下 X → switch → create"为唯一路径。

### 架构层

#### A1. discussing 状态保留意义

discussing 核心场景是"讲课中暂停、答问展开、防剧透"。它的唯一结构性价值是"课程已加载但详文不注入"（narrating 气闸靠纪律防剧透，discussing 靠结构看不到详文）。但削弱因素多：authoring 已明确不切 discussing、"拓展内容层"是设计意图但代码未实现、与气闸边界靠 AI 模糊判断。

**状态**：暂缓（本轮跳过深入讨论，优先 A2/A3）。

#### A2. load_course 可见性范围

load_course 当前只在 default + authoring 可见（`main.py:400-425`）。narrating/following 态"换课讲"须走"切 authoring → load → 切回"迂回路径，增加 brain fade 风险。

**时序陷阱（2026-07-21 深化）**：default.md 出口"开始讲 X → load_course(X) + switch_state(narrating)"依赖"先 load 后 switch"的隐式顺序。若 AI 先执行 switch_state(narrating)，此时 load_course 在 narrating 命令表中不存在——**切过去就回不来**，课程槽为空，AI 要么报错要么脑补硬讲（撞上 P2）。这三个陷阱（default 顺序依赖、narrating 换课迂回、authoring 退出 state=None）共因都是**命令可见性边界过严**，AI 走到"不对的状态"就回不来或要绕路。

**倾向方案**：load_course 扩展到所有课内态。技术零风险——load_course 只改闭包变量 + 刷新铭文，不依赖当前状态；pin/unpin 已有 `authoring_active` 守卫，非备课态不触发。改动极小（每态加一行 `xxx_state.command()(load_course)`）。"冲动换课"的顾虑归纪律管辖（narrating.md 加"仅用户明确要求换课时调用"），不用命令可见性强制。

**状态**：待讨论（倾向扩展，未拍板）。

#### A3. editor 能力下沉为 IoC provider（根治 M3 + 消除双实例）

**问题**：当前 editor 是 host 进程里的单体 channel（`build_editor_channel()` 每次调用产生新实例，各自持有独立的 pinned 注册表）。moshi 要用它只能跨进程走 CTML/signal——这是 M3 的机制根源。曾考虑"editor 能力封装成类，moshi 和 editor channel 各建一个实例"，但那样仍是**两个实例、两份 pinned 状态**，没有真正共享。

**参照样板：记忆模块（feat 已落地，2026-07-19）**。它就是"底层能力 + IoC provider + CTML channel"的四层范式：

```
memento/abc.py + fs_memento.py   纯能力，零 MOSS 依赖（不 import Channel/Matrix）
        ↓ wraps
LynnMemory                        业务逻辑层，纯 Python
        ↓ singleton
LynnMemoryProvider                Provider[LynnMemory]，singleton=True
        ↓ CommandUtil.get_contract(LynnMemory)
lynn_memento_channel.py           CTML 面（search/show/log），与 LynnGhost 共享同一 singleton
```

关键点：能力注册一次为 singleton，**channel 命令用 `CommandUtil.get_contract()` 取它，ghost 内部逻辑也直接调它——同一个实例**。channel 和非 channel 代码共享一份状态。

**editor 重构目标结构**：

```
src/framework/editor/
├── editor_capability.py    纯能力：pin 注册表 + read/write/edit/create + SEARCH/REPLACE 解析
├── editor_provider.py      Provider[EditorCapability]，singleton=True
└── editor_channel.py       build_editor_channel()，命令体走 get_contract(EditorCapability)
```

moshi 侧：`_authoring_startup` / `load_course` 里把 `emit_signal(<editor:pin_dir>)` 换成 `CommandUtil.get_contract(EditorCapability).pin_dir(...)`——同步、同进程、无 Shell、无 Observe、无抢占。moshi 还可注册自己的 `edit_file`（复用同一能力），在写后自动 rescan 课程/刷新铭文——这是通用 editor channel 做不到的领域逻辑。独立 editor channel 保留，供非 moshi 场景（改配置、写脚本等）使用，pin 作为安全边界仍有意义。

**收益**：M3 根治（pin 不再跨进程）+ 消除双实例（共享 singleton pinned 注册表）+ 解锁 write-hook + editor channel 可复用。

**状态**：待讨论（方向已明确，待出详细设计 + 确认 EditorCapability 在 moshi app venv 的 import 路径可行性）。

### 实录驱动（2026-07-22 新增）

#### M4. AI 幻觉 `<result>` 系统标签 —— shell 炸、命令被取消

**实录**：`不加载幻想+讲课切换错误.md` Turn 2。

**症状**：AI 输出 `<switch_state name="authoring"/>` 后紧跟自己编造 `<result command="...">switched to authoring</result>`，随后又输出 `load_course` + 又一条编造的 `<result>`。CTML 解释器解析 `<result>` 标签 → `INTERPRET_ERROR: command 'result' from channel '' not found` → shell 炸，`compiled: 1`（只有 switch_state 被编译），`cancelled: 2`——load_course 未执行。

**根因**：AI 在之前的 turn 里见过系统生成 `<result>` 标签做命令结果展示，学会了模仿。任何状态 md 中都没有禁止输出系统标签的条款。

**三层防线（已实施，2026-07-22）**：

1. **全局铁律注入**：新增 `_SHARED_DISCIPLINE` 常量，在 `_discipline()` 中统一 prepend 到所有状态 md 前：
   - 铁律 1：禁止输出 `<result>`、`<observe>`、`<command-result>` 等系统标签
   - 铁律 2：看到 Error / INTERPRET_ERROR / FAILED 必须停下来报告，不能装作没事
   - 铁律 3：状态看系统确认（Observe 消息），不看自己的输出 declared
2. **authoring.md 核心铁律 +1**：第 6 条"加载确认"——【当前剧本】显示"（未加载课程）"时禁止编造内容
3. **M1 always_observe**：switch_state 成功后 AI 看到系统确认消息，形成"等确认"的正循环

#### M5. 无视 shell 错误 → 幻影状态连续运行

**实录**：同上。Turn 2 shell 报 INTERPRET_ERROR 后，Turn 3-5 AI 无视错误继续"备课"，实际始终在 default 态。Turn 5 `switch_state("narrating")` 返回 `"default is stopped"` 暴露真相——框架态从未离开 default。

**用户分析（2026-07-22）**：`<result>` 标签导致解释器报错时，switch_state 还没执行就被取消（`compiled: 1`，那 1 个是原轮次的残留命令）。模型按"不解释错误"的本能忽略报错，后续 3 轮都在 phantom state 运行。

**防御**：M4 的铁律 2（错误响应）+ 铁律 3（状态确认）已覆盖此问题。若 AI 遵守铁律，Turn 3 看到 INTERPRET_ERROR 就会说"刚才的命令没成功"并重试。

---

## Observe 机制深度分析（2026-07-20）

### 同一 shell 内多个 Observe 不会互相打断

框架明确设计为"累积模式"（`interpreter.py:265-267`）：
```
非 critical 的 Observe 只通过 on_done_task() 累积到 interpretation.messages，
让模型在下个关键帧统一观察，不中断当前并行执行。
```

### 跨 shell 场景存在时序窗口

自动命令信号（pin_dir）在独立 shell 编译执行。如同 M3 所述，存在一帧延迟。

### switch_state 的 plain str 不被框架识别为 Observe

框架判断逻辑（`interpreter.py:219`）：
```python
if result.observe or CommandErrorCode.is_critical(task.errcode):
    self.observe = True
```

switch_state 返回 `str`，包装后 `observe=False`。框架 switch_state 的 meta 未设置 `always_observe`。

### 框架命令查找优先级

`PyChannelRuntime._get_own_command()` 在查 app 命令前，先对 `stop_current_state` 和 `switch_state` 做硬编码短路匹配。app 层无法覆盖或隐藏这两个命令。

---

## Design Index

- 前序 feature：`outline-five-state-course`（五状态模型本体）
- 前序 feature：`moshi-flow-optimization`（不变量沉代码 + authoring 重写）
- 前序 feature：`moshi-watchdog-debt`（看门狗回退）
- 实录：`moshi-flow-optimization/切换课程没加载.md`（M2、P2）
- 实录：岳阳楼记备课 07-19 11:03（P3、M3）
- 实录：`不加载幻想+讲课切换错误.md`（M4、M5——AI 幻觉系统标签 + 无视 shell 错误）
- 框架代码：`py_channel.py:528-535,554-573,595-624,766-784,810-825`
- 框架代码：`interpreter.py:218-267`
- 框架代码：`base_attention.py:133-137,700-719`
- 框架代码：`ghost_runtime.py:399-400`
- 框架代码（M3 深挖）：`base_mindflow.py:499-561`（challenge 分支/silent buffer 丢 logos）、`base_attention.py:660-720`（Attention 双子星=一个 shell）、`mindflow.py:288-316`（ChallengeMode 三模式对称表）
- 样板参考（A3）：`src/framework/apps/memory/`——`memento/abc.py`+`fs_memento.py`（纯能力契约层）、`lynn_memory.py`（业务层）、`lynn_memento_channel.py`（Provider + CTML channel + `CommandUtil.get_contract` 共享 singleton）

## Key Decisions

### 已实施（2026-07-22）

1. **M1: switch_state always_observe**：materialize monkey-patch，`_always_observe = True`。切态后 AI 看到系统确认消息。
2. **M4: 全局铁律注入**：`_SHARED_DISCIPLINE` 常量 prepend 到所有状态 md——系统标签禁令 + 错误响应 + 状态真实性。
3. **authoring.md 核心铁律 +1**：第 6 条"加载确认"（未加载课程不编造内容）。

### 已实施（2026-07-21）

1. **M3: pin signal 废除，moshi 内建 edit_file**：不走 A3 provider 重构，改为更轻量方案——edit_file 挂 authoring_state，走正常 CTML 命令路径。安全边界 `storage._root / course.name` + relative_to 防越界。Editor channel 从 show_moshi 移除。
2. **M2: stop_current_state 封印**：五个状态 md 统一封印。不动框架。
3. **P1-P4: 提示词修复**：出口表、说≠做、分步等待、create_course 仅 authoring——全部在 authoring.md 落地。
4. **create_course 从 default 移除**：只挂 authoring_state，"备一下 X → switch → create"唯一路径。

### 未改（暂缓/远期）

5. **discussing 去留（A1）**：暂缓。

### 待讨论

6. **load_course 可见性（A2）**：倾向扩展到所有课内态（技术零风险），未拍板。
7. **editor provider 重构（A3）**：M3 已另解。重构动机从"根治 M3"弱化为"消除双实例 + 解锁 write-hook"，需重新评估优先级。

## Implementation Notes

### 已实施（2026-07-22）

- **代码层**：`main.py`
  - M1：materialize monkey-patch——`_patched_materialize` 包装函数在 runtime 创建后置 `_always_observe = True`（6 行，零 import）
  - M4：新增 `_SHARED_DISCIPLINE` 常量（三条全局铁律：系统标签禁令 + 错误响应 + 状态真实性）
  - `_discipline()` 改为 `_SHARED_DISCIPLINE + "\n" + _read_state(name)` 拼接模式
- **提示词层**：`states/authoring.md`
  - 核心铁律五条→六条，+1 "加载确认"（未加载课程不编造内容）
- **实录**：`不加载幻想+讲课切换错误.md`
  - Turn 2：AI 幻觉 `<result>` 标签 → INTERPRET_ERROR → load_course 未执行
  - Turn 5：`"default is stopped"` 暴露全程在 default 态（AI phantom state）

### 已实施（2026-07-21）

- **提示词层**：`states/authoring.md`
  - 核心铁律 +2 条（封印 stop_current_state、说≠做）
  - 写文件纪律重写（移除 read_file/write_file 引用、分步等待条款）
  - 出口表补"离开/退出备课/暂停/收工"触发词
  - 可用指令更新为 moshi 内建 edit_file
- **代码层**：`main.py`
  - M3 根治：废除 pin signal 机制（`_pin_course`/`_unpin_course`/`emit_signal`/`authoring_active`/`_authoring_startup`/`_authoring_close` 全删）
  - 新增 `edit_file` 命令（挂 authoring_state，复用 `text_edit` SEARCH/REPLACE）
  - 新增 `_course_file`（安全边界：`storage._root / course.name` + relative_to 防越界）
  - 新增 `_refresh_course`（写后自动 scan + reload）
  - create_course 从 default_state 移除（P4）
- **代码层**：`show_moshi/channels.py`
  - 移除 editor_chan（代码保留，其他 mode 可复用）
- **测试**：`test_state_machine.py`
  - 移除 4 个 pin signal 测试
  - 新增 5 个 edit_file 测试（写入、越界、0匹配、状态隔离、无课拒绝）
  - 更新 default/authoring 命令可见性断言

### 未改

- 框架 stop_current_state/switch_state 行为：不变
- `framework.channels/editor.py` + `text_edit.py`：代码零改动，测试全过
