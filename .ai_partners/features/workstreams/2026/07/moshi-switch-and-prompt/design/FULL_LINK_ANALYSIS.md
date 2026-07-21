# moshi 全链路分析：状态切换 × 课程加载 × 文件操作 × Observe 机制

> 2026-07-21，基于 main.py + course.py + 框架源码 + 实录日志的完整梳理

---

## 一、系统总览

moshi 是一个运行在 MOSS 框架上的"课堂导演"App。核心模型是**两条正交轴**：

```
状态轴（AI 怎么表现）         剧情轴（故事讲到哪）
┌─────────────────┐          ┌─────────────────┐
│ default          │          │ course = None    │
│ authoring        │          │ course = Course  │
│ narrating        │          │ current_id = str │
│ following        │          └─────────────────┘
│ discussing       │
└─────────────────┘
```

两条轴之间通过**命令表**和**context 注入**交互。框架提供 `switch_state` 原语操作状态轴，app 提供 `load_course`/`create_course`/`unload_course` 操作剧情轴。

---

## 二、命令全景表

### 2.1 每条命令的本质

| 命令 | 归属状态 | 返回类型 | 是否 Observe | 是否产生副作用信号 | 关键行为 |
|------|---------|---------|-------------|-------------------|---------|
| `switch_state` | **框架内建**（全态可见） | `str` | **否** | 否 | ① stop 旧态（调 on_close）→ ② start 新态（调 startup）→ ③ context 重新注入 |
| `stop_current_state` | **框架内建**（非 default 可见） | `str` | **否** | 否 | 只脱旧态不进新态 → state=None → **不触发 _default_startup** |
| `load_course` | default + authoring | `Observe` | **是** | 是（备课态时 pin） | ① 加载课程 → ② 备课态时发 pin_dir 信号（独立 shell）→ ③ 刷新铭文 |
| `create_course` | default + authoring | `Observe` | **是** | 是（备课态时 pin） | ① 脚手架建课 → ② 自动 load → ③ 备课态时发 pin_dir 信号 |
| `next_chapter` | narrating（仅分章课） | `Observe` | **是** | 否 | 推进 current_id |
| `jump_chapter` | narrating（仅分章课） | `Observe` | **是** | 否 | 跳转 current_id |
| `edit_file` | 通用编辑器 channel | `Observe` | **是** | 否 | SEARCH/REPLACE 替换文件 |
| `write_file` | 通用编辑器 channel | `Observe` | **是** | 否 | 覆写文件全文 |
| `read_file` | 通用编辑器 channel | `Observe` | **是** | 否 | 读取文件原文 |

### 2.2 关键发现：switch_state 不产生 Observe

这是 **M1 问题** 的根。框架 `switch_state` 返回 `str`，`CommandTaskResult` 包装时 `observe=False`。

```python
# py_channel.py:554-570
async def switch_state(self, name: str) -> str:
    ...
    return f"{stop_any}started current state `{name}`"  # ← 返回 str
```

返回 `str` → `CommandTaskResult` 包装时 `observe=False` → Attention loop 不触发 `self.observe('')` → `get_observe_messages()` 返回 None → break → AI 停止。

**对比 load_course：**
```python
# main.py:420
return Observe.new(f"已加载「{course.name}」...")  # ← 返回 Observe
```
返回 `Observe` → `CommandTaskResult.from_observe()` → `observe=True` → Attention loop 触发 observe → AI 继续。

### 2.3 同一 shell 内多个 Observe 累积不打断

`interpreter.py:266-267`：
```
非 critical 的 Observe 只通过 on_done_task() 累积到 interpretation.messages，
让模型在下个关键帧统一观察，不中断当前并行执行。
```

同一 shell 内多个 Observe 命令（如 load_course + next_chapter）的返回会累积，AI 在下个关键帧统一看到。

---

## 三、完整操作流程矩阵

以下按用户典型意图，追踪每一步的完整链路。

### 3.1 "开始讲桃花源记"（default → narrating）

```
当前状态：default，course=None

┌──────────────────────────────────────────────────────────────────────┐
│ Turn 1: AI 输出                                                      │
│ load_course("桃花源记") + switch_state("narrating")                  │
├──────────────────────────────────────────────────────────────────────┤
│ 编译阶段：两个命令同 shell 编译                                       │
│                                                                      │
│ 执行阶段：                                                            │
│                                                                      │
│ [Task 1] load_course("桃花源记")                                     │
│   ├─ _load_course(storage, "桃花源记") → Course 对象                 │
│   ├─ authoring_active=False，不触 pin                                │
│   ├─ current_id = ordered_ids[0]                                     │
│   ├─ 刷新铭文（课程名变"桃花源记"）                                  │
│   └─ 返回 Observe.new("已加载「桃花源记」（1章：01-all）...")        │
│       → CommandTaskResult(observe=True, messages=[...])              │
│                                                                      │
│ [Task 2] switch_state("narrating")                                   │
│   ├─ stop_current_state() → state=None → 无 startup 回调              │
│   │   （default 没有 on_close → _default_startup 不触发              │
│   │    因为是从 None 切换到 narrating，不是"进入 default"）          │
│   ├─ narrating_state.on_startup() → narrating startup 钩子           │
│   └─ 返回 "started current state `narrating`"  ← plain str          │
│       → CommandTaskResult(observe=False)                             │
│                                                                      │
│ ⚠  两个 task 都在同一 shell 执行。                                   │
│    load_course 的 Observe 累积到 interpretation.messages             │
│    switch_state 的 str 不产生 Observe                                │
│    → interpretation.observe = True（来自 load_course）               │
│    → AI 下一轮能看到 load_course 的返回 + narrating context          │
│                                                                      │
│ Context 变化：                                                        │
│   状态槽：default.md → narrating.md（含气闸条款）                    │
│   剧情槽：无 → 桃花源记 overview + 01-all.md 正文                    │
│   命令表：load_course 消失，next_chapter/jump_chapter 出现           │
└──────────────────────────────────────────────────────────────────────┘
```

**关键点**：只要 load_course 和 switch_state 同轮发出，load_course 的 Observe 充当"桥接"，AI 下一轮仍能继续。但如果 AI 先发 switch_state 再发 load_course（时序搞反），或者只发 switch_state 忘了 load，就会出问题。

### 3.2 "退出备课模式"（authoring → default，实录 M2 场景）

```
当前状态：authoring，course=静夜思

┌──────────────────────────────────────────────────────────────────────┐
│ Turn 1: AI 输出                                                      │
│ stop_current_state()        ← ❌ 错误路径（实录 Turn 17）            │
├──────────────────────────────────────────────────────────────────────┤
│ stop_current_state()                                                 │
│   ├─ authoring_state.on_close() → _authoring_close()                 │
│   │   └─ _unpin_course("静夜思") → emit_signal(editor:unpin)        │
│   │       → 独立 shell 执行（M3 时序问题）                            │
│   ├─ state → None，current_state_name → None                         │
│   └─ 返回 "authoring is stopped." → observe=False                    │
│                                                                      │
│ ⚠  不会触发 _default_startup → course 未卸载！                       │
│ ⚠  unpin 信号在独立 shell，Observe 可能晚到                          │
│ ⚠  AI 停止（无 Observe）                                             │
└──────────────────────────────────────────────────────────────────────┘

下一轮 context 状态：
  状态槽：无（state=None，不注入任何 md）
  剧情槽：course 仍为"静夜思"（❌ 内存泄漏：违反了硬地面态不变量）
  命令表：switch_state 可见，stop_current_state 可见，load_course 不可见

正确路径应该是：
  switch_state("default")
    → stop_current_state() + default_state.on_startup()
    → _default_startup() → course=None, current_id=""
    → 返回 "started current state `default`"
```

### 3.3 "备一下桃花源记"（default → authoring）

```
当前状态：default，course=None

出口表要求（default.md）：
  "备一下 X" → switch_state(authoring)，再按 X 是否已有编排：
    X 在课程列表 → load_course(X)
    X 不存在 → create_course(X)

┌──────────────────────────────────────────────────────────────────────┐
│ 场景 A：桃花源记已存在                                                │
│                                                                      │
│ Turn 1: switch_state("authoring")                                    │
│   ├─ default.on_close() → 无操作（default_state 无 close 钩子）       │
│   ├─ authoring_state.on_startup() → _authoring_startup()             │
│   │   └─ authoring_active=True, 但 course=None → 不 pin              │
│   └─ 返回 str → observe=False → **AI 停止** ⚠                        │
│                                                                      │
│ Turn 2: load_course("桃花源记")                                       │
│   ├─ course = 桃花源记                                                │
│   ├─ authoring_active=True → _pin_course("桃花源记")                 │
│   │   └─ emit_signal("editor:pin_dir ...") → **独立 shell**          │
│   └─ 返回 Observe → AI 继续                                          │
│                                                                      │
│ ⚠  M1 问题：Turn 1 的 switch_state 无 Observe，AI 可能停             │
│ ⚠  M3 问题：pin_dir 独立 shell，Observe 可能晚到                     │
└──────────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────────┐
│ 场景 B：桃花源记不存在                                                │
│                                                                      │
│ Turn 1: switch_state("authoring") → 同上，AI 可能停                  │
│ Turn 2: create_course("桃花源记")                                    │
│   ├─ storage.create_course()                                         │
│   ├─ 自动 load → course=桃花源记                                     │
│   ├─ authoring_active=True → _pin_course("桃花源记")                 │
│   └─ 返回 Observe → AI 继续                                          │
└──────────────────────────────────────────────────────────────────────┘
```

### 3.4 narrating 中换课讲（实录 "加载桃花源记，按剧本讲"）

```
当前状态：narrating，course=静夜思

实录（切换课程没加载.md Turn 19）：

Turn 1: "加载《桃花源记》，按照剧本给我讲一遍"
  AI 输出：
    switch_state("authoring")   ← 迂回：narrating 里 load_course 不可见
    switch_state("narrating")   ← ❌ 未 load! P2 脑补：说"加载"但没调命令

结果：AI 凭训练数据硬讲桃花源记，走的是静夜思的课程槽

Turn 20 (Turn 21): "重新按照剧本讲一次，先加载桃花源记"
  AI 输出：
    switch_state("authoring")
    文本："好，桃花源记已加载～"  ← ❌ P2 脑补：说"已加载"但从没 load
    switch_state("narrating")

结果：又硬讲了一遍，课程槽始终是静夜思

正确路径（当前架构）：
  Turn 1: switch_state("authoring")  → str，无 Observe
  Turn 2: load_course("桃花源记")    → Observe
  Turn 3: switch_state("narrating")  → str，无 Observe

最少 3 轮。每轮切态 context 重新注入 → brain fade 风险。

如果 load_course 在 narrating 直接可见（A2 方案）：
  Turn 1: load_course("桃花源记")    → Observe
  Turn 2: 开始讲新课
```

### 3.5 备课中的文件读写

```
当前状态：authoring，course=静夜思

authoring context 注入：
  - authoring.md（纪律：edit 前需 read_file）
  - course overview（大纲 + 素材索引）
  - 01-all.md 正文（context 中的原文视图）

文件操作走通用编辑器 channel（editor），不是 moshi channel：

  read_file → editor:read_file → 返回磁盘原文
    → Observe 返回到 Ghost → AI 下一轮看到文件内容

  edit_file → editor:edit_file
    SEARCH/REPLACE 块 → replace 成功后返回 Observe

  write_file → editor:write_file
    全文覆写 → 返回 Observe

pin/unpin 由 moshi 控制：
  authoring_startup → pin_dir("moshi_courses/静夜思")  ← 独立 shell
  authoring_close   → unpin("moshi_courses/静夜思")    ← 独立 shell
  load_course（备课态）→ 先 unpin 旧课，再 pin 新课    ← 独立 shell

⚠  M3 问题：pin/unpin 信号在独立 shell 执行，
    其 Observe 到达 Ghost 的时机与主 shell 不同步。
```

---

## 四、Observe 机制的完整行为

### 4.1 三种 Observe 产生方式

```
1. 命令返回 Observe 对象
   → CommandTaskResult.from_observe() → observe=True

2. 命令返回 CommandTaskResult 且 observe=True
   → 直接使用

3. 命令执行出错且 errcode 为 critical (>=400)
   → 框架设置 observe=True
```

### 4.2 同一 shell 内多个 Observe 不会打断

```
shell 编译 N 个命令 → N 个 CommandTask 并行执行 →
  每个完成时调 on_done_task() →
    非 critical 的 Observe 只累积到 interpretation.messages
    不中断当前并行任务
  → 所有 task 完成后统一返回
```

### 4.3 switch_state 不产生 Observe 的原因

框架 `switch_state` 命令的 `CommandMeta.always_observe` 未设置，返回 `str`（非 `Observe`），`CommandTaskResult` 包装时 `observe=False`。

这是 M1 的根因：`switch_state` 作为当轮唯一/最后一个命令时，AI 没有下一轮触发。

---

## 五、已知问题全图

### 5.1 时序陷阱

```
场景                       问题                           严重度
────────────────────────────────────────────────────────────────
switch_state 是最后一轮命令  AI 停（M1）                   中
default 出口两轴分离        先 switch 后 load 不可逆       高
narrating 换课             必须迂回 authoring（A2）        高
pin_dir 独立 shell          Observe 晚到一帧（M3）         中
stop_current_state          state=None，不卸载课程（M2）   高
```

### 5.2 结构性不一致

```
问题                          根因
────────────────────────────────────────────────
create_course 在 default 可见  与 default.md 纪律矛盾（P4）
discussing 拓展层未注入         代码中无"拓展内容"context（A1）
详文注入 vs 防剧透             narrating 全量注入靠纪律，discussing 结构防（A1）
```

### 5.3 LLM 行为问题

```
问题                          根因
────────────────────────────────────────────────
"加载"说≠做（P2）              LLM 用自然语言描述动作但不发命令
命令即发即走被误解（P3）       authoring.md 原文歧义
退出备课无匹配出口（P1）       authoring.md 出口表缺触发词
```

---

## 六、改动影响面

### 6.1 A2：load_course 扩展到 narrating/following/discussing

**改什么**：`main.py` 加三行 `xxx_state.command()(load_course)`

**收益**：
- 消除 narrating 换课迂回（3 轮 → 1 轮）
- 消除 default 出口时序陷阱（先 switch 后 load 可补救）
- 不改变 load_course 内部逻辑（pin/unpin 已有 authoring_active 守卫）

**风险**：
- AI 可能冲动换课 → 纪律管辖（加一句"load_course 仅在用户明确要求换课时调用"）

**不改的部分**：
- 不改变 default 出口表的"两次调用"设计
- 不改变 pin/unpin 逻辑

### 6.2 M3：pin_dir 独立 shell Observe 时序

**现状**：pin_dir/unpin 通过 `new_command_signal` 发到独立 shell，其 Observe 晚一帧。

**候选方案**：
- A）pin_dir 不产生 Observe（改信号属性）
- B）改为同步调用而非信号
- C）不改——context 刷新时 pin 状态自然体现在 editor channel 状态中

**分析**：pin_dir 的 Observe（"已 pin moshi_courses/静夜思。当前可编辑：..."）对 AI 没太大意义——AI 不需要"确认 pin 成功"，它只需要能 edit。而 edit 成功与否由 editor:edit_file 的返回值体现。所以方案 A 或 C 都可。

### 6.3 P4：create_course 从 default 移除

**改什么**：`main.py:449` 删除 `default_state.command()(create_course)`

**收益**：
- 消除 default.md 纪律与命令可见性的矛盾
- 强制"备一下 X → switch → create"路径，AI 不再困惑

**风险**：
- 用户可能习惯在 default 直接建课 → 需评估

---

## 七、附录：框架命令查找优先级

```python
# py_channel.py:766-784, 810-828

def _own_commands():
    commands = main_state.own_commands().copy()     # 1. main_state 命令
    if current_state:
        commands[stop_current_state] = ...          # 2. stop（硬编码注入）
    if dynamic_states:
        commands[switch_state] = ...                # 3. switch（硬编码注入）
    # 4. modules 命令（main_state 优先）
    if current_state:
        for cmd in current_state.own_commands():     # 5. 当前状态命令
            if name not in commands: ...

def _get_own_command(name):
    if name == stop_current_state: ...              # ← 最先短路
    if name == switch_state: ...                    # ← 第二短路
    command = main_state.get_own_command(name)      # ← main_state
    if command: return command
    command = module.own_commands().get(name)       # ← modules
    if command: return command
    return current_state.get_own_command(name)      # ← current_state（最后）
```

**结论**：app 层无法覆盖或隐藏 `stop_current_state`。唯一控制点是 `available` lambda（非 default 态才可见），但不能设为永远 False。

---

## 八、下一步讨论议程

1. **A2**：load_course 扩展到哪些状态？（全部五态 / narrating+following / 不动）
2. **M3**：pin_dir Observe 方案选哪个？（不产生 Observe / 同步化 / 不改）
3. **P4**：create_course 从 default 移除是否确认？（改动小、收益大）
4. **A1**：discussing 去留（已搁置，后续再议）
