---
created: 2026-07-24
depends: []
description: 离线保存 AI 每轮对话的完整上下文（system prompt + history + request + response）， 用于排查上下文优化点：哪些部分冗余、token
  消耗分布、指令冲突等。
milestone: null
priority: P2
status: in-progress
status_note: 完成上下文披露机制探查，已记录到 FEATURE.md；下一步：实现阶段一原型
title: AI Context Audit Tool
updated: '2026-07-24'
---

# AI Context Audit Tool

> 每轮对话中，模型实际"看到"的内容是什么？本项目通过零侵入 + 轻注入两层策略，
> 离线捕获完整上下文，支持人工审查和程序化分析。

## Motivation

MOSS 的上下文来源极其分散——SystemPrompter 树（5 层）、Mindflow 动态快照、
Channel 静态/动态描述、Moment 感知帧、Memento 历史折叠……没有任何一个地方能
让你一次性看到"模型这一轮到底收到了什么"。排查问题时只能靠猜。

当前痛点：

- **上下文膨胀不可见**：Channel 增多后 static messages 悄然增长，无人感知
- **指令冲突难排查**：project 层、mode 层、soul 层可能出现矛盾指令
- **Token 消耗缺乏归因**：无法区分 system prompt、history、dynamic 各自的占比
- **调试全靠日志反推**：出问题时只能对着日志脑补模型看到了什么

目标：做一个**离线上下文审计工具**，在不侵入核心逻辑的前提下，把每轮的完整
上下文存下来，让人可以直接读取分析。

## Context Disclosure: Full Pipeline

以下是 2026-07-24 基于 `ghoshell_moss` 安装版源码 + 项目 LynnGhost 实现的
完整探查结果。

### 总览

```
┌─────────────────────────────────────────────────────────┐
│ System Prompt (instructions=)                           │
│  CTML syntax prompt                                     │
│  + MOSS.md (project-level)                              │
│  + MODE.md (mode-level)                                 │
│  + MOSS Static (all channel descriptions & interfaces)  │
│  + Ghost Soul (soul.md, personality layer)              │
├─────────────────────────────────────────────────────────┤
│ Message History (message_history=)                      │
│  [ModelRequest, ModelResponse, ...] × N turns           │
│  每对 = percepts + reaction → model output              │
├─────────────────────────────────────────────────────────┤
│ Current Request (user_prompt=)                          │
│  Previous Reaction Messages (上轮命令执行结果)           │
│  + Perspectives (mindflow/shell 动态快照)               │
│  + Percepts (本轮外部输入: ASR, 传感器, 通知等)          │
│  + Command Logos (正在执行的命令提示)                    │
│  + Hint (本轮临时指令)                                  │
│  + Shell Report (上轮打断报告, LynnGhost 特有)          │
│  + Dynamic Messages (channel 实时状态)                  │
├─────────────────────────────────────────────────────────┤
│ Per-Call Settings                                       │
│  thinking_effort / model 路由 / interleaved tools       │
└─────────────────────────────────────────────────────────┘
```

### 第一层：System Prompt 组装链路

**入口**：`AtomMeta.build_instruction_from_ioc(container)` (`_meta.py:107`)

```python
def build_instruction_from_ioc(self, container: IoCContainer) -> str:
    moss_system_prompter = container.get(SystemPrompter)
    instructions = [moss_system_prompter.instruction()]  # CTML + project + mode + static
    instructions.append(self.soul_content)                 # ghost soul
    return "\n".join(instructions)
```

**SystemPrompter 树结构**（`MossSystemPrompter` 定义的四个标准 slot）:

| Slot | Key | 来源 | 动态? |
|------|-----|------|-------|
| CTML | `ctml` | CTML 语法版本对应的提示词（如 `ctml/v1_0/prompts.py`） | 否 |
| Project | `project` | workspace 根目录 `MOSS.md` 内容 | 否 |
| Mode | `mode` | 当前 mode 的 `MODE.md`（`moss_runtime.py:62` 传入 `system_prompt.instruction()`） | 否 |
| Static | `static` | `make_static_messages()` — 所有 Channel 的描述/指令/接口签名/状态枚举 | 是（lazy） |

**Static 层的生成**（`ctml/v1_0/prompts.py:225`）:

对每个 Channel 的 `ChannelMeta`，生成 `<moss_static>` 包裹的 XML 块：
```xml
<moss_static>
  <channel path="chan_name">
    <description>...</description>
    <instruction>...</instruction>
    <states>...</states>
    <context>...</context>
    <interface>
      def command_name(arg: type) -> ResultType
    </interface>
  </channel>
</moss_static>
```

**组装时机**：`MossRuntimeImpl.__init__` (`moss_runtime.py:62-80`) 创建 shell 时把
`system_prompt.instruction()` 写入 `meta_instruction`，然后在 `_bootstrap_after_matrix`
中将 `static_messages` callback 注册到 SystemPrompter 的 `static` slot。

**Ghost Soul 的加载**：`AtomMeta._load_soul()` 从 `ghost_workspace.home/soul.md`
读取（如 `src/MOSS/ghosts/lynn/soul.md`），在 `build_instruction_from_ioc` 末尾追加。

**LynnMeta 额外注入**（`lynn.py:586-601`）：memento 后端时在 soul 之后追加
"记忆纪律"段落（指导模型使用 `<memento:search>` / `<memento:show>` 检索记忆）。

### 第二层：Message History

**基类 Atom**（`_runtime.py:51`）：
```python
def model_history(self) -> list[ModelMessage]:
    return list(self._history)  # 纯内存，每轮 append ModelRequest + ModelResponse
```

**LynnGhost 覆写** (`lynn.py:215-270`)：

- **memento 后端**：`_memento_history()` — 近 `detail_n` 帧全量 + 早期 commit 折叠为
  带 `note_seq` 打戳的 `<memento>` 摘要（附着首条真实用户回合，不伪造模型轮次）
- **legacy 后端**：`_legacy_history()` — ConversationStore 的 `max_turns` 截断

两条路径都以 logos 为回合分割线，`previous_reaction_messages` 与 `executed_logos`
缝合由框架完成。

**关键细节**：history 是 `ModelResponse(parts=[TextPart(content=logos)])`，
thinking part 不进入历史（`save_model_request` 只取 `TextPart`）。

### 第三层：Current Request（Moment → ModelRequest）

**适配器**（`atom/_adapter.py`）：

```python
def moment_to_request(moment) -> ModelRequest:
    parts = messages_to_parts(moment.as_request_messages())
    return ModelRequest(parts=parts)
```

**`Moment.as_request_messages()` 的组装顺序** (`memento.py:240-265`)：

1. `previous_reaction_messages()` — 上一轮 Reaction 的 messages（命令执行结果）
   + `stop_reason`（如有打断）
2. `perspective_messages()` — 动态上下文快照（mindflow/shell/interpreter 状态）
3. `percepts_messages()` — 本轮外部输入（user speech ASR、sensor events、notifications）
4. `command_logos` — 正在执行的命令提示（`<executing>` tag）
5. `hint` — 本轮临时指令（`<hint>` tag）

**LynnGhost 额外注入** (`lynn.py:344-358`)：
在 request.parts 最前面插入 `<shell_report>` — 上轮打断的精确报告，
点名哪些命令未执行、哪些失败、哪些成功。

### 第四层：Dynamic Messages

`dynamic_messages(available_only=True)` 实时生成 channel 状态信息，
包裹在 `<moss_dynamic refreshed="...">` 中。有 freshness 缓存（stale_time 默认 0.5s）。

### 第五层：Per-Call Settings

- `thinking_effort` → `effort_model_settings()` → `AnthropicModelSettings`
- `model` 路由：`LYNN_FLASH_MODEL` 环境变量控制 flash 档的快模型
- interleaved thinking 时注册 `moss_execute_ctml` tool

### 实际 LLM 调用

```python
# LynnGhost.articulate() (lynn.py:383-389)
async with self._agent.run_stream(
    user_prompt=request.parts,      # 第三层 + 第四层
    message_history=history,        # 第二层
    deps=self._container,
    model=model,                    # 第五层
    model_settings=settings,        # 第五层
) as stream:
    async for text in stream.stream_text(delta=True, debounce_by=None):
        yield text
```

System prompt（第一层）在 Agent 构造时写入 `instructions=`，pydantic AI 内部拼装。

## Design: Capture Tool

### 核心原则

1. **零侵入优先**：尽量不改核心逻辑，利用已有持久化数据
2. **轻注入兜底**：零侵入覆盖不到的（perspectives、system prompt 实时态）通过 hook 补充
3. **离线可读**：Markdown 格式优先，方便人工审查；JSON 格式并存，方便脚本分析
4. **可配置开关**：环境变量控制，开发环境开启，生产环境关闭

### 方案 A：零侵入层（从已有存储重建）

**数据来源**：

| 上下文层 | 已有存储位置 | 可恢复程度 |
|---------|-------------|-----------|
| System Prompt | 需手动组装（CTML + MOSS.md + MODE.md + channel metas + soul） | 完全可重建 |
| Message History | Memento commits / ConversationStore turns | 完全可恢复 |
| Percepts | Moment JSON（`.percepts` 字段） | 完全可恢复 |
| Reaction Messages | Moment JSON（`.previous.messages`） | 完全可恢复 |
| Perspectives | ❌ `for_saving()` 时置空 | **不可恢复** |
| Shell Report | ❌ 仅存在于内存，persist 时已 pop | **不可恢复** |
| Dynamic Messages | ❌ 实时生成，不入存储 | **不可恢复** |

**结论**：零侵入能恢复约 70-80% 的上下文，但 perspectives + shell_report + dynamic
这些"动态快照"丢了。对于排查"为什么模型不知道某个状态"这类问题不够用。

### 方案 B：轻注入捕获（推荐）

在 `Ghost.articulate()` 出口处做 snapshot，捕获完整的"模型视角"：

**捕获点**：`LynnGhost.articulate()` 的 `run_stream()` 前后。

**捕获内容**：

```python
@dataclass
class ContextSnapshot:
    moment_id: str
    timestamp: str
    ghost_name: str
    mode_name: str
    round_index: int

    # 发给模型的完整内容
    system_prompt: str          # instruction() 完整文本
    message_history: list[dict] # [{role, content}, ...]
    request_messages: list[dict]# user_prompt parts 展开

    # 模型输出
    response_text: str          # 纯文本 logos（不含 thinking）
    thinking_text: str | None   # thinking 内容（如有）
    tool_calls: list[dict]      # interleaved tool calls

    # 元信息
    model_name: str
    thinking_effort: str
    token_usage: dict           # input/output/cache 等

    # 诊断用
    shell_report: str | None    # 注入的打断报告
    dynamic_size: int           # dynamic messages 条数
```

**输出格式**：

```
.moss_ws/ai_context_logs/
  <session_id>/
    manifest.json           # 会话元信息
    0001_<moment_id>.md     # 人类可读的完整上下文
    0001_<moment_id>.json   # 结构化数据（与分析脚本对接）
    0002_<moment_id>.md
    ...
```

**Markdown 文件结构**（方便人类审查）：

```markdown
# Round 0001 | 2026-07-24T10:30:00Z
- Ghost: lynn | Mode: show_moshi | Model: claude-opus-4-8
- Thinking: high | Tokens: 1234 in / 5678 out

## System Prompt (45678 chars)
<details>
<summary>展开</summary>

CTML syntax...
MOSS.md...
MODE.md...
... (全部 system instruction)
</details>

## History (12 turns)
<details>
<summary>展开</summary>

### Turn 1
**User (percepts):**
...
**Model (logos):**
...
</details>

## Current Request
### Shell Report
...

### Perspectives
...

### Percepts
...

## Model Response
### Logos
(CTML output)

### Thinking
(thinking trace, if any)

### Tool Calls
- moss_execute_ctml: ...

## Token Analysis
| Layer | Est. Tokens | % |
|-------|-------------|---|
| System Prompt | ... | ... |
| History | ... | ... |
| Current Request | ... | ... |
| **Total Input** | ... | 100% |
```

### 实现策略

**阶段一（最小实现）**：在 `LynnGhost.articulate()` 中加 `_capture_context()`
私有方法，环境变量 `LYNN_CONTEXT_LOG=1` 控制开关。写 Markdown 文件到
`.moss_ws/ai_context_logs/`。

**阶段二（结构化分析）**：写一个独立的 CLI 工具（或 moss 子命令），读取
context logs，支持：
- `moss context-audit list` — 列出所有 session
- `moss context-audit show <session>` — 逐轮查看
- `moss context-audit stats <session>` — token 分布统计
- `moss context-audit diff <round_a> <round_b>` — 两轮上下文 diff

**阶段三（持续监控）**：接入 moss dynamic messages 通道，实时报告上下文膨胀
趋势（"你的 static messages 比上一版本增加了 30%，主要是 XX channel 的新
command"）。

### 暂不做的

- 不修改 MOSS 内核（ghoshell_moss 安装版不动）
- 不做远程上传/云存储（纯本地文件）
- 不做上下文自动压缩/优化（那是另一个 feature）

## Key Decisions

1. **捕获点选在 `articulate()` 而非 `Agent.run_stream()`**：articulate 是项目
   Ghost 层的入口，能抓到 shell_report 等项目级注入，且不依赖 pydantic AI 内部事件
2. **Markdown + JSON 双格式**：Markdown 给人类看，JSON 给脚本分析。不存数据库，
   文件系统足够且零依赖
3. **环境变量开关**：`LYNN_CONTEXT_LOG=1` 启用，默认关闭。不增加配置文件负担
4. **session 级目录隔离**：每次 ghost 启动一个 session 目录，方便按会话查看

## Implementation Notes

- **perspectives 只在 Moment 构建时存在**（`AttentionContext` 中 `with_perspective_func`
  回调），进入 articulate 时已是 messages 形态。捕获时机正确就能拿到
- **`system_prompt()` 是实时计算的**（`Atom.system_prompt()` 每次调用重新组装），
  不用担心缓存过期
- **Token 估算是近似值**：pydantic AI 的 usage 返回的是 API 实际 token 数，
  但分层归属需要按文本长度比例估算
- **注意隐私**：context log 会包含用户对话内容，需要 `.gitignore` 排除
- **文件大小**：system prompt 可能 20-50KB，单轮 log 可能 100KB+，
  session 级轮数清理策略需要考虑