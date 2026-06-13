---
title: Macro System — Pre-scripted CTML Performance
category: feature
status: completed
priority: P0
created: 2026-06-12
updated: 2026-06-13
depends: []
milestone:
---

# Macro System

## Motivation

Pre-scripted CTML performances solve two problems:
1. **Delay**: Real-time Ghost-generated choreography introduces latency before execution.
2. **Context bloat**: A full performance's worth of CTML commands floods the conversation history.

Solution: a "macro" mechanism where Ghost pre-generates a CTML script, saves it to disk,
and later triggers execution with a single command. The heavy output lives in a file, not in chat history.

## Key Decisions

### 1. Generic primitives, not domain-specific

`save_macro` and `run_macro` are Shell-level primitives registered on the `__main__` channel.
Music dance choreography is the first consumer, but any module can use macros.

### 2. `save_macro(name, ctml__, description="", mode="dry")` — the save primitive

`save_macro` is a `PyCommand` with a `ctml__` delta argument. Ghost writes child CTML commands directly inside the tag (no CDATA needed — the delta mechanism captures child elements automatically, same pattern as `sample` primitive):

```xml
<save_macro name="morning_routine" description="开机问候流程" mode="dry">
<move joint="head" angle="0"/>
<speak text="早上好"/>
<sleep duration="1.5"/>
</save_macro>
```

Child elements are validated by the SAX XML parser (well-formedness, attribute quoting, tag balance)
during Ghost's CTML transmission — malformed CTML is rejected before `save_macro` even runs.
The framework's `DeltaIsCommandTokensElement` captures child element tokens and delivers them
as the `ctml__` delta stream. No custom parsing needed.

### 3. `run_macro(name)` — execute a saved macro

- **Non-blocking**: starts a background `CommandStackResult` generator, returns immediately so Ghost stays responsive.
- Uses `MOSShell.parse_text_to_tasks()` to compile the stored CTML body into `CommandTask`s.
- Errors on individual commands are logged but do not abort the macro (mirrors existing choreography behaviour).

### 4. File format: YAML frontmatter + CTML body

`.ctml` files are two-part, like Markdown frontmatter:

```yaml
---
name: morning_routine
description: 开机问候流程
---
<move joint="head" angle="0"/>
<speak text="早上好"/>
<sleep duration="1.5"/>
```

The YAML header solves the "only a filename, no metadata" problem.

### 5. IoC resolution, not closures

`MacroRepository` and `MOSShell` are resolved at runtime via `ChannelCtx.get_contract()`.
`MacroRepositoryProvider` is registered in `.moss_ws/src/MOSS/manifests/providers.py` as an IoC singleton.

This keeps commands as plain async functions with no closure over repo instances,
making them testable and compatible with MOSS's command registration system.

### 6. Main channel registration, not state-scoped

`save_macro` and `run_macro` are registered on `__main__` via `main.build.add_command(new_command(...))`
in `.moss_ws/src/MOSS/manifests/channels.py`, alongside system primitives.

They are available in all states, not tied to `WakenState` or any specific channel.

### 7. Timing: relative `<sleep>`, not absolute timestamps

CTML uses `<sleep duration="..."/>` for relative timing between commands.
- Pros: simple, works with the existing CTML interpreter, no custom scheduler needed.
- Cons: jitter accumulates if command durations vary. Acceptable for now — action granularity
  is coarse, so drift per action is small.

### 8. Ghost generates CTML directly (not a high-level DSL)

We considered having Ghost output a high-level YAML description and compiling it to CTML locally.
Rejected because CTML's channel/parallel semantics are native — Ghost already knows which commands
run on which channel and which are blocking vs non-blocking from the Shell capability system.
Direct CTML is more expressive and requires no additional abstraction layer.

### 9. `play_music` 职责单一化 & 编舞简化

`play_music` 不再负责编舞分发。它只做一件事：播放音乐。编舞完全交给 Ghost 通过 `run_macro` 显式触发。
`REACHY_MINI_PERFORMANCE_MODE`（rich/auto）废弃，`_auto_choreography` 及所有 mood/dance/emotion/head/antennas/rgb pools **已彻底移除**。

`_gen_rich_choreography_prompt` 同步简化：移除 `emotion` 命令（无时长信息，与 dance 语义重叠），编舞只用 `dance`。Prompt 重构为多通道并行演出框架（身体/RGB/机械臂/机器狗），详见 Phase 3.10。

### 10. `choreograph(query, name)` — 编排入口与预绑定

编排命令使用**动词语义**（`choreograph` 而非 `get_choreo_prompt`）。入参同时决定歌曲和编舞名：
- `query`：歌曲查询串（与 `play_music`/`download_music` 使用同一套查询）
- `name`：macro 名称（后续 `save_macro` 必须使用同名保存）

命令内部**立即预绑定** `name → bvid`（调用 `SongCache.add_macro(bvid, name)` 并持久化到 `index.json`），然后返回 Observe 含编排规则 prompt。Prompt 末尾明确要求 Ghost 使用同名 `<save_macro name="...">` 保存。

这样 `save_macro` 不需要感知 Music 领域，关联在 `choreograph` 调用时就已完成。即使 Ghost 最终未调用 `save_macro`，也只是一个 dangling macro name，不影响功能。

### 11. `save_macro` 增加 `mode` 参数

```python
async def save_macro(name: str, ctml__, description: str = "", mode: str = "dry")
```

- `description`：默认空字符串，Ghost 自行决定填不填
- `mode="dry"`（默认）：收集全部 token，保存到 `.ctml` 文件，返回成功消息
- `mode="run"`：**流式边收边执行**，不等 Ghost 输出完整 CTML。peek 第一个 token 判空，通过 `_tee_contents()` 同时捕获内容 + 流式 yield，`parse_text_to_tasks` 在 framework 迭代时 lazy 拉取 token 解析为 task 立即执行。save 放在 `CommandStackResult` 的 `callback` 中，等所有 task 执行完毕后才持久化到磁盘。

## Execution Plan

### Phase 1: Macro Repository ✅

**New files**:
- `src/framework/macro/repository.py` — `MacroRepository`, `MacroRepositoryProvider`
- `src/framework/macro/__init__.py` — exports
- `src/framework/macro/commands.py` — `save_macro`, `run_macro`
- `tests/test_macro.py` — unit tests (28 cases)

Introduce `MacroRepository` as the single authority for `.ctml` I/O.
- Backed by `ghoshell_moss.contracts.Storage` (local filesystem, remote, or mock)
- Parse: split on `^---\s*$` regex to extract YAML frontmatter, remainder is raw CTML text
- API: `save(name, description, ctml_body) -> str`, `load(name)`, `list_macros()`, `delete(name)`

### Phase 2: Macro Commands ✅

**Modified**: `.moss_ws/src/MOSS/manifests/channels.py`
**Modified**: `.moss_ws/src/MOSS/manifests/providers.py`
**Modified**: `src/framework/macro/commands.py` — `save_macro` 签名演进为 `(name, ctml__, description="", mode="dry")`

Register `save_macro` (blocking) and `run_macro` (non-blocking) as global primitives on `__main__`.
Commands resolve `MacroRepository` and `MOSShell` via `ChannelCtx.get_contract()` at runtime.
Tests: 40 cases (Repository 28 + Commands 12 including 5 new `mode="run"` streaming tests).

### Phase 3: Music Integration *(completed)*

**Modified**: `src/moss_in_reachy_mini/components/music.py`
**Modified**: `src/moss_in_reachy_mini/state/waken.py`
**Modified**: `src/framework/macro/commands.py`
**New tests**: `tests/music/test_music.py`（macro 相关用例）

#### 3.1 废弃 `REACHY_MINI_PERFORMANCE_MODE`

- `play_music` 不再区分 rich/auto 模式，成功时返回空字符串不打扰 Ghost
- `_auto_choreography` 方法、所有 mood/dance/emotion/head/antennas/rgb pools、`_pick`、`_resolve_mood` 辅助函数**已彻底移除**
- 环境变量 `REACHY_MINI_PERFORMANCE_MODE` 不再被主流程读取（仅 `scripts/extract_choreography.py` 仍有引用，为独立日志提取脚本）

#### 3.2 `SongCache` 扩展

在 `SongCache`（`music.py:168`）中扩展持久化结构：

- 每个 cache entry 增加 `macros: list[str]` 字段
- 新增 `add_macro(bvid: str, name: str)`：将 macro name 追加到 entry 的 `macros` 列表，并调用 `_save()` 持久化到 `index.json`
- 新增 `remove_macro(bvid: str, name: str)`：从 `macros` 列表移除，持久化
- `store(query, entry)` 保留已有 macros（`existing = self._index.get(bvid)`，若有则 `entry.setdefault("macros", existing["macros"])`，否则 `entry.setdefault("macros", [])`）
- `_load()` 向后兼容：旧数据无 `macros` 字段时，后续 `store()` 的 `setdefault` 会自动补 `[]`

#### 3.3 新增 `choreograph(query, name)` 命令

在 `Music` 类中实现，在 `WakenState` 注册为 `PyCommand(blocking=True)`。

行为：
1. `song = self._cache.lookup(query)`，找不到返回 `CommandUtil.observe(错误提示)`
2. `self._cache.add_macro(song["bvid"], name)` —— **立即预绑定，持久化**
3. `prompt = self._gen_rich_choreography_prompt(song)` —— 复用现有的编排规则 prompt
4. 在 prompt 末尾追加固定指令：
   ```
   请使用 <save_macro name="{name}" mode="dry"> ... </save_macro> 包裹编舞内容。
   ```
5. 返回 `CommandUtil.observe(prompt)`

Ghost 收到 Observe 后生成 CTML，调用 `save_macro(name="{name}", ctml__=..., mode="dry")`。由于 `choreograph` 已预绑定，歌曲与 macro 的关联已经完成。

#### 3.4 `save_macro` 签名变更 ✅

修改 `src/framework/macro/commands.py`，最终实现采用**流式边收边执行**模式：

```python
async def save_macro(name: str, ctml__, description: str = "", mode: str = "dry"):
    repo = ChannelCtx.get_contract(MacroRepository)

    # -- dry mode: collect all tokens, save to disk --
    if mode != "run":
        parts = []
        async for token in ctml__:
            parts.append(token.content)
        ctml_body = "".join(parts).strip()
        if not ctml_body:
            return "Error: no CTML body provided."
        repo.save(name, description=description, ctml_body=ctml_body)
        return f"Macro '{name}' saved."

    # -- run mode: stream parse + execute, save in callback --
    shell = ChannelCtx.get_contract(MOSShell)
    body_parts = []

    # Peek first token to detect empty stream.
    first = None
    async for token in ctml__:
        first = token.content
        break

    if first is None:
        return "Error: no CTML body provided."

    body_parts.append(first)

    async def _tee_contents():
        yield first
        async for token in ctml__:
            body_parts.append(token.content)
            yield token.content

    async def _execute():
        async for task in shell.parse_text_to_tasks(_tee_contents()):
            yield task

    async def _on_complete(generated):
        ctml_body = "".join(body_parts).strip()
        if ctml_body:
            repo.save(name, description=description, ctml_body=ctml_body)

    return CommandStackResult(_execute(), callback=_on_complete)
```

关键设计点：
- `_tee_contents()`：同时捕获内容（`body_parts`）和流式 yield，一次遍历同时服务 save 和 execute
- `_execute()`：lazy generator，framework 迭代时逐 task 拉取，`parse_text_to_tasks` 内部用 queue 管道实现流式解析——Ghost 还在输出时机器人已开始跳舞
- `_on_complete`：作为 `CommandStackResult` 的 callback，所有 task 执行完毕后由 framework 调用，此时才持久化 `.ctml` 文件
- peek 第一个 token 判空：避免空流返回无意义的 `CommandStackResult`

#### 3.5 `play_music` 简化

```python
async def play_music(self, query: str) -> str:
```

- 成功播放且有 macros：返回 `""`（不打扰 Ghost）
- 成功播放但无 macros：返回 `CommandUtil.observe("正在播放...需要编排舞蹈吗？")`
- 错误（not-found / 数据不完整）：返回 `CommandUtil.observe(错误信息)`
- `_choreo_task` 字段保留但不再被 `play_music`/`pause_music`/`resume_music` 创建
- 流程：`_stop_current()` → `self._cache.lookup(query)` → 校验字段 → `self._sound.play_sound(path)`
- `WakenState` 注册为 `PyCommand(blocking=False)`

#### 3.6 `context_messages` 暴露 macros

在 `Music.context_messages()` 中，当 `_current_song` 有 `macros` 时追加：

```python
macros = self._current_song.get("macros", [])
if macros:
    parts.append(f"可用舞蹈: {', '.join(macros)}")
```

Ghost 通过 `context_messages` 被动感知当前歌曲有哪些预编排 macro，无需额外查询命令。

#### 3.7 `download_music` 完成钩子

在 `_do_download`（`music.py:622`）中，歌曲缓存就绪后：

```python
macro_hint = ""
if not song.get("macros"):
    macro_hint = " 要为这首歌编排舞蹈吗？请使用 choreograph(query='...', name='...') 开始编排。"

CommandUtil.send_input_signal(
    f"歌曲已就绪: '{song['title']} - {song['artist']}'"
    f"（BPM={song['bpm']}，{song['duration_s']}秒）。"
    f"使用 play_music(query='{query}') 播放。{macro_hint}",
    description=f"music_ready:{query}",
)
```

#### 3.8 `stop_music` / `pause_music` / `resume_music` 边界

- `stop_music`：调用 `_stop_current()` → 取消 `_choreo_task`（如有）+ `stop_sound()` + 清空 `_current_song`
- `pause_music`：只暂停音频（`self._sound.pause_sound()`），不控制 macro
- `resume_music`：只恢复音频（`self._sound.resume_sound()`），不创建 `_choreo_task`

**边界接受**：Ghost 通过 `run_macro` 启动的 macro 运行在 MOSS command stack 中，`Music` 类拿不到 task 句柄，无法直接取消。`stop_music` 只保证音乐停止，macro 可能继续执行到完。这是当前架构下的已知限制。

#### 3.9 完整调用链路

**场景 A：新歌下载 → 编排**
1. 用户：`播放周杰伦晴天`
2. Ghost：`download_music("周杰伦晴天")`
3. 系统：下载完成，发送 signal "已下载《晴天》... 要为这首歌编排舞蹈吗？"
4. 用户：编排
5. Ghost：`choreograph(query="周杰伦晴天", name="晴天_v1")`
6. 系统：预绑定 `晴天_v1 → bvid`，返回 Observe（编排规则 prompt）
7. Ghost 生成 CTML
8. Ghost：`save_macro(name="晴天_v1", ctml__=..., mode="dry")`
9. 系统：保存 `.ctml` 文件（关联已存在）

**场景 B：播放并跳舞**
1. 用户：`播放周杰伦晴天并跳舞`
2. Ghost 从 `context_messages` 看到：可用舞蹈: `晴天_v1`
3. Ghost 输出两个 CTML（`run_macro` 可以紧接在 `play_music` 之后）：
   ```xml
   <play_music query="周杰伦晴天"/>
   <run_macro name="晴天_v1"/>
   ```
4. `play_music` 播放音频（非阻塞）
5. `run_macro` 启动 macro 执行（非阻塞）
6. 音乐与编舞并行

**场景 C：只播放不跳舞**
1. 用户：`播放周杰伦晴天`
2. Ghost：`play_music("周杰伦晴天")`
3. 系统：只播放音乐，不触发任何编舞

**场景 D：编排后立刻执行（mode=run）**
1. Ghost：`choreograph(query="周杰伦晴天", name="晴天_v1")`
2. 系统：返回 Observe
3. Ghost 生成 CTML
4. Ghost：`save_macro(name="晴天_v1", ctml__=..., mode="run")`
5. 系统：保存 `.ctml` 并立即开始执行 macro（不等 Ghost 再发 `run_macro`）

#### 3.10 `_gen_rich_choreography_prompt` refinements *(2026-06-13)*

实机测试发现 prompt 存在多个问题，逐一修复：

**3.10.1 移除 `emotion`，只用 `dance`**

`emotion` 命令的 docstring 没有时长信息，Ghost 无法做时间预算。且 `emotion` 是瞬间姿态定格，与 `dance` 的持续律动语义重叠，容易让 Ghost 在两种动作间反复切换导致天线乱甩。改为只用 `dance`，dance 命令的 docstring 已标注每个动作的精确秒数。

Prompt 中所有 emotion/emoji 相关内容已移除，编排原则从 6 条精简为 5 条。

**3.10.2 重构为多通道并行演出框架**

原来以"动作语义"开头、"两类物理动作"定调，导致 LLM 认为只有 reachy_mini 身体是"核心"，RGB/机械臂/机器狗是课外附加。LLM 会忽略并行通道，只输出身体动作。

改为"可用输出通道（各通道并行执行，互不阻塞）"，四个 Channel 并列：
- Channel 1: reachy_mini 身体动作（主力通道，消耗时间）
- Channel 2: RGB 灯光（并行通道，不消耗时间）
- Channel 3: jetarm 机械臂（并行通道，不消耗时间）
- Channel 4: xgo 机器狗（并行通道，不消耗时间）

编排原则第 2 条明确："四个通道全部要编排内容"。

**3.10.3 head_move/antennas_move 与 dance 的冲突**

根因：`dance` 接管全身包括头部，head_move/antennas_move 紧挨 dance 会被立即覆盖，导致天线乱甩。

修复：
- head_move/antennas_move 从"叠加在 dance 空隙里"改为"仅在无 dance 的段落使用（前奏、尾奏、sleep 留白处）"
- 明确原因：dance 接管全身包括头部，紧挨的 head_move 会被立即覆盖
- dance 密集的段落不用 head_move/antennas_move，靠 dance 自身表现力
- 使用时给足够的 duration 和前后 sleep
- 移除"覆盖 1~2 小节"歧义表述

**3.10.4 `play_music` observe 角色修正**

无 macro 时的 observe：`"需要我帮你编排吗？"` → `"请询问用户是否需要编排。"`
Observe 的接收者是 LLM，不是用户。旧文案让 LLM 自己决定要不要编排，新文案明确指示 LLM 去问用户。

**3.10.5 时间预算双向检查**

原来只警告"超过"：`如果计算结果远超 {duration_s}s，说明 dance 或 sleep 太多了。` 导致 Ghost 过度保守，dance 太少，歌没播完编舞就结束了。

改为双向：
- 总和 < 歌曲时长 → dance 太少或 sleep 不够，加 dance 或补末尾 sleep
- 总和 > 歌曲时长 → dance 太多或 sleep 太多，删减
- 要求显式求和：所有 dance 秒数 + 所有 sleep 秒数 = 总时长
- 明确末尾 sleep 收尾

### Phase 4: Verification & Close-out *(completed)*

- Unit tests for `MacroRepository` — completed (28 cases)
- `save_macro` dry mode tests — completed (3 cases)
- `save_macro` run mode tests — completed (5 cases)
- `run_macro` validation tests — completed (2 cases: malformed body, empty body)
- `SongCache.add_macro` / `remove_macro` 持久化测试 — completed (8 cases)
- `choreograph` 测试 — completed (3 cases: prompt/pre-bind/unknown song)
- `context_messages` macros 测试 — completed (3 cases)
- `pause_music` / `resume_music` 简化测试 — completed (2 cases)
- `play_music` 简化测试 — completed (2 cases: returns str, no _choreo_task)
- Auto choreography 相关测试 — removed (18 cases: pick/mood/pools/auto_choreo)
- `choreograph` → `save_macro` → `run_macro` 端到端集成测试 — skipped（依赖 Ghost/LLM、Bilibili API、音频播放等环境，适合在真实环境中手工验证）
- `save_macro` CDATA → child elements — corrected (no framework changes needed; `DeltaIsCommandTokensElement` already captures child elements, same as `sample` primitive)
- Update this FEATURE.md frontmatter: `status: in-progress` → `completed`
- Test totals: 42 macro + 34 music = **76 passed**

## Rejected Alternatives

### Custom CTML executor with `xml.etree.ElementTree`

Initial design proposed `CTMLPlaybookExecutor` that parsed CTML tags manually and dispatched
them via `runtime.execute_command()`. **Rejected** because MOSS already provides `MOSShell.parse_text_to_tasks()`,
which compiles raw CTML into `CommandTask`s natively. A custom executor would duplicate framework logic
and break when CTML semantics evolve.

### `gen_ctml` wrapper command

A convenience command that returned an observe prompt instructing Ghost to generate CTML and wrap it in `save_macro`.
**Rejected** because it was unnecessary indirection — Ghost can call `save_macro` directly once the primitive is available.

### Topic + Signal distributed choreography

User's initial idea: play music → broadcast a topic → each body part consumes the topic independently.
**Rejected** because distributed decision-making lacks global coordination, time-window aggregation is lossy,
and signals still accumulate in conversation context.

### `<gen_ctml>` raw block capture

Initial design assumed a custom tag would be intercepted before execution.
**Rejected** because the `ctml__` delta mechanism (used by `sample` primitive) already
captures child elements as `CommandToken` streams — no custom tag needed.
Early versions of this feature incorrectly used CDATA; corrected in 2026-06-14.

### `get_choreo_prompt` getter-style naming

最初考虑用 `get_choreo_prompt` 作为编排命令名。**Rejected** 因为 getter 语义不符合命令式交互。改用动词语义 `choreograph`，与 `play_music`、`download_music` 保持一致。

### Ghost 手动调用 `link_song_macro` 做二次关联

最初考虑 `save_macro` 后 Ghost 再显式调用 `link_song_macro(query, macro_name)` 建立关联。**Rejected** 因为增加了一次不必要的 LLM 往返。改为 `choreograph(query, name)` 入参即决定绑定，`save_macro` 只需使用同名即可，无需感知 Music 领域。

## Implementation Notes

- `.ctml` parsing: split on `^---\s*$` regex to extract YAML frontmatter, remainder is raw CTML text.
- Filename sanitisation: `re.sub(r"[^\w\-.\s]+", "_", name)`, collapse underscores, strip ends.
- `save_macro` child elements are captured by the framework's `DeltaIsCommandTokensElement` (same mechanism as `sample` primitive) — SAX validates XML well-formedness, child commands are NOT executed independently.
- `run_macro` validates the CTML body via `shell.parse_text_to_command_tokens()` before creating `CommandStackResult`. Malformed bodies (unquoted attrs, unbalanced tags) return error strings. This catches manually-edited or otherwise corrupt `.ctml` files.
- `run_macro` returns `CommandStackResult(_generate())` where `_generate()` yields tasks from `shell.parse_text_to_tasks(body)` (full body loaded from `.ctml`).
- `save_macro mode="run"` streaming pattern: `_tee_contents()` tees the `ctml__` token stream — content goes to `body_parts` for save, strings go to `parse_text_to_tasks` for lazy task generation. `CommandStackResult`'s `callback` triggers save after all tasks complete. Peek first token to detect empty stream.
- `parse_text_to_tasks` internally uses an async queue pipeline (`_token_queue` → consumer → `_task_queue`), so tasks are produced incrementally as tokens stream in, enabling "边输出边执行".
- No `list_macro` command needed — `run_macro`'s error message lists available macros when a name is not found.
- `choreograph`、`play_music`、`download_music` 通过 `CommandUtil.observe()` 直接返回 Observe（`always_observe` 框架有 bug 不生效）。
- `choreograph` 的预绑定机制：即使 Ghost 最终未调用 `save_macro`，`SongCache` 中也会留下一个 dangling macro name。这是可接受的，因为 `list_macros` 是从 `MacroRepository` 读取 `.ctml` 文件，而 `SongCache` 的 `macros` 列表仅用于 `context_messages` 提示。不一致时 `context_messages` 可能提示一个尚未保存的 macro name，Ghost 调用 `run_macro` 会收到 "not found" 错误并看到真正可用的 macros。
