---
created: 2026-08-06
depends: []
description: main_channel 的 say 命令被放进 <moss_dynamic> 而非 <moss_static>，根因是框架把 say 的
  doc 传成函数导致 CommandMeta.dynamic=True。本 workstream 探索两种修复路径（改框架重建 wheel vs 项目内同名覆盖），结论采用项目内方案：StaticSaySpeechChannelModule
  子类覆盖，不改框架。
milestone: null
priority: P2
status: in-progress
status_note: T1 已落地（speech_static.py + T1 落地记录）；T2 已落地（channels.py 换挂载点 + T2 落地记录）；T3a/T3b 已落地（模块级单测 + 全链路回归，各带落地记录）；T3c 人类执行中（2026-08-06，起 moss-repl 目测 prompt 渲染）；T4 待做
title: Say Command Static — 从 moss_dynamic 归位到 moss_static
updated: '2026-08-06'
---

# Say Command Static — 从 moss_dynamic 归位到 moss_static

> Use `moss features set-status say-command-static <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

用户观察到主通道 `<__main__>` 的 `say` 命令在 shell prompt 里落在 `<moss_dynamic>` 区块而不是
`<moss_static>`。`say` 的命令说明本应稳定（参数描述 + 音色表），不该占每轮刷新的动态区块——
`say_doc` 里真正随轮变化的只有「当前音色/声音状态」两行，这一段实时信息仍有价值，不打算全删。

本 workstream 是**探索型**：先定位 static/dynamic 分区的机制与 `say` 落 dynamic 的根因，
再对比「改框架」与「项目内覆盖」两条路，结论是不改框架、在项目内实现。最终方案把原 `say_doc`
拆成两件事：**稳定接口归 static**（schema、音色全量表、CTML 提示、参数语义），**实时状态作为
一行短 context message 留 dynamic**（当前 voice 值 + 当前 tone，见 K4）。
T1（`speech_static.py`）已落地，T2 换挂载点、T3 验证、T4 收尾待做。

## Design Index

- **框架机制**：`ghoshell_moss`（MOSShell 源 `~/projects/ghosts/MOSShell/`，项目经
  `dependencies/ghoshell_moss-0.1.0b0-py3-none-any.whl` 消费）
  - `core/ctml/v1_0/prompts.py` — `make_interfaces` / `make_static_block` / `make_dynamic_block`
  - `core/concepts/command.py` — `PyCommand` 的 `_is_dynamic_itf` 推导
  - `core/speech/speech_module.py` — `say_doc` 函数（dynamic 根因）
  - `core/py_channel.py` — `_own_commands()` 模块命令合并顺序（项目内覆盖可行性的依据）
- **挂载点**：`.moss_ws/src/MOSS/manifests/channels.py` — `main.with_module(SpeechChannelModule())`
- **项目落地位**：`src/framework/channels/speech_static.py`（新建）+ channels.py 换一行

## Key Decisions

### K1. static/dynamic 分区的机制（探索结论）

`<moss_static>` / `<moss_dynamic>` 两个区块由 shell 调 `make_static_messages` /
`make_dynamic_messages` 生成（`ctml_shell.py`、`interpreter.py`），实际过滤在
`make_interfaces(channel_meta, dynamic=..., sustain=...)`（`prompts.py:16-52`）：

```python
elif cmd_meta.dynamic and not dynamic:
    continue   # static 块只保留 non-dynamic 命令
elif not cmd_meta.dynamic and not sustain:
    continue   # dynamic 块只保留 dynamic 命令（非 virtual 通道 sustain=False）
```

- `make_static_block` → `interface_message(dynamic=False, sustain=True)`（只显示 non-dynamic）
- `make_dynamic_block` → `interface_message(dynamic=True, sustain=self.virtual)`
  （非 virtual 通道只显示 dynamic；virtual 通道全量进 dynamic、无 static）

**一个命令要么进 static 要么进 dynamic，二选一，纯由 `CommandMeta.dynamic` 决定。**

### K2. say 为什么被标记 dynamic（根因）

`CommandMeta.dynamic` 不是手写的，而是 `PyCommand.__init__` 推导的
（`command.py:600-602`）：

```python
self._is_dynamic_itf = (
    callable(self._interface_or_fn) or callable(doc) or callable(available) or callable(comments)
)
```

只要 `doc`/`interface`/`available`/`comments` 有一个是**可调用对象**，命令即 dynamic。
`speech_module.py` 的 `build_say_command` 恰好把 doc 传成了函数（`say_doc`，`speech_module.py:91-150`）：

```python
def say_doc() -> str:
    current_voice = tts.get_voice()      # 实时读当前声音状态
    current_tone = tts.current_tone()    # 实时读当前音色
    ...
return PyCommand(say, doc=say_doc, partial=say_partial)
```

`say_doc` 每次调用读 `tts.get_voice()` / `tts.current_tone()`，说明随运行时音色/声音状态变化，
框架据此判 dynamic，进 `<moss_dynamic>`（带 `refreshed="..."` 每轮/过期重生成，
`refresh_meta()` 只对 dynamic 命令重建 meta，`command.py:633-634`）。

**结论：`say` 落 dynamic 是框架有意设计（doc 依赖活状态），不是 bug。要它进 static，
就必须让它的 doc 不再是 callable。**

### K3. 方案 A（改框架）— 已评估，不采用

改 `MOSShell/src/ghoshell_moss/core/speech/speech_module.py`，把 `say_doc` 从函数改成
静态字符串（去掉实时 voice/tone 两行，保留音色表）。然后 `uv build` 重建 wheel →
覆盖 `dependencies/` → 重装 venv。

**不采用的原因**：
- 跨项目改动：动的是共享框架（MOSShell），影响所有消费它的项目；
- 重建 wheel + 重装 ~13 个 venv（根 `.venv` + 各 app venv），步骤重；
- `say_doc` 的「实时音色」信息对其它项目可能是需要的，框架级改动是一刀切。

### K4. 方案 B（项目内覆盖）— 采用

在项目里写 `SpeechChannelModule` 的子类 `StaticSaySpeechChannelModule`，复用框架
`super().on_startup()`（真实 TTS 逻辑原样），只把构建出的 `say` 换成**静态 doc 的同名命令**、
复用框架的 `partial`（TTS 流式逻辑）。`channels.py` 里 `main.with_module(...)` 换成子类。

**机制**：子类在 `on_startup()` 里先 `await super().on_startup()`（框架构建真实 say 并存入
`self._own_commands`），再把 `self._own_commands["say"]` 替换为静态 doc 的同名命令。module 的
`own_commands()` 返回 `self._own_commands`，替换即时生效——**不依赖 main_state 合并顺序**。
（`_own_commands()` 的合并顺序本身是 main_state 优先、module 缺名补位，`py_channel.py:766-784`；
若走「注册到 main_state」那条路也能覆盖，但 partial 要绕一圈才能拿到，不如模块侧就地替换，见 R1。）

**为什么这样就是 static**：新命令 doc 是字符串 → `callable(doc)=False` →
`_is_dynamic_itf=False` → `_generate_meta` 里 `meta.dynamic=False`（`command.py:700`）→
static 过滤放行 → 进 `<moss_static>`。且 `is_dynamic()=False` 后 `refresh_meta()` 不再重算
（`command.py:633-634`），meta 一次性缓存，不会中途变回 dynamic。

**实时状态不丢**：子类额外覆盖 `get_context_messages()`（`states_channel.py:59`），每轮返回一行
短消息「当前声音状态 + 当前音色」，经 `py_channel.py:707-716` 收集、渲染在 `<moss_dynamic>` 的
`<context>` 里（`prompts.py:142-160`；static block 不含 context，`prompts.py:101-119`）。
`get_voice()`/`current_tone()` 是进程内 getter，每轮成本极低。

**接受的代价**：
1. 子类访问框架模块私有属性 `self._own_commands`（轻微耦合，框架改名需跟随）；
2. `<moss_dynamic>` 仍保留一行实时状态 context（每轮刷新）——这是刻意保留，接口本身已归 static。

### K5. 排掉的思路（弯路，留给下个 incarnation）

- **给 `PyCommand` 传 `meta=CommandMeta(dynamic=False, ...)`**：不行——`is_dynamic()`
  返回的是推导出的 `_is_dynamic_itf`，与传入的 meta 无关；且 dynamic 命令 `refresh_meta()`
  会用 `_generate_meta()` 重建 meta 把 `dynamic` 改回 True。
- **`CommandWrapper.wrap` 换 meta**：不行——wrap 的 meta 只服务 name()/available，
  `meta()` 走 `meta_func` 仍返回原命令的 dynamic meta。
- **`visible=False` 隐藏**：能把 say 藏掉，但目标不是隐藏而是归 static。
- **项目里重写整个 say 实现**（含 partial 的 TTS 流式）走 public 契约：可行但重复框架逻辑
  ~30 行，有漂移风险；不如复用框架 factory 的 partial（K4 已覆盖）。

## Research Trail（调研路径，2026-08-06 逐行核实）

### R1. 框架侧代码位置与机制

- `speech_module.py:91-110` — `say_doc()` 闭包读 `tts.get_voice()` / `tts.current_tone()`
  → dynamic 根因；`voice_schema`（来自 `tts.get_info()`）与 `tones` 是静态配置。
- `speech_module.py:112-140` — `say_partial`：全部 TTS 流式逻辑（`new_batch` →
  `new_tts_stream` → 后台 `feed` → `commit`）。**这是必须复用的部分。**
- `speech_module.py:142-145` — `say` func 只有「校验 SpeechStream + `await chunks__.say()`」，
  4 行，可安全重声明。
- `command.py:600-602` — `_is_dynamic_itf = callable(interface|doc|available|comments)`。
- `command.py:637-641` — `PyCommand.partial` 是公开属性 → 框架原命令的 `.partial` 可直接取。
- `command.py:479` — `.func` 只在 `CommandWrapper` 上公开；`PyCommand`/`CliCommand` 不公开
  → func 走重声明，不碰私有 `._func`。
- `command.py:700` — `meta.dynamic = self._is_dynamic_itf`；doc 为字符串 → `False` → 进 static。
- `py_channel.py:766-784` — `_own_commands()` 合并顺序：`main_state.own_commands()` 优先，
  module 仅在 `if name not in commands` 补位。**但方案 B 实际机制是模块侧改自身
  `self._own_commands`，不依赖该合并顺序**（K4 的 main_state 描述是另一条可行路径，
  非本方案采用的那条）。

### R2. 落地计划草图 bug（落地前必须修）

原草图：

```python
say = self._own_commands.get("say")   # 外层
async def say(chunks__, ...): ...     # 内层同名函数 —— 遮蔽外层
self._own_commands["say"] = PyCommand(say, ..., partial=say.partial)  # say.partial → AttributeError
```

- `partial=say.partial` 里 `say` 指向内层新声明的纯函数，没有 `.partial` 属性。
- 已修正：外层改名 `say_cmd = self._own_commands["say"]`，`partial=say_cmd.partial`（框架原
  `say_partial`）。见上方「落地计划」。

### R3. 测试基建（已确认可复用，不重搭）

- `tests/audio/test_patched_tts_speech.py` — `PatchedTTSSpeech(player=MagicMock(), tts=MagicMock())`
  范式，TTSSpeech 可用 mock 驱动。
- `src/framework/audio/patched_tts_speech.py` — `PatchedTTSSpeech(BaseTTSSpeech)` 是 TTSSpeech
  实例 → `say` 命令可被真实构建。
- `ghoshell_moss.core.ctml.ctml_shell_test`（`core/ctml/shell/ctml_shell.py:679`）— 真实 CTML
  全链路 harness，可喂 `<say>...</say>`。
- **mock 需覆盖全生命周期**：起 shell 跑 `async with shell` 时，teardown 的
  `BaseTTSSpeech.close()` 会 `await tts.close()`（`stream_tts_speech.py:224`）——mock TTS/player
  必须把 `close` 也配成 `AsyncMock`，只配 `start`/`clear` 会在 shell 退出时抛
  `TypeError: object MagicMock can't be used in 'await' expression`（T1 验证踩到）。
- **pytest-asyncio 是 STRICT 模式**（`--asyncio-mode` 默认 strict，非 auto）：顶层
  `async def test_*` 必须显式 `@pytest.mark.asyncio`，否则报「async def functions are not
  natively supported」（T3a 落地踩到）。

### R4. 实时状态的落点：context message（2026-08-06 增补）

- `states_channel.py:59` — `ChannelModule.get_context_messages() -> list[Message]`，模块可挂
  上下文消息（可选钩子，默认返回 `[]`）。
- `py_channel.py:707-716` — `_get_context_messages()` 每轮收集 main_state + 各 module +
  current_state 的 context 消息；`_wrap_messages`（144-160）接受 `Message` 或 `str`。
- `prompts.py:142-160` — context 消息渲染在 dynamic block 的 `<context>...</context>`；
  `make_static_block`（101-119）不含 context → 实时状态必然留在 `<moss_dynamic>`。
- 与动态命令对比：context 是消息不是命令，不新增命令面，模型被动可见；每轮刷新仅一次进程内
  `get_voice()`/`current_tone()`，无 I/O。

## Implementation Notes

### 落地计划（T1 已按此落地，见 `src/framework/channels/speech_static.py`）

**1. 新建 `src/framework/channels/speech_static.py`**：

```python
import json

from ghoshell_moss.contracts.speech import TTSSpeech, SpeechStream
from ghoshell_moss.core.concepts.command import PyCommand
from ghoshell_moss.core.speech import SpeechChannelModule
from ghoshell_moss.message import Message


class StaticSaySpeechChannelModule(SpeechChannelModule):
    async def on_startup(self) -> None:
        await super().on_startup()                      # 框架真实 say + content 构建
        say_cmd = self._own_commands.get("say")
        if say_cmd is None:
            return
        # voice_schema / tones 是静态配置，构建时取一次；实时状态单独走 get_context_messages
        info = self._speech.tts().get_info()
        doc = f"...静态 doc：voice schema + 音色全量表..."
        async def say(chunks__, voice=None, as_default=False, tone=""):
            if not isinstance(chunks__, SpeechStream):
                raise ValueError("System error: Chunks is not prepared")
            await chunks__.say()
        # 复用框架 partial（say_partial，TTS 流式逻辑全在里面）+ 重声明 func
        #（PyCommand 无公开 .func，只有 CommandWrapper 有；重声明仅 4 行，public 契约优先）
        self._own_commands["say"] = PyCommand(
            say, name="say", doc=doc, partial=say_cmd.partial,
        )

    async def get_context_messages(self) -> list[Message]:
        speech = self._speech
        if speech is None or not isinstance(speech, TTSSpeech):
            return []
        tts = speech.tts()
        return [Message.new(tag="").with_content(
            f"当前声音状态: {json.dumps(tts.get_voice(), ensure_ascii=False)}；"
            f"当前音色: `{tts.current_tone()}`"
        )]
```

**2. `.moss_ws/src/MOSS/manifests/channels.py` 换一行**：

```python
from framework.channels.speech_static import StaticSaySpeechChannelModule
main.with_module(StaticSaySpeechChannelModule())   # 替代 SpeechChannelModule()
```

### 验证思路

- 程序化验证：`main.children()` 拿主通道后，`get_own_command("say").meta().dynamic == False`；
  或直接看 shell 生成的 `<moss_static>` 里出现 `async def say(...)`、`<moss_dynamic>` 不再有。
- 实时状态 context：shell 生成 `<moss_dynamic>` 的 `<context>` 里出现「当前声音状态…当前音色…」。
- 回归：`<say>内容</say>` 仍能正常 TTS（partial 复用框架，行为不变）。

### 未决

- 方案 B 依赖框架私有属性 `_own_commands`。若将来框架把 `say_doc` 改为静态（或暴露配置），
  此 workstream 的覆盖应退役，回到框架原厂行为。
- 已知限制（接受）：长会话里模型用 `as_default` 改默认音色后、历史被压缩，静态 doc 不再显示
  当前音色 → 模型可能不知道新默认。缓解：模型可显式传 voice/tone；目前接受。

## Task Breakdown（T0–T4）

> 进度：T0 ✅ · T1 ✅ · T2 ✅ · T3a ✅ · T3b ✅ · T3c ⏳（人类执行中） · T4 未动。

**T0 · 修方案（决策）** ✅
- 修正草图 shadowing bug（见 R2）；静态 doc 保留清单已定（voice schema + 音色全量表 + CTML 提示
  + 参数语义），实时状态走 `get_context_messages()`（见 K4 / R4）。

**T1 · 实现 `src/framework/channels/speech_static.py`**（新建）✅ 已落地 2026-08-06
- T1a. 静态 doc helper：以框架 `say_doc()`（`speech_module.py:91-110`）为模板，删掉
  「你当前的声音状态是…」/「当前的音色是…」两行动态行；`voice_schema` 用
  `json.dumps(info.voice_schema, ensure_ascii=False, indent=0)`，音色表遍历 `info.tones`
  拼 `` `tone`: description `` 列表。构建时取一次，不含实时 voice/tone。
- T1b. `StaticSaySpeechChannelModule(SpeechChannelModule)`：`on_startup` → `await super().on_startup()`
  → `say_cmd = self._own_commands.get("say")`（`None` 则 return，天然覆盖非 TTS 分支）→
  静态 doc + 重声明 func + `say_cmd.partial` 重建同名 PyCommand 替换进 `self._own_commands["say"]`。
- T1c. 覆盖 `get_context_messages()`：`self._speech` 为空或非 `TTSSpeech` 返回 `[]`；否则返回
  一行「当前声音状态 + 当前音色」消息。

**T1 落地记录（与落地代码同 commit）**
- 与计划一致；唯一结构偏差：静态 doc 提取为模块级函数 `build_static_say_doc(tts)`（T1a 独立成
  helper，可单测）。
- 验证（真实 shell + `PatchedTTSSpeech` + mock TTS，`new_ctml_shell(main_channel=main,
  speech=speech)` + `main.with_module(module)`）：
  - TTSSpeech 注入：`say_cmd.is_dynamic()==False`、`.meta().dynamic==False`、`.partial is not None`
    （复用框架 say_partial）；静态 doc 无「当前声音状态/当前音色」行、含完整音色表；
    `get_context_messages()` 返回含「当前声音状态 + 当前音色」。
  - NullSpeech / 纯 Speech（非 TTS）：不构建 say（`say_cmd is None` 早退）、context 返回 `[]`，
    swap 为空操作。
- T2 前运行时仍是框架原厂 dynamic 行为（模块未挂载，符合预期）。

**T2 · 换挂载点**：`.moss_ws/src/MOSS/manifests/channels.py:38`，import + `SpeechChannelModule()`
→ `StaticSaySpeechChannelModule()`。module `name()` 仍 `"speech"`，无其它 manifest/IoC 改动。

**T2 落地记录（与落地代码同 commit）** ✅ 已落地 2026-08-06
- `channels.py:20` — `from framework.channels.speech_static import StaticSaySpeechChannelModule`（替换
  `from ghoshell_moss.core.speech import SpeechChannelModule`，后者在本文件已无引用）；
  `channels.py:38` — `main.with_module(StaticSaySpeechChannelModule())`。
- 验证：`PYTHONPATH=".moss_ws/src:src" .venv/bin/python` 导入 manifest，
  `main.modules()` 仅一个模块、键仍 `"speech"`、值类为 `StaticSaySpeechChannelModule`
  （module `name()` 未变，无其它 manifest/IoC 改动）。
- 回归：`tests/framework_channels/test_speech_static.py` 5 用例全绿。
- 注意：模块 `on_startup()` 是 shell 生命周期钩子，静态 import 不触发；
  `own_commands()` 里出现 `say`、以及 prompt 中 `say` 真进 `<moss_static>` 属 T3 验证范畴。

**T3 · 验证（三档）**
- T3a. 模块级单测（`tests/framework_channels/`，与 editor 测试同层）✅ 已落地 2026-08-06：
  `tests/framework_channels/test_speech_static.py`（5 用例，`tests/framework_channels/` 全绿 67 过）。
  **必须起 shell**——`new_ctml_shell(speech=<mock TTSSpeech>)` 注入 TTS（shell 注册进 IoC，
  `ctml_shell.py:246-253`；**无 speech 注入时落 `NullSpeech`，模块不构建 say，swap 成空操作**）。
  断言 `module.own_commands()["say"].is_dynamic() == False`、`.meta().dynamic == False`、
  `.partial is not None`；`get_context_messages()` 返回含「当前声音状态/当前音色」的消息。
  mock TTS 需配好 `get_info`（`voice_schema`/`tones` 须可 JSON 序列化，否则 `super().on_startup()`
  的 `json.dumps(voice_schema)` 就抛）、`get_voice`、`current_tone` 的 return_value
  （参考 `tests/audio/test_patched_tts_speech.py` 的 mock 范式）。
- T3b. 回归全链路：`ctml_shell_test` 喂 `<say>内容</say>`，断言走 partial、TTS mock 被调用
  （行为不变）。`ctml_shell_test` 无 speech 参数，同样要注入——用
  `builder=lambda shell: shell.container.set(Speech, mock_tts_speech)`（shell 的
  `_speech_context_manager` 会回落到 `get(Speech)`，`ctml_shell.py:246-253`）。

**T3b 落地记录（与落地代码同 commit）** ✅ 已落地 2026-08-06
- `tests/framework_channels/test_speech_static.py` 新增 `test_say_full_chain_drives_tts` +
  `_make_full_chain_speech()` mock helper；`ctml_shell_test(main=main, ctml='<say>hello world</say>',
  builder=...)` 全链路喂 CTML。
- 断言三条，覆盖「行为不变」：
  1. `tts.new_batch.assert_called_once()` —— 走 partial（框架 say_partial 里 `new_batch(voice,tone)`）。
  2. `player.wait_play_done.assert_awaited_once()` —— func 的 `chunks__.say()` 走到真实
     `SpeechStream.say()`（start_synthesis → start_play → play loop → wait_play_done）。
  3. `batch.feed` 收到文本（`asyncio.sleep(0.05)` 后拼接 feed 参数断言含「hello world」）。
- mock 要点（T3b 独有，T3a 的 mock 范式不够）：batch 的 `start/close/wait_done` 须为 AsyncMock、
  `items()` 须返回空异步生成器（play loop 立即完成）；player 的 `start/close/clear/wait_play_done`
  须为 AsyncMock。`feed`/`commit`/`new_batch` 同步 MagicMock 即可。
- 稳定性：连续 10 次运行无 flake（所有 mock await 即时返回，feed 任务在 teardown 前同一轮 event
  loop 跑完，无竞态）。`tests/framework_channels/` 全绿 68 过（67 + T3b 新增 1）。
- T3c. 运行时：起 shell runtime（`moss-repl` / 项目惯用入口）看 prompt 里 `say` 出现在
  `<moss_static>`、从 `<moss_dynamic>` 消失。**人类执行**——`moss-repl` 是交互式 TUI，
  且需真实 TTS 环境（Volcengine/reachy），agent 无法非交互驱动目测。⏳ 执行中 2026-08-06，
  由人类确认；对照标准：
  1. `<moss_static>` 的 `__main__` 命令面里出现 `async def say(...)`（含静态 doc 的音色表）；
  2. `<moss_dynamic>` 不再有 say 的命令接口；
  3. `<moss_dynamic>` 的 `<context>` 里有「当前声音状态…当前音色…」一行。
  （命令级契约 T3a 已验证 `is_dynamic()==False`；此项是肉眼确认渲染结果。）

**T4 · 收尾**：更新 FEATURE（status、落地结果）、`moss features set-status say-command-static <status> -m "..."`。