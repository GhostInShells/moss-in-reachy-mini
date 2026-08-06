---
created: 2026-08-05
depends:
- generic-file-edit-channel
- edit-file-read-before-write
- moshi-stateful-channel
description: 废弃 moshi 内嵌的 FileEditor(read/edit/append/write + 乐观锁)，全量换 MOSShell file_editor
  契约（view/create/str_replace/insert/undo_edit）。文件编辑能力以 channel 形式挂 ghost 层 main channel（与
  desktop_chan 并列），moshi 只负责在 load_course 后经 context message 暴露课程 md 的绝对路径。编辑=框架能力，
  什么可编辑=课程领域，两轴解耦。
priority: P2
status: in-progress
status_note: '代码侧 T1-T11 已完成。T12 实机验证由人类在真机执行（AI 不代执行）：
  host runtime(show_moshi mode) + moshi app + 真实 ghost 会话，验跨进程编辑 + K8 context
  刷新 + undo。前提: Reachy Mini 守护进程已在跑(58098), host 未启动。人类验证通过后
  `moss features set-status file-editor-ghost-channel completed` 关闭。'
title: File Editor Ghost Channel — 全量换 MOSShell file_editor，挂 ghost 层 main channel
updated: '2026-08-06'
---

# File Editor Ghost Channel

> Use `moss features set-status file-editor-ghost-channel <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

当前课程文件编辑能力硬编码在 moshi app 内：`framework/file_editor.py`
（`FileEditor(root)`，read/edit/append/write + SEARCH/REPLACE + 乐观锁）被 moshi 的
`edit_file/read_file/extend_file/write_file` 命令直接调用。问题：

1. **编辑机制是 app 私有**，任何其他 app / 场景想要编辑文件都要重造一份。
2. **动词集弱**：无 view_range、无 insert、无 undo；编辑模型契约是 SEARCH/REPLACE 块，
   与 Anthropic text_editor 血统（str_replace/insert/undo_edit）不是一个先验。
3. **与 MOSShell 分叉**：上游 `ghoshell_moss` 已交付完整 file_editor（契约 + vendored
   openhands-aci 引擎 + channel，53 测试全绿），本地 0.1.0b0 没有，重造是第二次造轮子。

本 workstream 全量换用 MOSShell file_editor，并把编辑能力上提到 **ghost 层 main channel**
（host 进程），moshi 退化为「课程领域导演」：只声明什么可编辑（context message 绝对路径），
不碰编辑实现。

**关键架构事实**：moshi app 是独立进程（`matrix.provide_channel`），file_editor channel
跑在 host 进程的 main channel。host/app 共享同一批磁盘课程文件（`workspace.assets()`
下 `moshi_courses/`），绝对路径跨进程稳定 —— 这是「moshi 报路径、host 编辑」可行的前提。

## Design Index

- **上游实现**：MOSShell `src/ghoshell_moss/` 的 `contracts/file_editor.py` +
  `core/file_editor/` + `channels/file_editor_channel.py`（FEATURE.md 见 MOSShell
  `.ai_partners/features/workstreams/2026/07/file-editor-contract`，53 测试全绿）
- **vendoring 先例**：`framework/desktop/`（同因本地 ghoshell_moss 缺模块，搬运 +
  `on_bootstrap` 挂 main，见 `ground-editor-integration.md` 结论三）
- **挂载点**：`.moss_ws/src/MOSS/modes/show_moshi/channels.py` — `main.import_channels(desktop_chan, ...)`
- **被取代**：`framework/file_editor.py` + `framework/channels/text_edit.py`
  （text_edit 的 SEARCH/REPLACE 解析仅当仍有调用方时保留，否则删除）
- **相关 workstream**：
  - `generic-file-edit-channel` — 旧 pin 模型（build_editor_channel），零调用方已删，
    其 `exclude=COURSE.md` / 跨进程信号经验可复用
  - `edit-file-read-before-write` — 现状 FileEditor 来源，本 workstream 取代它

## Key Decisions

### K1. 全量换 MOSShell file_editor，不渐进兼容

采用 `view/create/str_replace/insert/undo_edit` 五动词契约 + `DefaultFileEditor`
（vendored OHEditor）。删 `framework/file_editor.py` 的 read/edit/append/write 路径。
**不做兼容 shim** —— moshi 命令面整体重写，旧命令删干净，避免两套编辑语义共存。

### K2. 编辑 channel 挂 ghost 层 main channel，moshi 不暴露编辑命令

`show_moshi/channels.py` 里与 `desktop_chan` 并列挂载（mode 的 `__main__` channel 即
ghost 层）。moshi 删 `edit_file/read_file/extend_file/write_file` 四命令及其 SEARCH/
REPLACE 纪律、乐观锁处理、`_precheck_meta_write`。

**挂载范围拍板：mode 级（show_moshi）**，与 desktop_chan 一致。理由：文件编辑是
moshi 备课场景的能力，非全机必装；将来真要全局再提 `MOSS/manifests/channels.py`。
用 `build_file_editor_channel` IoC factory（`container.get(FileEditor) or
DefaultFileEditor()` 兜底），零 provider 也能跑。

### K3. moshi 用 context message 暴露课程 md 绝对路径（编辑边界 = 引导，非强制）

`load_course` / `create_course` 后，moshi 的 authoring context 注入一条
「可编辑文件」清单，内容是 **绝对路径**（file_editor 要求绝对路径，相对路径直接报错）：

```
【可编辑文件】(file_editor 命令的 path 参数用绝对路径)
  /abs/.../moshi_courses/<course>/COURSE.md
  /abs/.../moshi_courses/<course>/01-all.md  ← 第1章「...」
  ...
```

替换现有 `moshi_editable`（只列相对文件名）。

**明确接受的取舍**：file_editor 契约**无空间边界**（workspace_root 只做相对路径
hint），因此「可编辑集 ⊆ 课程目录」退化为模型纪律而非强制约束。ghost 理论上可编辑
任意绝对路径。信任模型 + context 引导；若要强制边界，将来接 Grounds（`ground-editor-
integration.md` 结论二的「同一 pin 集两面」），不在本 workstream。

### K4. 乐观锁 / read-before-write 丢弃 → 接受 last-write-wins

旧 `StaleFileError`（read 记 mtime，edit/append 比对）是 D4 刻意设计：人类会边 AI
边手动改课程文件。file_editor 的 str_replace 每次现读现换、无 stale 检测。

**接受**：并发编辑由「model 先 view 后 str_replace + 唯一性匹配」兜住（str_replace
对 old_str 唯一性强制校验，多命中直接报错，能暴露「世界变了」）。人类手动编辑与 AI
编辑的时序竞争（last-write-wins）在备课场景可接受。若未来痛感明显，在 channel 外层
组合一个 stale 检查 wrapper（不加进契约）。

### K5. 动词映射

| 旧 moshi | 新 file_editor | 备注 |
|---|---|---|
| `read_file` | `view` | 返回 `cat -n` 带行号 —— 对模型更好，行号喂 insert |
| `edit_file`（SEARCH/REPLACE 块） | `str_replace`（text__ 包 JSON `{old_str,new_str}`） | **模型纪律重写**（K7） |
| `extend_file`（追加） | `insert`（`insert_line` = 末尾行号） | 需先 view 拿行数；无独立 append |
| `write_file`（整写覆盖） | **缺口** | 无覆盖动词；create 拒已存在 |

**write_file 整写覆盖拍板：暂不提供。** 场景仅「新课脚手架整正文」，而建课走
`create_course`（CourseResourceStorage 脚手架，不经 editor）。真出现整写需求时用
view 拿全文 + str_replace 全量替换（token 贵但正确），或未来给契约加 write 动词。

### K6. COURSE.md 纳入可编辑清单，无 precheck 护栏（风险与章节对等）

旧 `_precheck_meta_write` 在写 COURSE.md 前校验 frontmatter 完整性 / description
非空，随编辑命令一并删除（T5）。初稿曾把 COURSE.md 排除出清单（对齐
generic-file-edit-channel 的 `exclude=COURSE.md`），理由「元数据承重，变更走
create_course 脚手架」——但实测推翻：**COURSE.md 的 body（大纲/素材索引/角色音色/
表演提示）是备课主内容，必须可迭代**（真实课程素材索引仍是占位符），而 create_course
拒绝已存在课程、也不存在任何暴露 `put()` 的命令，「变更走脚手架」不成立。且章节文件
同样以 `---` frontmatter 开头、本就可被 file_editor str_replace——frontmatter 风险与
COURSE.md 完全对等，排除不对称。

**拍板：COURSE.md 进「可编辑文件」清单，绝对路径列出，无 precheck 护栏**，与章节
同风险同信任。若未来坏 frontmatter 痛感明显，在 ghost 层 file_editor 外层组合
precheck_content wrapper（不进契约）。

### K7. 模型纪律从 SEARCH/REPLACE 改写为通用描述，不硬编码编辑器命令（T8 修订）

authoring.md 的「写文件纪律」段 + 相关引用从「SEARCH/REPLACE 块 + CDATA 包 +
edit_file/read_file 命令名」改写为**通用描述**：不写任何具体编辑器命令名
（view/create/str_replace/insert/undo_edit 均不进文档），只保留课程领域行为纪律——
落盘前置、可编辑文件清单（绝对路径，来自 context 的【可编辑文件】）、编辑目标二分类
（章节正文 / COURSE.md 元数据，替换目标逐字复制来源）、写入三明治、报错处理、status
维护。**具体用哪个命令由 ghost 看 file_editor channel 暴露的命令签名自行决定**——
编辑器契约是框架知识，channel 反射已把命令面喂给模型，文档重复列举只会随上游漂移。
随 rewrite 一并删除已废弃语义：COURSE.md 预检保护（K6）、read-before-write/乐观锁
（K4）。**这是模型侧真实行为变化**，必须 dogfood 验收（K11）。

### K8. Context 新鲜度：moshi 注入的章节正文在外部编辑后必须每轮重读

现状 `edit_file` 写后调 `_refresh_course()` 刷新 `current_course/current_chapter`。
全量换后编辑走 file_editor channel，**moshi 没有写后钩子** —— 若不处理，ghost 编辑后
moshi 注入的 `<moshi_chapter>` / `<moshi_overview>` 仍是旧内容，模型会照着旧文讲。

**拍板：moshi 的 `_overview` / `_detail`（以及章节索引）每轮从磁盘重读**（课程是
小 md 文件，代价可忽略），而非复用缓存的 `CourseResourceInfo`。这样无论谁编辑，
下一轮 context 必是磁盘最新投影。`_refresh_course` 保留给 load_course / 切课。

## Implementation Notes

### Vendoring（沿 `framework/desktop/` 先例）

本地 `ghoshell_moss 0.1.0b0` 无 file_editor 模块（两码已分叉）。搬运到
`src/framework/editor/`：

```
src/framework/editor/
├── __init__.py            # 公开 editor_chan + build/new_file_editor_channel + 契约类型
├── contracts_file_editor.py   # 拷 MOSShell contracts/file_editor.py（无 MOSS import，verbatim）
├── _openhands/            # 拷 MOSShell core/file_editor/_openhands/（stdlib 零依赖）
│   ├── editor.py / encoding.py / exceptions.py / history.py / results.py
│   ├── config.py / prompts.py / UPSTREAM.md / LICENSE
├── _default.py            # DefaultFileEditor（OHEditor + 异常转译）
└── channel.py             # 仿 framework/desktop/channel.py：
                           #   模块级 shell channel + on_bootstrap(_bootstrap_editor) +
                           #   内部 build_file_editor_channel → as_channel
```

上游同步：MOSShell `file-editor-contract` FEATURE.md 的 UPSTREAM.md 记录 commit SHA；
每次上游升级主动拉 patch（K2 姿态）。

### T1 落地记录（2026-08-05）

非显然发现，接手的下个 incarnation 直接吃：

1. **`new_channel()` 实际返回 `PyChannel`** — MRO 是 `PyChannel → PrimeChannel →
   BaseStateChannel → StatefulChannel → MutableChannel → Channel`。所以
   `new_file_editor_channel(editor)` 的产物自带 `build` + `on_bootstrap`，模块级
   shell + command adoption 方案可行（不必另造 MutableChannel）。
2. **adoption 机制** — bootstrap 里 `built = build_file_editor_channel(...)(container)`
   产一个已注册五动词的 channel，然后 `built.build.own_commands()` 枚举 Command 对象、
   `dst.build.add_command(cmd)` 迁入壳。`add_command` 内部 `name = name or command.name()`
   且存 key 用 `command.name()`——名字/闭包（editor 引用）原样保留。
3. **`contracts_file_editor.py` 无 MOSS import** — 契约只依赖 stdlib（abc/dataclasses/
   pathlib），「改 import 路径」在本文件不适用，verbatim 拷贝。仅把 docstring 里指向
   实现的引用改为 `framework.editor._default.DefaultFileEditor`。
4. **`_openhands/` verbatim 保持** — 遵守 UPSTREAM.md drift 协议，即使其 docstring 里
   `ghoshell_moss.contracts.file_editor` 引用在本地已 stale，也不修（保未来 diff 干净）。
5. **异常转译（T1 实测）**：str_replace 非唯一匹配 → `FileValidationError`（IS-A
   FileEditorError，上游设计，verbatim 一致）；view 目录/相对路径/create 已存在 →
   `ParameterInvalidError`；undo 无历史 → `NoEditHistoryError`。vendor 类型
   （ToolError/CLIResult）不出 `_default.py` 边界。
6. **bootstrap 依赖 Matrix** — `editor_chan.materialize(bare Container())` 会因
   `force_fetch(Matrix)` 抛 KeyError（与 desktop 一致，真运行时由 Host 绑 Matrix）。
   验证 adoption 时直接调 `_adopt_commands(editor_chan, built)`，绕开 materialize。
7. **验证入口** — `uv run --project . python -c "..."` 是规范入口
   （`PYTHONPATH=src:.venv/.../.venv/bin/python` 亦可）。

T1 交付：`src/framework/editor/` 全目录（__init__ + contracts_file_editor + _default +
_openhands + channel）。验证通过：模块可导入、五动词实例化、channel 零 provider 兜底、
adoption 五命令齐全。**T2（搬测试）未做**，留待下一任务。

### T7 落地记录（2026-08-06）

非显然发现，接手的下个 incarnation 直接吃：

1. **每轮重读不走全量 scan** — 加 `CourseResourceStorage.read_course(name)`：只解析
   当前课程目录，**不写缓存索引**（区别于 scan 的 `_scan_course`）。实现方式是抽出纯
   解析 `_parse_course()`（frontmatter + 章节），`_scan_course` 与 `read_course` 共用，
   两条路径解析保证一致。
2. **ctx 顺序不可依赖** — PyChannel 的 `_get_context_messages` 用 `asyncio.gather`
   并发跑 base + state 两级 context，moshi 若在 base `_context_messages` 刷新
   `current_course` 再让 state ctx 读，存在竞态。故 `_overview`/`_detail`/
   `_chapters_index`/`_editable_manifest` 各自调用 `_fresh_course()` 自足重读，
   不依赖任何写前序钩子。
3. **回退策略** — `_fresh_course()` 磁盘读失败（目录消失/解析坏）时回退缓存
   `current_course`：不让 context 凭空消失，保持连续性。
4. **`_refresh_course` 接线** — load_course/next_chapter/jump_chapter 开头调用，
   使切课/切章时章节列表与选择基于磁盘最新投影（外部新增章节文件也能推进到）。
   加载后课程消失的守卫分支已加（返回「已不存在」而非越界）。
5. **位置计算** — ctx 方法内改用 `enumerate` 直接对 fresh 章节列表编号，不再依赖
   `_chapter_pos`（它读缓存 `current_course`，只保留给 next/jump 的返回文案用）。

### T10 落地记录（2026-08-06）

1. **FileEditError 已成 course 领域异常** — 唯一存活调用方是 `course.py`（写通道预检/
   建课/建章校验，7 处 raise），且 `test_course_write.py` 早已 `from framework.resources.
   course import FileEditError`（course.py 就是它的出口）。故不「保留 text_edit 壳」，
   直接把类移入 course.py 并加入 `__all__`，`text_edit.py` 整删。这符合 text_edit 模块
   头注释「依赖方向：领域 → 通用」——现在反了，异常归领域。
2. **file_editor.py 零 import 直接删** — T5 删 moshi 四命令后，`framework/file_editor.py`
   无任何存活引用（全仓 grep 干净），无需搬测试（test_file_editor.py T9 已删）。
3. **text_edit 剩余函数全孤儿** — `match_sections`/`parse_search_replace_block`/
   `_split_frontmatter` 只被 file_editor.py 用，随两文件删除一起消失，无移植。
4. **grep 残留注意** — `framework/editor/` 里的 `text_editor`（Anthropic 血统，带 r）
   是 vendored 新代码的合法引用，与删除的 `text_edit`（无 r）无关，勿误杀。

### T11 落地记录（2026-08-06）— dogfood 真实备课流

非显然发现，接手的下个 incarnation 直接吃：

1. **狗粮验证在真实挂载 + 真实 bootstrap 上全通** — 四会话七步：
   - `main.children()` 含 `file_editor`（show_moshi 挂载生效）
   - shell runtime materialize → `_bootstrap_editor` → `force_fetch(Matrix)` →
     `build_file_editor_channel` → `_adopt_commands` 五命令进壳
   - 单 `<_>` 会话内 view→str_replace→insert→undo→undo，共享 undo 历史，文件复原
   - str_replace + insert 中间态落盘正确；create 新章节文件正确
   - 非唯一 old_str（`①` 多命中 32 行）→ FileValidationError（K4 唯一性兜底真实验证）
   - 全程操作课程文件**副本**（shutil.copy 到 tmp），真实 `moshi_courses/` 未动
2. **bootstrap 需要 Matrix 类型合法实例** — `_bootstrap_editor` 的
   `container.force_fetch(Matrix)` 对 container.set 做 `isinstance(instance, Matrix)`
   严格校验，Matrix 是抽象类（~28 抽象成员），裸 stub 会被 TypeError 拒绝。
   狗粮脚本用最小 Matrix 子类 stub（全部抽象方法置空）让 force_fetch 通过。
   生产路径由 Host 绑真 Matrix，无此问题。
3. **`ctml_shell_test` 对 adopted PyChannel 的坑** — 直接 `ctml_shell_test(editor_chan,
   ...)`（不带 builder 注入 Matrix）时，fresh shell 无法跑 `_bootstrap_editor`，命令
   map 里 `file_editor` 空壳 → "command not found"。必须在 `builder` 回调里
   `shell.container.set(Matrix, stub)`，让 shell 自己 materialize 子树。
   这是测试工具对 shell channel 的局限，非生产 bug。
4. **undo 历史是 per-editor-instance** — 每个 `ctml_shell_test` 新建 shell → 新
   `DefaultFileEditor` → undo 历史不跨调用。狗粮必须把整个流程放进单次 `<_>` scope
   验证 undo（对齐生产里 ghost 单 interpreter 会话内连发命令）。FEATURE.md K4/verbatim
   一致：一个 editor 实例 = 一份 undo 历史。
5. **模型侧 K7 验收（五动词英文报错恢复手感）仍悬置** — 集成侧已验证，但「真实模型
   拿到报错后能否自行恢复」需要真实 ghost 会话喂真实 context 才能验收，属已知未决，
   不阻塞关闭。真出现痛感时按 已知未决 列表处理。

### T12 实机验证（2026-08-06 新增）

> **执行主体：人类（真机实测）。** 本任务需在真实机器人/桌面环境执行，由人类工程师完成，
> AI 不代执行。下面步骤是给人类执行者的操作清单；验证通过后由人类执行
> `moss features set-status file-editor-ghost-channel completed` 关闭 feature。

集成侧（T11）已用「真实挂载 + 真实 bootstrap + 真实课程文件副本」验证命令流，
但 host/app 跨进程 + 真实 ghost 会话仍未验。T12 在真实 runtime 上走一遍：

**前提**（实测环境：Reachy Mini 桌面守护进程已在跑，host runtime 未启动）
- 启动 host：`moss-repl --mode show_moshi`（或 `moss-as-mcp` + 连接），show_moshi
  bringup 会拉起 `ui/moshi`、`ui/reflex`、`bodies/reachy_mini` 等全套 app
- 若 bringup 未自动起 moshi：`moss apps start ui/moshi`

**步骤**
1. host 起来后确认 ghost 层 main channel 含 file_editor 五命令（
   `moss --mode show_moshi manifests channels` 只显示 `__main__` 头，用 MCP/CTML
   `<file_editor:...>` 或程序化 `main.children()` 确认）
2. ghost 调 `moshi:load_course <真实课程>` → 检查 authoring context 的
   【可编辑文件】清单含绝对路径（COURSE.md + 各章节）
3. 真实会话中 `file_editor:view` 读章节 → `str_replace` 改一处台词 →
   验证：磁盘文件变更 + 下一轮 moshi context 反映新内容（K8 运行时验收）
4. `file_editor:insert` 加一行 → `undo_edit` 回滚，验证 undo 在真实会话可用
5. 跨进程确认：编辑走 host main channel，moshi app（独立进程）context 每轮
   从磁盘重读可见新投影 —— 这是「moshi 报路径、host 编辑」的架构前提
6. 收尾：恢复课程文件原状（undo 或手动），不污染真实课程资产

**验证标准**
- 真实 ghost 会话中【可编辑文件】清单含绝对路径
- file_editor 命令在 host 进程生效、落盘
- 编辑后 moshi 下一轮 context 是磁盘最新投影（K8）
- undo 在真实会话可用，课程文件最终复原

**风险/注意**
- show_moshi bringup 拉起全套 app（audio_capture/listener/vision/ai_eye/棋盘…），
  实机会话需机器人 + 桌面可用；若只想验编辑链路，可临时改 bringup 只起
  `ui/moshi` + 必需项
- 真实会话喂真实 context 给模型，顺带验收 K7 遗留：五动词英文报错的模型侧
  恢复手感（已知未决，T12 是它最接近的一次机会）

### 挂载代码

```python
# .moss_ws/src/MOSS/modes/show_moshi/channels.py
from framework.editor import editor_chan
main.import_channels(desktop_chan, editor_chan)
```

`editor_chan` 仿 desktop：模块级空壳（name/description）+ `on_bootstrap` 里
`container.force_fetch(Matrix)` → `build_file_editor_channel(...)(container)`（factory
产五动词 channel）→ `_adopt_commands` 迁命令进壳（T1 落地记录 #2）。

### moshi 改动清单

- 删命令：`edit_file / read_file / extend_file / write_file` 及 `_precheck_meta_write`、
  `StaleFileError` 分支、`_editor` property、`_editable_manifest`（换绝对路径版）。
- 保留：`load_course / create_course / create_chapter / next_chapter / jump_chapter`、
  四状态机、`_refresh_course`（只服务切课/切章）。
- 新增：`_editable_manifest` 输出绝对路径（`course_dir(name) / fname`）。
- 改：`_overview` / `_detail` 每轮从磁盘重读（K8）。
- 改：`states/authoring.md` 写文件纪律段（K7）。

### 测试

- 搬运侧：MOSShell 契约 45 测试 + channel 8 测试直接带过来（`tests/framework_channels/`
  或 editor 子目录），改名 `test_editor_contract.py` 等，验证 vendoring 无走样。
- moshi 侧：`test_state_machine.py` 现有 edit_file/read_file 测试改写为「编辑走
  file_editor channel + moshi context 暴露绝对路径」的集成测试；新增「外部编辑后
  下一轮 context 刷新」用例（K8）。
- 删除：`tests/framework_channels/test_file_editor.py`（测旧 FileEditor，随实现删）。

### 已知未决 / 待 dogfood

- K5 write_file 整写场景真出现时，评估给契约加 write 动词还是 str_replace 全量。
- str_replace 的 JSON-in-text__ 与 CDATA 包 `]]>` 冲撞率（MOSShell K16 已知隐患）。
- 五动词英文报错在真实模型侧的恢复手感（K7 验收）。
- 若将来要强制编辑边界：接 Grounds（同一 pin 集两面），file_editor 契约不动。
- 当 ghoshell_moss 发布含 file_editor 的版本时，vendored 拷贝换依赖升级（同 desktop）。

## Task Breakdown

11 个任务按依赖序编号 T1→T11（会话内 Task 列表同构，本表是持久副本）。每个任务是
一个可独立验证的提交边界；「依赖」= 前置任务，编号即执行顺序。原 Delivery 清单已并入。

| # | 任务 | 依赖 | 验证 |
|---|---|---|---|
| T1 ✓ | vendor `src/framework/editor/`（契约 + _openhands + _default + channel，沿 `framework/desktop/` 先例） | — | 模块可导入，五动词可实例化 |
| T2 ✓ | 搬运 MOSShell file_editor 测试（契约 45 + channel 8），改名 `test_editor_contract.py` 等 | T1 | `uv run pytest tests/framework_channels/test_editor_*` 全绿（53 全绿） |
| T3 ✓ | `editor_chan` 模块级壳 + `on_bootstrap`（`force_fetch(Matrix)` → `build_file_editor_channel` → `_adopt_commands` 迁命令进壳，见 T1 落地记录 #2） | T1 | 零 provider 可跑（实测：兜底 DefaultFileEditor，空壳→五命令） |
| T4 ✓ | `show_moshi/channels.py` 挂 `editor_chan`（与 `desktop_chan` 并列，K2） | T3 | 程序化验证：`main.children()` 含 file_editor + materialize(Matrix stub) 后五动词全现（注：CLI `manifests channels` 只显示 __main__ 头、不列子通道命令） |
| T5 ✓ | moshi 删 `edit_file/read_file/extend_file/write_file` + `_precheck_meta_write`/StaleFileError/`_editor`（K1） | T4 | 旧命令删净，无调用方 |
| T6 ✓ | `_editable_manifest` 换绝对路径清单（K3/K6：COURSE.md 纳入，无 precheck 护栏） | T5 | context 注入 `/abs/.../moshi_courses/<course>/COURSE.md` + 各章节 `<fname>` |
| T7 ✓ | `_overview`/`_detail` 每轮磁盘重读（K8）；`_refresh_course` 只服务切课/切章 | T5 | 外部编辑后下一轮 context 是磁盘最新投影（read_course 单课重读；3 个 K8 用例验证） |
| T8 ✓ | authoring.md 写文件纪律改写为通用描述，不硬编码编辑器命令（K7 修订） | T5 | grep 无 SEARCH/REPLACE/edit_file 残留（已 CLEAN） |
| T9 ✓ | moshi 状态机测试改写为「编辑走 channel + context 绝对路径」集成测试 + 新增 context 新鲜度用例 | T5,T6,T7 | moshi 71 passed（含 3 个 K8 用例）、editor 53 passed、framework_channels 62 passed；`test_file_editor.py` 已删除 |
| T10 ✓ | 清理孤儿代码：删 `framework/file_editor.py`；`text_edit.py` 无调用方则删 | T5 | grep 无残留引用；framework_channels 62 passed、moshi 71 passed |
| T11 ✓ | dogfood 真实备课流（view → str_replace → insert → undo） | T3,T4,T5,T6,T7,T8,T9,T10 | 四会话七步全通（见 T11 落地记录） |
| T12 | 实机验证（**人类执行**）：host runtime（show_moshi mode）+ moshi app + 真实 ghost 会话 | T3,T4,T11 | 真实会话编辑走通 + K8 context 刷新 + undo 回滚；人类验证后 `moss features set-status file-editor-ghost-channel completed` |