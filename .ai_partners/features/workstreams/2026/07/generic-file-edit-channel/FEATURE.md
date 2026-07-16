---
title: Generic File Edit Channel
status: in_progress
priority: P2
created: 2026-07-16
updated: 2026-07-16
depends: []
milestone:
description: >-
  app 无关的可复用文件编辑 channel 工厂：pin 模型声明可编辑范围
  （pin 单文件 / pin_dir 整目录），channel 提供统一 read/write/edit/create
  （SEARCH/REPLACE），pinned 集本身即边界。moshi 备课态经「不过大脑」
  command signal 远程 pin/unpin，跨进程声明可编辑课程文件。
---

# Generic File Edit Channel

> Use `moss features set-status generic-file-edit-channel <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

moshi 备课态的文件编辑能力原本硬编码在 app 里：`main.py` 的 `write_course_file` /
`edit_course_file` / `create_course` 把通用编辑机制（SEARCH/REPLACE 解析、0/多命中报错
UX、读→改→写编排、原文视图注入）和 course 领域（rescan/reload、白名单、脚手架）搅在
一起。这套编辑机制与 course 无关——任何 MOSS app（笔记、配置、剧本）都会想要「把一批
文件暴露给 AI 编辑」的能力。本 workstream 把通用机制抽成一个 `import_channels` 可挂载的
可复用子 channel，让 app 只需声明可编辑范围即可获得统一的 read/write/edit/create。

## Design Index

- 通用文本编辑机制：`src/framework/channels/text_edit.py`
- channel 工厂：`src/framework/channels/editor.py`
- 真链路测试：`tests/framework_channels/test_editor.py`
- mode 注册：`.moss_ws/src/MOSS/modes/show_moshi/channels.py`
- command nucleus 注册：`.moss_ws/src/MOSS/modes/show_moshi/nuclei.py`
- moshi 信号发射：`.moss_ws/apps/ui/moshi/main.py`（`build_moshi_channel` 的 pin/unpin 钩子）
- Ground × Editor 集成认知：[ground-editor-integration.md](ground-editor-integration.md)
  —— 与 MOSShell Desktop/Ground 体系的对照结论：不做 ChannelModule、同一 pin 集的
  读写两面、desktop 代码可直接搬但 channel 壳自己写。

## Key Decisions

- **pin 模型，pinned 集即边界。** 可编辑约束完全闭合在 channel 内部：channel 维护
  `pinned_files`（显式单文件）+ `pinned_dirs`（整目录，含 exclude）两张注册表，只有 pin
  进来的文件才能 read/write/edit。上游只发 `pin` / `pin_dir` / `unpin` 声明范围，不传
  provider、不跨进程持有对象引用。
  - **为什么弃 provider 模型**：moshi app 跑在独立进程，通用 channel 注册在 host 进程，
    provider / post_write 回调跨不了进程。pin 模型只靠 CTML 信号声明边界，天然跨进程。
- **`pin_dir` 覆盖目录内（含日后新建）全部文件，`exclude` 排除 basename。** course 目录
  整体可编辑，`COURSE.md`（元数据，`COURSE_META_FILENAME`）排除在外——不走 AI 逐字编辑。
- **`unpin` 三态**：name 命中单文件 → 移除该文件；name 命中目录 → 移除该目录；name 为空
  → 清空全部。moshi 只按目录名精确 unpin（`unpin name="moshi_courses/<course>"`），
  **绝不发空名清场**——pinned 集是所有来源共享的单一注册表，空名会清掉别的来源的 pin。
- **`create_file` 建完自动 pin 自己。** 从零建文件走通用 channel，建后立即可写，无需再 pin。
- **抽象基类 `EditableFile`（name + read + write）+ `FileResolver`（name → EditableFile）。**
  `WorkspaceFileResolver` 把 name 当作某根目录下相对路径解析，做路径穿越防护（拒 `..` /
  绝对路径），root 支持 late-bind（bootstrap 期 `set_root`）。任意后端可继承实现，channel
  与存储解耦。
- **context 注入可编辑清单（文件名），不注入正文。** 只给态势感知「哪些文件可改」，正文
  靠 `read_file` 按需拉取——避免上下文膨胀，也不与上游业务的正文投影重复。`inject_source=
  False` 可完全关闭。
- **app 特有写后动作走可选 `post_write(name) -> str|Awaitable[str]` 回调。** rescan/reload、
  领域结构报告留给 app；channel 只负责编辑机制。缺省时 write_file 退化为报节结构。
- **依赖方向理顺：领域 → 通用。** 通用文本编辑机制在 `framework.channels.text_edit`，
  `course.py` 反向 import `FileEditError`。旧 `CourseWriteError` 别名与逐字编辑门面
  （`read_file`/`write_file`/`_resolve_file`）一并删除——不做兼容 shim；`course.py`
  只保留资源级 `put`/`delete`、写前预检 `precheck_content`、脚手架建课 `create_course`。

## moshi 接入（设计 C：不过大脑 command signal）

- moshi 侧删掉 `write_course_file` / `edit_course_file` 命令与 `_source_view` 原文注入
  （逐字编辑移交 host editor channel）；`create_course` 命令保留——建课是 course 领域
  脚手架，非通用文件创建，挂在 default + authoring 两态。authoring 态另加行为纪律 context。
- **进/出 authoring 态、切课时发「不过大脑」command signal**（`new_command_signal` →
  CommandNucleus 转 command_only 冲动 → host 动作环直接执 CTML，跳过 LLM）：
  - `authoring.startup`（在场且有 course）→ `<editor:pin_dir name="moshi_courses/<c>" exclude="COURSE.md" />`
  - `authoring.close` → `<editor:unpin name="moshi_courses/<c>" />`
  - `load_course`（authoring 在场）→ 先 unpin 旧课目录，再 pin_dir 新课目录（切课干净）
  - 非 authoring 态 load → 不动 pin（可编辑范围只在备课态声明）
- **CommandNucleus 注册缺口（关键开关）**：`show_moshi/nuclei.py` 原只有 `AudioNucleusMeta`，
  未注册的 signal 名会被 Mindflow 静默丢弃。补 `CommandNucleusMeta()` 后 pin 信号才抵达。
- pin 的 name 用 assets 相对路径 `moshi_courses/<course>`，与 host `WorkspaceFileResolver`
  根（`workspace.assets()`）对齐——host/app 各持句柄指向同一批磁盘课程文件。

## Implementation Notes

- 测试用真磁盘的 `WorkspaceFileResolver`（根锚 tmp_path），pin/pin_dir/read_file/write_file/
  edit_file/create_file 全走真文件系统，无内部 mock；channel 端到端走 `test_channel` 真 CTML
  管线。edit 的 SEARCH/REPLACE 块含 `<`，CTML 里必须 CDATA 包裹。
- moshi 状态机测试（`test_state_machine.py`）注入 `signals.append` 替身捕获 pin/unpin CTML
  文案与时机（真发 zenoh 不可测），断言进/出备课态、切课的信号序列。
- 合并期 pytest 若同时收集主项目 `tests/` 与 moshi app 的 `tests/` 会因同名 package 命名
  空间冲突报 ModuleNotFoundError；两套本就该分开跑（moshi 是独立 app 项目）。
