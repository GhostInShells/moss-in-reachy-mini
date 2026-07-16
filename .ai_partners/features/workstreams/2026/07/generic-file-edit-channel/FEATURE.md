---
title: Generic File Edit Channel
status: draft
priority: P2
created: 2026-07-16
updated: 2026-07-16
depends: []
milestone:
description: >-
  app 无关的可复用文件编辑 channel 工厂：任何 MOSS app 声明「暴露哪些文件」，
  channel 提供统一 read/write/edit（SEARCH/REPLACE），清单本身即边界。
---

# Generic File Edit Channel

> Use `moss features set-status generic-file-edit-channel <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

moshi 备课态的文件编辑能力原本硬编码在 app 里：`main.py` 的 `write_course_file` /
`edit_course_file` 把通用编辑机制（SEARCH/REPLACE 解析、0/多命中报错 UX、读→改→写
编排、原文视图注入）和 course 领域（rescan/reload、白名单、脚手架）搅在一起。
这套编辑机制与 course 无关——任何 MOSS app（笔记、配置、剧本）都会想要「把一批文件
暴露给 AI 编辑」的能力。本 workstream 把通用机制抽成一个 `import_channels` 可挂载的
可复用子 channel，让 app 只需声明暴露哪些文件即可获得统一的 read/write/edit。

## Design Index

- 通用文本编辑机制：`src/framework/channels/text_edit.py`
- channel 工厂：`src/framework/channels/file_edit.py`
- 真链路测试：`tests/framework_channels/test_file_edit.py`

## Key Decisions

- **不做强约束，清单即边界。** channel 不做 glob 白名单硬拦、不强制写前校验。app 通过
  `FileProvider`（`() -> Sequence[EditableFile]`）声明「暴露哪些文件」，provider 现取，
  AI 只能碰清单里的文件。app 若要校验，在 `EditableFile.write` 里自行做（抛
  `FileEditError` 即报错），channel 不代劳。
- **抽象基类 `EditableFile`（name + read + write），app 继承实现，不强依赖 Storage。**
  让任意后端（pathlib、MOSS Storage、内存）都能实现，channel 与存储解耦。
- **app 特有的写后动作走可选 `post_write(name) -> str|Awaitable[str]` 回调。**
  rescan/reload、领域结构报告等留给 app；channel 只负责编辑机制本身。回调缺省时
  write_file 退化为报节结构（`section_titles`）。
- **依赖方向理顺：领域 → 通用。** 通用文本编辑机制从 `course.py` 迁到
  `framework.channels.text_edit`，`course.py` 反向 import；`CourseWriteError` 保留为
  `FileEditError` 的领域别名，`main.py` 等既有 import 零改动。
- **本轮只建 channel，不接 moshi。** moshi 的 main.py 正被 `moshi-stateful-channel`
  (P1) 改写，现在动会撞车。接入（把 write/edit_course_file 换成
  `import_channels(build_file_edit_channel(...))`）留待协调后单独做。

## Implementation Notes

- `context_messages`（`inject_source=True` 缺省）注入清单内每个文件的全量磁盘原文
  ——edit 的 SEARCH 段必须与磁盘字节逐字一致，故注入原文而非渲染视图；改文件后下轮
  重取自动反映新内容。等价于 moshi 旧的 `_source_view`。
- **不做 create/delete。** 建删是 app 领域（如 course 的 `create_course` 脚手架），
  留给 app 自己的命令。
- 测试用真磁盘的 `DiskFile`（读写 tmp_path 真文件），无内部 mock；channel 端到端走
  `test_channel` 真 CTML 管线。edit 的 SEARCH/REPLACE 块含 `<`，CTML 里必须 CDATA 包裹。
- 合并期 pytest 若同时收集主项目 `tests/` 与 moshi app 的 `tests/` 会因同名 package
  命名空间冲突报 ModuleNotFoundError；两套本就该分开跑（moshi 是独立 app 项目）。
