---
created: 2026-07-16
depends: []
description: 把 moshi 课程存储做实为正式资源体系公民（IoC 注册 + locator 消费 + put/delete）， 资源寻址全走 workspace，不再手工拼
  path。
milestone: null
priority: P1
status: completed
status_note: storage 做实(put/delete/locator)+ 寻址全走 workspace + host 注册验证通过, 36 真链路测试绿
title: Course Resource Storage
updated: '2026-07-16'
---

# Course Resource Storage

> Use `moss features set-status course-resource-storage <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

moshi 的 `CourseResourceStorage` 继承了 `ResourceStorage` 契约，却是个空壳：
`put()`/`delete()` 抛 `NotImplementedError`，没被 IoC 注册，也无法经 locator 消费。
一次半途重构（`__init__` 从 `assets_dir: Path` 改为 `course_storage: Storage`）
留下断裂：5 处 `self._assets_dir` 悬空、`main.py` 的取用路径走
`container.force_fetch(CourseResourceStorage)`（注册的 storage 只在 ResourceRegistry，
不在容器按具体类型索引）且回退分支被注释 → 运行时返回 None，全断。

目标：把它真正做实为 `local_audio`/`local_video` 同级的正式资源存储——
host 侧注册后可被 resource_server / ghost 经 `moshi-course://` locator 消费；
同时所有资源寻址（课程 + states）改走 `matrix.workspace` / `matrix.cell_workspace`，
不再手工拼 path。

## Design Index

- 实现方案：`/Users/wangshiqi/.claude/plans/serene-petting-clarke.md`（本次执行计划）
- 参考实现：`src/framework/resources/local_audio.py`（put/delete/factory 范式）

## Key Decisions

- **做实而非删除抽象。** 初判「抽象是空壳，应删掉继承改普通类」被否决：
  空壳的正解是填满（注册 + locator + put/delete），不是退回裸类。资源体系的价值
  在于 host/其他 app 能经统一 locator 消费课程，删了就失去这个能力。

- **storage 搬到 `src/framework/resources/course.py`（共享包）。** 因为 mode
  `show_moshi` 跑在 host 进程，而 storage 原在 app 的 `src/`（独立 venv、进程隔离），
  host import 不到就无法注册。`local_audio`/`local_video` 正因住在共享的
  `framework.resources` 才能被 mode 注册 —— 课程存储照此。

- **put/delete = 课程主体增删；局部编辑另论。** 资源级契约方法承载课程主体的
  增/删；课程内单文件的局部编辑（write_file / SEARCH-REPLACE edit）是另一层次，
  本次 bespoke 方法暂留 storage 不动。

- **写通道不从注册表取 storage。** `ResourceRegistry` 无「取回具体 storage 实例」
  的 API（只有 `get(locator)`/`list_infos`/`help`/`usage`），bespoke 写方法无法经
  注册表触达。故 moshi app 沿用 `audio_importer` 范式：直接构造 storage 对象。

- **寻址全走 workspace，底层转 Path 收口在构造处。** 课程走
  `matrix.workspace.assets().sub_storage("moshi_courses")`，states 走
  `matrix.cell_workspace.root().sub_storage("states")`。`Storage` 契约无
  iterdir/glob，`scan()` 需 `.abspath()` 转 pathlib —— 这一次转换收口在 storage
  构造处，不散落。

## Implementation Notes

- `matrix.cell_workspace` 是 property，返回 Workspace，root = app 自身目录；
  `Workspace` 无 `sub_storage`，须 `.root().sub_storage(...)`。
- `matrix.workspace.assets()` = 全局 `.moss_ws/assets/`，host 与 app 共享同一磁盘目录，
  所以 app 直接构造的 storage 与 host 注册的 storage 指向同一批课程文件。
- 后续 workstream：把局部文件编辑抽成通用「文件修改 channel」，moshi 只声明
  哪些文件可改（用户 2026-07-16 提出的方向，独立立项）。