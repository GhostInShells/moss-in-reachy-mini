---
created: 2026-08-08
depends: []
description: course 资源依赖注入落地：resources 声明挂 COURSE.md frontmatter（纯 locator 列表）， moshi
  channel 读取 + 校验 + 注入【当前 course 资源】，否决 resource_channel 联动。 本次只搭架子，不迁移具体 course。
milestone: null
priority: P2
status: in-progress
status_note: 搭架子+首批course迁移+jsonl description补全+export/import描述随bundle流转+建课模板v2四小节版均完成(97→100测试全绿)。配置开关落地:course_meta_template
  ConfigType(v2默认/legacy可切)控制建课模板,legacy模板course_meta.md从git恢复;资源机制不切(天然向后兼容)。术语 course 替换完成(2026-08-08)
title: Course Resources Injection
updated: '2026-08-08'
---

# Course Resources Injection

> Use `moss features set-status course-resources-injection <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

course-md-bootstrap-protocol 决策 #6 原定：资源移出 COURSE.md → `course.resources.yml`（纯 locator 列表），
经 resource_channel topic 注入上下文（load_course publish → resource_channel 订阅持有 → context 注入）。

用户拍板简化（2026-08-08）：**不接 resource_channel 联动，由 moshi channel 自己读 yml + 校验 + 注入**。
资源移出后 moshi 是唯一消费者，跨 app 的 publish/subscribe 协议对纯 locator 列表是过度工程。

随后再次拍板（2026-08-08）：**resources 不进独立 yml，直接挂 COURSE.md frontmatter**。
比独立文件更简——复用 `CourseMeta`/扫描/`read_course`/`_fresh_course` 解析路径，资源声明随 course 解析
自动流转；frontmatter 剥离后不进正文（模型默认不可见），由 moshi 显式披露。【当前 course 资源】。

**本次范围 = 搭架子**：机制落地（moshi 读 frontmatter resources → 校验 → 注入）+ 测试。
不迁移具体 course 的 COURSE.md（删资源节 / 四小节改写 / jsonl 补 description 归后续迁移）。

## Design Index

- 设计母题：course-md-bootstrap-protocol（COURSE.md 启动协议 + 资源移出决策）
- 本 feature 无独立 design/discuss 记录，讨论轨迹见本文 Key Decisions。

## Key Decisions

1. **moshi channel 直接持有资源依赖声明（推翻 course-md-bootstrap-protocol #6 的 resource_channel 联动）**：
   resource_channel 本质是「搜索 + 近期使用 LRU 桶」，course 资源是「course 生命周期绑定的依赖声明」——
   不同关注点。moshi 已拥有 load/unload 生命周期：`load_course` 注入、【当前 course 资源】随
   `_context_messages` 存在；`switch_state(default)` 卸载 → `current_course=None` → 资源块自然消失，
   零显式 unload 协议。不引入 topic publish/subscribe，免去跨 app 进程耦合（resource_channel 未起时
   load_course 也不受影响）。
2. **三视图分工**（沿用 course-md-bootstrap-protocol #6，resources 落点改为 frontmatter）：
   - COURSE.md frontmatter `resources:` = course 依赖声明（纯 locator 列表，`CourseMeta.resources`，**moshi 读**）
   - jsonl 注册表 = 资源实体真相源（权威，`registry.get(locator)` 运行时校验）
   - 章节内联 locator = 使用点
3. **校验行为 = 警告不阻断**：未注册 locator 在【当前 course 资源】里标注 `⚠️ 未注册`，不阻塞
   load_course——与各章兜底机制配合（对照 reflex viewkit 的运行时硬校验，注入侧只警告）。
4. **先搭架子后迁移**：本次不碰任何具体 course 目录（含新的眼睛切分）。机制对未迁移 course静默兼容
   （无 `resources` 声明 → 不注入，load_course 照常）。具体 course 迁移（frontmatter 补 `resources:` /
   删 COURSE.md 资源节 / 四小节改写 / jsonl 补 description）是独立后续任务。
5. **注入点 = load_course Observe + `_context_messages`（channel 级全状态）**：load_course 即时披露，
   context 跨轮保持；authoring/narrating/following 都能看到资源清单。
6. **resources 落点 = COURSE.md frontmatter，非独立 yml（推翻「resources.yml」原定）**：
   `CourseMeta.resources: list[str]` 承载，随 course 解析（scan/`read_course`/`_fresh_course`）自动流转，
   比独立文件少一条解析路径；frontmatter 剥离后不进正文，模型默认不可见，由 moshi 显式披露。
   取舍：resources 随 COURSE.md 被 file_editor 裸编辑 → `_parse_course` 防御式提取（非 list → `[]`，
   列表项只收非空字符串，`- ` 空项解析为 None 须滤掉）。

## Implementation Notes

- `ResourceRegistry.get(locator)` → `ResourceItem | None`，即校验 API（已核实
  `ghoshell_moss/contracts/resource.py`）。注入侧只读 `item.info.description`，不触发 item.get()。
- 已核实：9 张 course 图在 `pil-image.jsonl` 中 path=中文文件名（如 `无眼的我.png`），与章节内联
  locator 完全一致；description 原全为空，现已从「新的眼睛」COURSE.md 素材索引表补全（「新的眼睛切分」
  资源节已删干净，描述唯一副本在「新的眼睛」）。
- resources 声明挂 frontmatter，`CourseMeta.resources: list[str]` 承载，`_parse_course` 防御式提取
  （非 list → `[]`；列表项只收非空字符串，`- ` 空项/`None` 滤掉）；随 `read_course()`/`_fresh_course()`
  每轮磁盘重读自动流转。
- 建课模板 `course_meta.md`（及后继 `course_meta.v2.md`）frontmatter 已含
  `resources:\n  -  # course 资源依赖声明：暂无则留空`。
- `Moshi.__init__` 加**可选** `resource_registry` 参数：main.py 传 `matrix.resources()`；
  测试直接构造（不传 registry）→ 跳过校验不崩，兼容现有 `Moshi(course_storage, states, window, configs)`。

## 任务列表

### 本次（搭架子）✅ 完成（2026-08-08）

- [x] `CourseMeta` 加 `resources: list[str]` 字段，`_parse_course` 从 frontmatter 防御式提取
      （非 list → `[]`；列表项只收非空字符串，`- ` 空项滤掉；缺失静默兼容未迁移 course）
- [x] moshi.py 加 `async _course_resource_block(resources: list[str]) -> str`：构造【当前 course 资源】块，
      registry 可用时逐条 `get` 校验，None → ` ⚠️ 未注册`
- [x] moshi.py `__init__` 加可选 `resource_registry: ResourceRegistry | None = None`
- [x] `load_course`：Observe 在【COURSE.md 正文】后追加资源块（非空时）
- [x] `_context_messages`：`_fresh_course()` 存在时追加资源块（全状态可见；卸载自然消失）
- [x] main.py：`main()` 取 `matrix.resources()` 传给 `Moshi`
- [x] 建课模板 `course_meta.md`（+`course_meta.v2.md`）frontmatter 加 `resources:` 空项占位
- [x] tests：带 resources course → load_course Observe + context 均含【当前 course 资源】
- [x] tests：无 resources course → 静默不注入；伪注册表缺 locator → `⚠️ 未注册` 且 load_course 成功；
      无 registry → 不崩；模板 `- ` 空项 → 不产出 "None" locator
- [x] `cd .moss_ws/apps/ui/moshi && uv run pytest tests/ -v` 全绿（97 passed）

### 首批 course 迁移 ✅ 完成（2026-08-08）

- [x] 「新的眼睛切分」COURSE.md frontmatter：加 `resources:` 声明（8 张被引用图；「它看到的世界」为备用未引用，不进）。
      实测：`_parse_course` 解析出 8 个 locator；真实 `LocalImageStorage(host=workspace-assets)` 8 个全命中。
- [x] 「新的眼睛切分」COURSE.md：删 `## 资源` 节 + 按 `course_meta.v2` 四小节（定位/价值/情景设定/准备）重写，
      元描述与预备动作引用更新（顺手修「简化的眼睛」悬空引用）。97 测试全绿。

### jsonl description + 导出适配 ✅ 完成（2026-08-08）

- [x] `pil-image.jsonl`：9 张 course 图 description 补生成提示词。来源 =「新的眼睛」COURSE.md 素材索引表
      （「新的眼睛切分」资源节已删干净，描述唯一副本在「新的眼睛」）。含「它看到的世界」（备用未引用也补全）。
- [x] **资源导出适配**：`export_course` manifest 的 asset 条目补 `description`（来源 `item.info.description`）；
      `_upsert_jsonl` 导入保留 description（`asset.get("description", "")`），export→import 往返不丢描述。
      roundtrip 测试补 description 断言，97 全绿。真链路导出「新的眼睛切分」8 asset 描述全带。
      frontmatter `resources:` 已被 `_extract_locators` 天然覆盖（`all_text` 含 COURSE.md 原文含 frontmatter），
      无需额外改动素材收集。

### 建课模板替换 v2 四小节 ✅ 完成（2026-08-08）

- [x] `course_meta.v2.md` 改为 `.format()` 兼容：`$COURSE_NAME` → `{name}`，frontmatter 用
      `{name}`/`{description}`/`{total_duration}`（duration 提示改行尾 `# 注释`，避免 YAML 流映射歧义），
      checkbox 字面花括号转义 `{{ }}` → 渲染回单括号
- [x] `create_course` 改加载 `course_meta.v2.md`（course.py），删除 V1 `course_meta.md`
- [x] `test_create_course_scaffolds` 补结构断言：标题占位符已注入、四小节（定位/价值/情景设定/准备）齐、
      无残留 `$COURSE_NAME`/`{{ }}`、`total_duration` 空注入、resources 空声明滤掉空项。97 全绿。

### 配置开关 v2/legacy ✅ 完成（2026-08-08）

- [x] `CourseMetaTemplateConfig`（`version: Literal["v2","legacy"]="v2"`,conf_name=`course_meta_template`）定义于
      `framework.resources.course`,注册进 `MOSS.manifests.configs`(类引用 → Bootstrap 自动持久化 `.moss_ws/configs/course_meta_template.yml`)
- [x] `CourseResourceStorage.__init__` 加可选 `template_version: str = "v2"`;`create_course` 按版本选
      `course_meta.v2.md` / `course_meta.md`(legacy 模板从 git HEAD 恢复,占位符同为 `{name}/{description}/{total_duration}`,复用同一 `.format()`)
- [x] main.py `_get_course_storage`:`matrix.query_config(CourseMetaTemplateConfig).version` 传入 storage
- [x] 资源机制**不切**——v2 已完整落地且天然向后兼容(legacy 模板无 `resources:` → 解析 `[]` → 不注入),
      legacy 资源解析(正文 `## 资源` 表)已删不重建(用户拍板:开关范围仅建课模板)
- [x] tests:`test_create_course_scaffolds_legacy`(legacy 建课产出旧四节、无 `resources`)、ConfigType 默认/覆写断言。100 passed

### 后续

- [x] 术语 course 替换（归 course-md-bootstrap-protocol 挂起项，2026-08-08 完成）

## Related

- Depends on: course-md-bootstrap-protocol（COURSE.md 启动协议 / 资源移出决策母题）
- Related features: moshi-course-context-on-demand、resource-channel、moshi-course-context-on-demand