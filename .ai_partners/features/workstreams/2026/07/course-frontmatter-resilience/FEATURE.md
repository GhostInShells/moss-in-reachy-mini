---
created: 2026-07-21
depends:
- outline-five-state-course
- course-resource-storage
description: 修复旧剧本在扫描阶段静默消失的两个独立 bug：(1) _split_frontmatter 对非 dict
  YAML 结果缺少类型守卫导致 AttributeError；(2) 旧课元文件为 .meta.md（隐藏）
  而 scan() 只认 COURSE.md，课程目录被跳过。加固章节扫描：单章坏数据只跳过该文件不拖垮整门课。
milestone: null
priority: P1
status: completed
status_note: |-
  代码修复：_split_frontmatter 两处副本加 isinstance(result, dict) 守卫；章节扫描
  except yaml.YAMLError → Exception；删除死代码 section_titles。
  数据修复：4门旧课（moss自我介绍/thy/你说我画/蓝月审判）的 .meta.md 重命名为
  COURSE.md。零代码改动解决主要问题。109→70+测试全过。
title: 课程 frontmatter 格式兼容性加固
updated: '2026-07-24'
---

# 课程 frontmatter 格式兼容性加固

> Use `moss features set-status course-frontmatter-resilience <status> -m "note"` to update state.

## Motivation

用户反馈"无法读取旧剧本"。排查发现旧剧本在扫描/加载阶段静默消失，原因是
`_split_frontmatter()` 对 YAML 解析结果的类型假设过于宽松：只处理了 `yaml.YAMLError`
语法错误，没有校验 `yaml.safe_load()` 返回值是否真的是 `dict`。旧剧本的 frontmatter
如果写成纯文本（`---\n课程简介\n---`），YAML 将其解析为字符串，后续 `.get()` 调用
抛出 `AttributeError`，在扫描的异常处理链中未被正确捕获，导致整门课被跳过。

这不是写路径的 `precheck_content` 校验问题——写路径早已有类型守卫。问题出在读/扫描
路径的历史兼容性。

## Design Index

1. [Root Cause](#root-cause) — `_split_frontmatter` 类型漏洞 + 异常捕获缺口
2. [Impact Surface](#impact-surface) — 哪些旧格式会触发
3. [Proposed Fix](#proposed-fix) — 最小修复方案
4. [State-Course Coupling Analysis](#state-course-coupling-analysis) — 附：两轴正交现状

## Root Cause

### 漏洞点 1：`_split_frontmatter` 缺少 dict 类型守卫

位置：`framework/channels/text_edit.py:26-34`（`course.py:43-51` 有一份相同的副本）

```python
def _split_frontmatter(text: str) -> tuple[dict, str]:
    text = text.strip()
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    return yaml.safe_load(parts[1]) or {}, parts[2].strip()  # ← bug
```

`yaml.safe_load(parts[1]) or {}` 只在结果为假值（`None`、`""`、`0`、`[]`）时回退
为 `{}`。以下合法 YAML 解析为真值非 dict，`or {}` 不触发：

| frontmatter 内容 | `safe_load` 返回值 | 类型 |
|---|---|---|
| `---\n某课程简介\n---` | `"某课程简介"` | `str` ✓ truthy |
| `---\n- 条目1\n- 条目2\n---` | `["条目1", "条目2"]` | `list` ✓ truthy |
| `---\n42\n---` | `42` | `int` ✓ truthy |

调用方随后对返回值做 `.get("description")` → `AttributeError`。

### 漏洞点 2：章节扫描的异常捕获过窄

位置：`framework/resources/course.py:407-413`

```python
try:
    ch_fm, _ = _split_frontmatter(ch_file.read_text())
except yaml.YAMLError:      # ← 只捕获 YAML 语法错误
    logging.getLogger(...).warning("跳过 YAML 损坏的章节文件: %s", ch_file)
    continue                 # ← AttributeError 不在此列，直接冒泡

ch_id = ch_fm.get("id") or ch_file.stem  # ← ch_fm 是 str → AttributeError
```

章节层的 `except yaml.YAMLError` 只兜语法错误。`AttributeError` 冒泡 →
`_scan_course()` 整体抛异常 → `scan()` 的 per-course `except Exception` 静默跳过
整门课。

### 崩溃传播链

```
scan() → _scan_course()
  ├─ COURSE.md: fm, _ = _split_frontmatter(...)
  │   → description = fm.get("description")  # fm=str → AttributeError
  │   → 未被捕获 → 冒泡到 scan() 层 → 课程静默跳过
  │
  └─ 0*.md: ch_fm, _ = _split_frontmatter(...)
      → ch_id = ch_fm.get("id")              # ch_fm=str → AttributeError
      → 未被 except yaml.YAMLError 捕获 → 冒泡到 scan() 层 → 课程静默跳过
```

## Impact Surface

### 哪些旧剧本会受影响

| 旧剧本格式 | 表现 |
|---|---|
| frontmatter 为纯文本（`---\n文字\n---`） | `safe_load` → `str`，`.get()` 崩溃，课程消失 |
| frontmatter 为 YAML 列表（`---\n- a\n- b\n---`） | `safe_load` → `list`，同样崩溃 |
| frontmatter 为有效 YAML 映射（`---\ntitle: 课\n---`） | 正常 |
| 无 `---` 包裹的纯 markdown | `startswith("---")` 为 False，走 `return {}, text`，正常 |
| 不以 `0` 开头的章节文件 | 不匹配 `0*.md` glob，章节数为零 |
| 无 `COURSE.md` 的课程目录 | `scan()` 直接跳过该目录 |

### 影响的用户场景

- 早期手写剧本（frontmatter 里直接写课程描述，不用 `description:` key）
- 从其他工具迁移来的 markdown 文件（frontmatter 格式不标准）
- 任何 `---` 包裹但内容不是 key:value 映射的文件

## Proposed Fix

### 修复 1：`_split_frontmatter` 加 `isinstance(result, dict)` 守卫

两处需同步修改（`framework/channels/text_edit.py` + `course.py`）：

```python
def _split_frontmatter(text: str) -> tuple[dict, str]:
    text = text.strip()
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    try:
        result = yaml.safe_load(parts[1])
    except yaml.YAMLError:
        return {}, text
    if not isinstance(result, dict):
        return {}, text          # 非 dict → 视为无 frontmatter，body 完整保留
    return result, parts[2].strip()
```

语义：YAML 解析失败或结果不是映射 → 当作没有 frontmatter 的纯 markdown 处理，
body 完整保留不丢内容。

### 修复 2：章节扫描异常捕获放宽

`framework/resources/course.py:408`，把 `except yaml.YAMLError` 改为
`except Exception`，让单章坏数据只跳过该文件、不拖垮整门课：

```python
try:
    ch_fm, _ = _split_frontmatter(ch_file.read_text())
except Exception:
    logging.getLogger("moshi.course_storage").warning(
        "跳过无法解析的章节文件: %s", ch_file, exc_info=True
    )
    continue
```

### 不修改的部分

- `precheck_content()`（写路径校验）——已有完善的类型检查，不需要改
- `_scan_course()` 的 per-course `except Exception` 兜底——保持不变，作为最后防线
- 章节 glob `0*.md`——保持现状，这是命名约定不是 bug

## State-Course Coupling Analysis

排查过程中同步梳理了 moshi 状态轴与剧情轴的耦合现状（`main.py` 当前工作区代码）：

### 两轴正交

- `switch_state`（框架内建）：只切换状态，从不碰 `course`/`current_id`
- `load_course` / `create_course`：只操作剧情槽，从不切换状态
- 各状态 context 函数均做 `if course:` 守卫，无课时优雅降级

### 耦合点（仅 authoring 态）

```
authoring_state.startup  ──读──>  course  （pin 当前课文件）
authoring_state.close    ──读──>  course  （unpin 当前课文件）
load_course              ──读──>  authoring_active  （切课时先 unpin 旧课）
```

方向合理：状态轴读剧情轴，不反向。

### 不变量

`default_state.startup` → 清空 `course` + `current_id`。这是"硬地面态"契约，
不是耦合。当前工作区（无看门狗、无 `_startup_id` 守卫）下仅 `switch_state(default)`
触发，语义正确。

## Implementation

方案 A 已实施，共 4 个文件改动：

| 文件 | 改动 |
|---|---|
| `src/framework/channels/text_edit.py` | `_split_frontmatter` 加 `isinstance(result, dict)` 守卫；删除死代码 `section_titles`（生产零引用） |
| `.moss_ws/apps/ui/moshi/course.py` | `_split_frontmatter` 副本同步加类型守卫 |
| `src/framework/resources/course.py` | 章节扫描 `except yaml.YAMLError` → `except Exception` |
| `tests/framework_channels/test_editor.py` | 删 `section_titles` 的 import 和 2 个测试 |

109 测试全过。

## Runtime Discovery (2026-07-24)

修复上线后用户反馈"还是无法读取旧剧本"。排查发现**另一个独立根因**：

### 漏洞点 3：旧课使用 `.meta.md` 而非 `COURSE.md`

`scan()` 第 378 行只检查 `COURSE.md` 是否存在，不检查其他文件名：

```python
meta_file = course_dir / COURSE_META_FILENAME  # "COURSE.md"
if not meta_file.exists():
    continue  # ← 旧课在这里被静默跳过
```

实际旧课目录中课程元文件为 `.meta.md`（隐藏文件），格式与 `COURSE.md` 完全一致
（YAML frontmatter + markdown body），但文件名不匹配。

受影响课程：moss自我介绍、thy、你说我画、蓝月审判（4 门）。

### 修复

零代码改动——将四门旧课的 `.meta.md` 重命名为 `COURSE.md`：

| 课程 | 操作 |
|---|---|
| moss自我介绍 | `.meta.md` → `COURSE.md` |
| thy | `.meta.md` → `COURSE.md` |
| 你说我画 | `.meta.md` → `COURSE.md` |
| 蓝月审判 | `.meta.md` → `COURSE.md` |

改名后旧课与新课程走完全相同的代码路径，scan/load/context 全链路验证通过。