---
title: File Editor 核心化 — read-before-write + 乐观锁 + append
status: in-progress
priority: P1
created: 2026-07-24
updated: 2026-07-24
depends:
  - moshi-visual-proactive
description: >-
  将文件编辑能力从 channel 闭包抽成独立 FileEditor 核心类，moshi 直接使用；
  新增乐观锁（read 记 mtime → edit/append 比对不一致挡回）、append 命令；
  authoring.md 去重（docstring 为格式权威源）。
---

# File Editor 核心化

## Motivation

当前 moshi `main.py` 的 `edit_file` 和 `read_file` 命令直接手写 I/O（`f.read_text()` /
`f.write_text()`），编辑逻辑分散在 channel 闭包里。

moshi-visual-proactive 真机验证反复证明：context 注入章节正文不等于 AI "看过"了磁盘内容。
AI 需要显式的 `read_file` 动作建立认知锚点。但光有 read 不够——read 和 edit 之间文件
可能被外部修改（人类直接编辑等），需要乐观锁保护。

同时，通用 `editor.py`（`build_editor_channel`）全项目零调用方，但其 SEARCH/REPLACE 解析
能力与 moshi 手写 I/O 分散两处。

## Architecture

```
src/framework/file_editor.py  ← 新建。独立核心类，非 channel。
    FileEditor(root: Path)
        read(name) -> str         # 读全文 + 记 mtime
        edit(name, text__) -> None  # SEARCH/REPLACE + 乐观锁检查
        append(name, text) -> None  # 末尾追加 + 乐观锁检查
        write(name, content) -> None  # 整写，不加锁

    依赖：framework.channels.text_edit (parse_search_replace_block, match_sections, FileEditError)
    不依赖：ghoshell_moss、channel 框架

moshi main.py
    load_course / create_course 时构建 FileEditor(storage._root / course.name)
    authoring_state 的 edit_file / read_file / append 底层 delegate 给 FileEditor
    命令层负责：_course_file → 转 Observe、_refresh_course
    _default_startup / 退出课程时清空 FileEditor 实例
```

## Design Index

- **新** `src/framework/file_editor.py` — 核心类
- `main.py:262-272` — `_course_file`，保留不动（FileEditor 内部独立做路径解析）
- `main.py:274-279` — `_refresh_course`
- `main.py:387-397` — `_editable_manifest`，文案微调
- `main.py:411-428` — `_authoring_ctx`，删除过时注释
- `main.py:514-598` — 现有 edit_file + read_file，重写为 delegate 到 FileEditor
- `states/authoring.md` — 精简写文件纪律段
- `tests/test_state_machine.py` — 新增 append + 乐观锁测试

## Key Decisions

### D1: read_file 独立命令（已实装，不动）

### D2: 不做代码级硬拦截未读即写

约束力来自 SEARCH 逐字匹配 + 乐观锁。未 read 直接 edit → 放行。

### D3: FileEditor 是独立核心类，不是 channel

不依赖 MOSS 框架。moshi 直接 import，在 load_course 时 new 实例。
通用 `editor.py` 已删除（零实装调用方，SEARCH/REPLACE 解析能力在 `text_edit.py` 中保留）。

**理由**：编辑能力与 channel 层解耦，可独立测试，moshi 保持自己的命令签名。

### D4: 乐观锁 — mtime 比对

FileEditor 内部 `_last_read: dict[str, float]`（name → st_mtime）。

- `read()` 成功后记 mtime
- `edit()` / `append()` 写前：若 name 在 `_last_read` 中且当前 mtime 不匹配 → 抛 `StaleFileError`
- 未读过 → 放行
- 写成功后更新 mtime（连续编辑不触发锁）
- `write()` 不加锁（整写语义不依赖旧内容）
- `load_course` 时新建 FileEditor 实例 → 旧 `_last_read` 随实例销毁

### D5: 三条编辑路径

| 方法 | 场景 | 格式 | 乐观锁 |
|------|------|------|--------|
| `write(name, content)` | 整写覆盖 | 纯文本 | 不加 |
| `edit(name, text__)` | 局部替换 | SEARCH/REPLACE 块 | 加 |
| `append(name, text)` | 末尾追加 | 纯文本 | 加 |

### D6: docstring 是格式权威源，authoring.md 去重

authoring.md 只写纪律流程，不重复 SEARCH/REPLACE 格式、CDATA 包裹方式等具体描述。
这些归各命令的 docstring 管。

## Exploration Paths

分身接手时，按以下路径自行探索还原上下文：

**现状：moshi 手写 I/O**

- `.moss_ws/apps/ui/moshi/main.py:514-598` — 当前 `edit_file` + `read_file` 实现（手写 `f.read_text/write_text`、SEARCH/REPLACE 解析、0/多命中报错、`_refresh_course`）
- `.moss_ws/apps/ui/moshi/main.py:262-279` — `_course_file` 路径解析 + `_refresh_course` 写后刷新
- `.moss_ws/apps/ui/moshi/main.py:387-397` — `_editable_manifest` context 注入
- `.moss_ws/apps/ui/moshi/main.py:411-428` — `_authoring_ctx`（注意 line 414-415 过时注释）
- `.moss_ws/apps/ui/moshi/main.py:225-251` — 状态定义（authoring_state 等如何注册）
- `.moss_ws/apps/ui/moshi/main.py:448-498` — `load_course` / `create_course` 命令
- `.moss_ws/apps/ui/moshi/main.py:499-506` — `_default_startup`（退出课程清理）

**SEARCH/REPLACE 解析工具**

- `src/framework/channels/text_edit.py` — `parse_search_replace_block`、`match_sections`、`FileEditError`（FileEditor 直接复用）

**通用 editor channel（参考设计，不动它）**

- `src/framework/channels/editor.py` — `build_editor_channel`、`EditableFile`、`FileResolver`、pin 模型；`grep -rn "build_editor_channel"` 确认零调用方

**authoring 态纪律**

- `.moss_ws/apps/ui/moshi/states/authoring.md:141-167` — 当前"写文件纪律"+"可用指令与资源"段（含待删除的格式重复描述）

**测试机制**

- `.moss_ws/apps/ui/moshi/tests/test_state_machine.py:1-160` — `moshi_harness`、`_Harness` API、`_seed_course`
- `.moss_ws/apps/ui/moshi/tests/test_state_machine.py:385-445` — 现有 edit_file + read_file 测试
- `.moss_ws/apps/ui/moshi/tests/conftest.py` — pydantic preload

## Scope Boundaries

- 不改 CTML 协议
- 不改 `editor.py`（零实装）
- 不改 `text_edit.py`（FileEditor 直接 import 现成函数）
- 不改 `_course_file` 辅助函数
- 不涉及 authoring 以外的状态
- FileEditor 类本身不依赖 ghoshell_moss

## Verification

- [ ] `FileEditor.read/edit/append/write` 基本功能
- [ ] 乐观锁：read 后外部修改 → edit/append 抛 StaleFileError
- [ ] 乐观锁：未 read 直接 edit → 放行
- [ ] 乐观锁：edit 成功后更新 mtime，连续 edit 不挡
- [ ] 路径穿越防护
- [ ] `read_file` / `append` 仅在 authoring 态可见
- [ ] 现有 test 全部通过
- [ ] authoring.md 不再重复格式描述
- [ ] `_authoring_ctx` 过时注释已删除（"无需先 read_file"那句）
