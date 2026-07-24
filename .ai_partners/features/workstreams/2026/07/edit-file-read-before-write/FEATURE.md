---
title: Edit File Read-Before-Write
status: draft
priority: P1
created: 2026-07-24
updated: 2026-07-24
depends:
  - moshi-visual-proactive
description: >-
  moshi 备课态新增 read_file 命令，edit_file 写入前必须先 read_file 获取磁盘原文，
  杜绝 AI 凭训练记忆编造 SEARCH 文本。纯纪律约束，不做代码级状态追踪。
---

# Edit File Read-Before-Write

## Motivation

当前 `edit_file`（`main.py:513`）是单步命令：AI 传 SEARCH/REPLACE → 内部读文件 → 匹配 →
写入。AI **看不到**实际文件内容——读取（`f.read_text()`）在命令内部默默完成。

当前设计依赖 context 注入（`_authoring_ctx()` 每轮把章节正文注入 AI 上下文），注释写着
"SEARCH 段可直接从 context 逐字复制，无需先 read_file"。但 moshi-visual-proactive 的
0722/0723 真机验证反复证明这个假设不成立：

- AI 编造 SEARCH 文本（`clear_images` 等不存在的命令名现象的同源问题）
- 把"简化大纲"写成 70 行剧本（落盘过度生成）
- 未 load_course 就 edit_file（"未加载课程，无法定位文件"）
- 用训练记忆代替磁盘内容（"我知道静夜思的内容"≠"课程文件里写了什么"）

**根因**：context 注入的章节正文让 AI "看过"，但 AI 不区分"上下文中的正文"和"训练数据中的
记忆"。需要一个 **显式的、主动的读动作**——AI 亲手调用命令、亲手拿到 Observe 返回的磁盘原文
——来建立"我刚读到的内容"这个认知锚点。

## Design Index

- `edit_file` 命令：`.moss_ws/apps/ui/moshi/main.py:513`
- SEARCH/REPLACE 解析：`src/framework/channels/text_edit.py`
- 备课态纪律：`.moss_ws/apps/ui/moshi/states/authoring.md`
- 测试：`.moss_ws/apps/ui/moshi/tests/test_state_machine.py`

## Key Decisions

### D1: 新建独立 `read_file` 命令，不改 `edit_file` 签名

不做 edit_file 双模（read mode / write mode）。新建一个独立的 `read_file(name)` 命令，
返回文件原文。`edit_file` 保持现有行为不变。

**理由**：
- 两个独立命令比一个双模命令语义更清晰——"读"和"写"是不同操作
- `edit_file` 的 docstring 已经是"记录工具，不是创作工具"的定位，加读模式会模糊这个定位
- 独立命令可以独立演进（比如后续给 `read_file` 加行范围参数）

### D2: 不做代码级状态追踪

不在 channel 闭包里加 `_previewed_files` 集合，不在 `edit_file` 里做"未预览拒绝"的硬拦截。

**理由**：
- 预览追踪引入闭包状态，需要在 `load_course`/`create_course`/`_default_startup` 多处清理，
  增加维护面
- 实际约束力来自 SEARCH 必须逐字匹配——AI 跳过 read_file 的后果是 SEARCH 0 处命中，
  需要重来。这个反馈回路本身就足够强制
- 保持改动的侵入性最小

### D3: 纪律约束放在 docstring + authoring.md

强制 read-before-write 的"闸门"放在两个注入点：

| 注入点 | 时机 | 内容 |
|--------|------|------|
| `edit_file` docstring | AI 输出命令前最后一刻 | "写入前必须先用 read_file 读取文件当前磁盘内容" |
| `authoring.md` 写文件纪律 | 每轮 context 注入 | 标准序列：read_file → 逐字复制 SEARCH → edit_file |

这两个注入点遵循 moshi-visual-proactive 确立的"离犯错时刻最近的注入点"原则。

### D4: SEARCH 未命中时提示重新 read_file

`edit_file` 现有的"0 处命中"错误信息追加一句引导：
"请用 read_file 重新读取文件，从返回内容中逐字复制 SEARCH 段。"

暗示 AI：你刚才的 SEARCH 可能不是从磁盘原文复制的——先读再写。

## Implementation Notes

### 改动范围

| 文件 | 改动 | 说明 |
|------|------|------|
| `main.py` | 新增 `read_file` 命令 | 注册在 authoring_state，签名 `read_file(name: str) -> Observe` |
| `main.py` | 更新 `edit_file` docstring | 加"写入前必须先 read_file"纪律 |
| `main.py` | 更新 `edit_file` 错误信息 | "0 处命中"加"请用 read_file 重新读取" |
| `states/authoring.md` | 更新写文件纪律 + 可用指令 | 记录标准序列：read_file → SEARCH → edit_file |
| `tests/test_state_machine.py` | 新增测试 + 更新现有 | read_file 测试 + 更新 edit_file 测试先读后写 |

### `read_file` 命令设计

```python
@authoring_state.command()
async def read_file(name: str) -> Observe:
    """读取课程文件的当前磁盘内容。

    Args:
        name: 文件名，取自【可编辑文件】清单中的文件名。

    Returns:
        Observe: 文件内容。SEARCH 段请从此返回内容中逐字复制。
    """
```

- 复用 `_course_file(name)` 做路径解析 + 越界防护（与 `edit_file` 同）
- 返回 `Observe`，AI 下一轮可见
- 不需要额外状态追踪

### `edit_file` docstring 关键补充

在现有"调用纪律"段加一条：
```
- **写入前必须先调用 read_file(name) 读取文件当前磁盘内容。**
  SEARCH 段从 read_file 返回的内容中逐字复制——不从 context、不从记忆。
```

### `authoring.md` 写文件纪律更新

```
- **标准写入序列**：屏上演示 → 人类确认 → read_file(name) 读取磁盘原文 →
  从返回内容逐字复制 SEARCH 段 → edit_file(name, text__=...) 落盘。
  一次 edit_file 只改一处。人类确认前绝不允许写入文件。
```

删除或改写"context 注入即磁盘最新内容...不需要先 read_file"这句。

### 范围边界

- **只加命令，不改业务逻辑**：不碰 `_previewed_files`、不碰状态机、不碰 `load_course`
- **不涉及 default/narrating/following/discussing 态**：`read_file` 仅在 authoring 态可见
- **不改 CTML 协议**：无新语法
- **不改 `edit_file` 执行逻辑**：只改 docstring + 错误信息文案

## Verification

- [ ] `read_file` 在 authoring 态可见，在其他态不可见
- [ ] `read_file` 返回完整文件内容（AI 可从中逐字复制 SEARCH）
- [ ] `read_file` 同样受 `_course_file` 安全边界保护（未加载课程、路径穿越均报错）
- [ ] `edit_file` 的"0 处命中"错误包含"请用 read_file 重新读取"引导
- [ ] 现有 `test_edit_file_*` 测试全部通过
- [ ] 新测试覆盖 `read_file` 基本路径
