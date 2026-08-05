---
created: 2026-07-27
depends: []
description: 课程离线打包导出/导入：扫描章节 body 中 locator 引用收集关联素材，打 zip 包， 跨机器传输后导入解包落地，实现课程+素材的一体化分发。
milestone: null
priority: P2
status: completed
status_note: framework 层完成（20 tests pass），channel 命令按用户决策跳过；2026-08 打包代码迁入 moshi app（locator 正则尾部杂质修复）
title: Course Bundle 离线导出/导入
updated: '2026-08-05'
---

# Course Bundle 离线导出/导入

> Use `moss features set-status course-bundle-export-import <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

目前课程数据是本地 markdown 文件，素材（图片/视频/音频）在独立 resource scheme 下
（`pil-image` / `local-webm` / `local-audio`），课程 body 以 plain text locator 字符串
引用它们。两者之间没有强关联——课程不知道"我依赖哪些素材"。分发课程给团队成员时，
只能传 markdown，素材需要对方手动获取或重新生成，无法完整移交。

目标：实现离线打包导出/导入能力——一键把课程+所有关联素材打成 `.moss-course.zip`，
通过微信/飞书/AirDrop 等任意方式传给同事，同事一键导入到自己的本地 MOSS 环境即可使用。

## 当前架构（关键上下文）

### 课程存储

- 磁盘路径：`workspace.assets()/moshi_courses/{课程名}/`
  - `COURSE.md` — 课程元信息（YAML frontmatter: description, total_duration）
  - `0*.md` — 章节文件（YAML frontmatter: id, title, order + markdown body）
- 代码：`src/framework/resources/course.py` 的 `CourseResourceStorage`
  - `scan()` 扫盘全量缓存 `CourseResourceInfo` 到内存
  - `get(path)` → `CourseResourceItem` → `.get()` 返回 markdown 原文
  - `put()`/`delete()` → 课程级 CRUD
- 消费端：`.moss_ws/apps/ui/moshi/main.py`
  - `_get_course_storage()` 直接构造 storage（不走 IoC）
  - `load_course()` 从 storage 加载完整 `Course` dataclass
  - 五态 channel（default/authoring/narrating/following/discussing）

### 素材存储

素材分散在多个 scheme，均在 `workspace.assets()` 下扁平存储：

| scheme | host | 文件类型 |
|---|---|---|
| `pil-image` | `workspace-assets` | .png/.jpg/.webp 等 |
| `local-webm` | `workspace-assets` | .webm 视频 |
| `local-audio` | `workspace-assets` | .m4a/.mp3 音频 |

课程 body 中通过 locator 引用：`pil-image://workspace-assets/stream.png`

### 已有分发基础设施

- `resource_server`（`.moss_ws/apps/web/resource_server/`）：FastAPI HTTP 网关，
  把本地 ResourceRegistry 暴露为只读 REST 端点（供浏览器访问），不做写/分发。
- `resource_channel`（`.moss_ws/apps/tools/resource_channel/`）：AI 跨 scheme
  搜索入口，**显式排除 `moshi-course`**，课程不参与搜索。
- MOSS Resource 体系**无内置版本支持**：`ResourceInfo` 只有 host/path/description 三个字段，
  无 version/revision/hash/timestamp。

## Design Index

- 讨论记录：本次 Claude Code session 中的对话（2026-07-27）
- 参考实现：`src/framework/resources/course.py`（CourseResourceStorage），
  `src/framework/resources/local_audio.py`（put/get 范式）
- UI 参考：`.moss_ws/apps/ui/moshi/src/toolbox.py`（ToolboxDrawer 的 ImporterPane）

## Key Decisions

### 1. 不做 Hub，做离线 zip

最初讨论了中心化 Course Hub（方案 C，Networked ResourceRegistry），但当前场景不需要
实时在线服务——团队成员通过微信/飞书/AirDrop 传递文件就够了。离线 zip 是最简实现，
零服务依赖。Hub 可以在需求明确后再做，底层打包逻辑复用（manifest.json 格式统一）。

### 2. 资源依赖不维护在 frontmatter，导出时扫描 body

最初考虑在 `COURSE.md` frontmatter 加 `assets` 字段人工维护依赖清单，但这引入
"同步"问题——body 里改了 locator 但 frontmatter 忘了更新就会不一致。
改为：导出时对每份 md body 做正则提取所有 `scheme://host/path` 格式的 locator，
去重后得到资产清单。`assets` 只存在于 zip 内的 `manifest.json`，不进源文件。
不写进 frontmatter 的另一个理由：frontmatter 需要 edit_file 时同步维护，
写路径变重，且 body 里的 locator 就是单一事实源（single source of truth）。

### 3. 不做版本

讨论了在 COURSE.md frontmatter 加 `version` 字段，但离线场景人肉沟通就能判断新旧。
机制上：导入时目标已有同名课程 → 报错提示，`force=True` 覆盖。人来裁决，不靠版本号。
资源体系本身也无版本概念（`ResourceInfo` 就三个字段），不往框架层塞版本语义是对的。

### 4. 不修改 CourseResourceStorage，纯增量

导出/导入是完全独立的读写逻辑，不侵入现有 storage。`CourseResourceInfo` 不加新字段。
新增文件 `src/framework/resources/course_bundle.py` 承载核心逻辑，
moshi channel 和 UI 各做一层薄调用。

### 5. 导入后 locator 不重映射

素材文件导入后原样写入目标机器的 `workspace.assets/`，`host` 和 `path` 都不变，
locator 原地生效。前提：双方都使用 `workspace-assets` 作为素材 host（已是当前约定）。
课程 body 中的 locator 字符串完全不需要修改。

### 6. 核心逻辑放 framework 层，与 Qt 解耦

`course_bundle.py` 纯 Python，不依赖 Qt。moshi UI 只负责触发文件对话框并调用
bundle 函数。这样未来 CLI 或 channel 命令都能复用同一套逻辑。

### 7. 先做 channel 命令，UI 按钮后补

一期：在 moshi channel 加 `export_course(name, target_dir)` 和
`import_course(zip_path, force=False)` 两条命令。AI 可直接触发，打通流程。
二期：Toolbox 抽屉加"课程打包"分组，系统文件对话框选路径。

## Design Outline

### zip 包格式：`{课程名}.moss-course.zip`

```
桃花源记.moss-course.zip
├── manifest.json              # 课程元信息 + 章节列表 + 资源清单
├── COURSE.md                  # 课程元文件（原样）
├── 01-缘溪逢林.md              # 章节文件（保留原文件名）
├── 02-豁然开朗.md
├── 03-不复得路.md
└── assets/                    # 关联素材（扁平目录）
    ├── stream.png
    ├── cave.png
    ├── ch1_1-武陵人捕鱼.webm
    └── serenity.m4a
```

### manifest.json 结构

```json
{
  "format": "moss-course-bundle",
  "course": {
    "name": "桃花源记",
    "description": "桃花源记-四宫格"
  },
  "chapters": [
    {"id": "stream", "order": 1, "title": "缘溪逢林", "file": "01-缘溪逢林.md"}
  ],
  "assets": [
    {"scheme": "pil-image", "host": "workspace-assets", "path": "stream.png", "file": "assets/stream.png"},
    {"scheme": "local-webm", "host": "workspace-assets", "path": "ch1_1-武陵人捕鱼.webm", "file": "assets/ch1_1-武陵人捕鱼.webm"},
    {"scheme": "local-audio", "host": "workspace-assets", "path": "serenity.m4a", "file": "assets/serenity.m4a"}
  ]
}
```

### 核心函数（`src/framework/resources/course_bundle.py`）

#### export_course

```python
async def export_course(
    storage: CourseResourceStorage,   # 课程存储
    registry: ResourceRegistry,       # 跨 scheme 素材寻址
    name: str,                        # 课程名
    target_path: Path,                # 输出 zip 路径
) -> Path:
    """
    1. 从 storage 获取 COURSE.md + 所有章节 md
    2. 对每份 md body 做正则，提取所有 scheme://host/path 格式 locator
    3. 去重得到资产清单
    4. 对每个 locator -> registry.get(locator) -> item.get() -> 读文件
    5. 写 manifest.json 到内存
    6. zip 写入 target_path
    7. 返回 zip 文件 Path
    """
```

#### import_course

```python
async def import_course(
    storage: CourseResourceStorage,   # 课程存储
    assets_dir: Path,                 # workspace.assets() 绝对路径
    zip_path: Path,                   # 输入 zip 路径
    force: bool = False,              # 覆盖已有课程
) -> str:                              # 返回课程名（framework 层不依赖 moshi app 的 Course dataclass）
    """
    1. 解包读 manifest.json
    2. 校验 format == "moss-course-bundle"
    3. 检查目标课程是否已存在，已存在且非 force -> raise ValueError
    4. 写 COURSE.md + 章节 md 到 storage._root / name /
    5. 写 asset 文件到各 scheme 对应目录 + 更新 JSONL 索引
    6. storage.refresh()
    7. 返回课程名
    """
```

### 素材写入路径（实现修正）

导出时 `registry.get(locator)` 可以读。导入时素材写入各 scheme 的独立目录并更新 JSONL
索引（见「实现偏差」节），不经过各 storage 的 `put()` 方法（避免 local-webm ffmpeg 重编码）。

### 测试覆盖（`.moss_ws/apps/ui/moshi/tests/test_course_bundle.py`，20 tests）

| 测试 | 覆盖路径 |
|---|---|
| `test_extract_locators_*` (10) | 正则：基本格式 / markdown 图片语法 / 混合 scheme 去重 / 排除 moshi-course / 中文路径 / 全角括号 / **`[locator]` 方括号后缀** / **`（独占舞台` 舞台注释后缀** / **反引号包裹** / **空 path 占位剔除** |
| `test_export_import_roundtrip` | pil-image 完整往返：建课+素材 → export → import → 验证课程文件 + JSONL |
| `test_export_import_with_audio_and_webm` | audio + webm 双素材跨 scheme 往返 |
| `test_export_import_no_assets` | 零素材课程正常导出导入 |
| `test_export_course_not_found` | 课程不存在 → ValueError |
| `test_export_missing_asset_skipped` | body 引用不存在的 locator → 警告跳过，不崩 |
| `test_import_course_exists_error` | 同名课程 force=False → ValueError |
| `test_import_course_force_overwrite` | force=True 覆盖旧课程内容 |
| `test_import_jsonl_upsert_replaces` | JSONL 同 path 旧条目替换而非追加 |
| `test_import_bad_format` | manifest.format 不匹配 → ValueError |

全部走真组件（`CourseResourceStorage`、`InMemoryResourcesRegistry`、真 `LocalStorage` over `tmp_path`），
无 mock 内部状态。

### channel 命令（moshi/main.py）

```python
# authoring 态专属（导出需要课程已加载）
@authoring_state.command()
async def export_course(target_dir: str) -> Observe:
    """导出当前加载的课程为 .moss-course.zip"""
    # target_dir: 输出目录，zip 文件名自动生成 {课程名}.moss-course.zip

@authoring_state.command()
async def import_course(zip_path: str, force: bool = False) -> Observe:
    """导入 .moss-course.zip 到本地课程存储"""
    # zip_path: zip 文件绝对路径
```

### 改动文件清单

| 文件 | 改动类型 | 说明 |
|---|---|---|
| `src/framework/resources/course_bundle.py` | 新增后迁出 | 核心打包/解包逻辑，纯 Python，不依赖 Qt；2026-08 迁入 `.moss_ws/apps/ui/moshi/src/course_bundle.py`（moshi 独占） |
| `src/framework/resources/tests/test_course_bundle.py` | 新增后迁出 | 真链路往返测试；随迁 `.moss_ws/apps/ui/moshi/tests/test_course_bundle.py`（20 tests） |
| `.moss_ws/apps/ui/moshi/main.py` | ~~修改~~跳过 | channel 命令按用户决策不做 |

## Implementation Notes

### locator 提取正则

需要从 markdown body 中提取所有 resource locator：

```
(scheme1|scheme2|...)://[^/\s]+/[^\s)">]+
```

已知 scheme：`pil-image`, `local-webm`, `local-audio`, `moshi-course`。
需要排除 markdown 图片语法 `![alt](locator)` 中的括号残留。
更安全的做法：匹配 `{scheme}://{host}/{path}` 三段格式，
path 不含空白和 markdown 语法字符。

### 素材文件的读取方式

`registry.get(locator)` → ResourceItem → `await item.get()`：
- `LocalImageItem.get()` 返回 **`PIL.Image.Image`**（非 Path），需 `image.save(BytesIO)` 转 bytes
- `LocalVideoItem.get()` 返回 `Path`
- `LocalAudioItem.get()` 返回 `Path`
- `LocalWebmItem.get()` 返回 `Path`

实现中按 `isinstance(data, Image.Image)` 分支处理，其余走 `Path.read_bytes()`。

### 大文件处理

一期做同步压缩/解压，不反馈进度。课程 markdown 几 KB，素材视频可能上百 MB。
Python `zipfile` 标准库足够。zip 不压缩（`ZIP_STORED`）可以加速大文件。
后续如需进度反馈（UI 进度条），可改为分块读取 + signal/slot 回调。

### CourseResourceStorage 的 root 路径

`storage._root` 是 `Path`（构造时从 `course_storage.abspath()` 转来），
即 `workspace.assets()/moshi_courses`。`import_course` 写课程文件时直接用
`storage._root / course_name / filename`。

### 素材去重

导出时同一素材被多个章节引用（如多次使用 `stream.png`），locator 去重即可。
manifest.json 中 assets 数组已去重。

## 实现偏差（vs 设计）

以下为写码过程中发现的与原设计的差异点：

### 素材不是平铺的，各 scheme 有独立子目录 + JSONL 索引

设计假设素材在 `workspace.assets()` 下扁平存储。实际各 storage 布局：

```
assets/
  pil-images/pil-image.jsonl + pil-image/{file_name}
  audios/local-audio.jsonl + local-audio/{file_name}
  videos/local-video.jsonl + local-video/{file_name}
  videos/local-webm.jsonl + local-webm/{file_name}
```

**影响**：导入时不能裸写文件到 `assets_dir/`，必须写到各 scheme 的 `FILES_DIR` 且更新对应 JSONL 索引。
`course_bundle._SCHEME_LAYOUT` 内置了映射，与 `manifests/resources.py` 中各 ResourceMeta 的 `assets_sub_path` 默认值对齐。

### pil-image 的 get() 返回 Image.Image，不是 Path

设计说 `LocalImageItem.get()` 返回 Path，但实际返回 `PIL.Image.Image`。
导出时需 `image.save(BytesIO, format=...)` 转 bytes。

### import 不走各 storage 的 put()

原设计建议裸写文件让 storage scan 发现，但 JSONL 索引的 storage 无 scan 能力（全靠 JSONL 寻址）。
且 `LocalWebmStorage.put()` 会触发 ffmpeg 转码（对已是 webm 的文件浪费且降质）。
实现直接在磁盘写文件 + `_upsert_jsonl` 更新索引，绕过所有 put 副作用。

### import_course 签名调整

- 移除 `registry` 参数 — 导入不需要 registry，直接写磁盘 + JSONL
- 返回 `str`（课程名）而非 `Course` dataclass — framework 层不依赖 moshi app 的 `Course`
- 新增 `assets_dir: Path` 负责素材写入根

### locator 正则不匹配 moshi-course

原设计 regex 包含 `moshi-course`。实际排除——课程间引用是 body 的一部分，不是可打包的资产。

### locator 提取正则会吃掉 markdown 尾部杂质（2026-08 复发后根治）

正则 `[^\s<>\"')）】]+` 只排除 ASCII/全角右括号，漏掉 `]`、反引号、全角左括号 `（`、`【`。
屏幕剧本式课程里 `[pil-image://workspace-assets/x.png]`、`` `pil-image://…/x.png` ``、
`（独占舞台）` 会把 `]`、反引号、`（独占舞台` 一起吞进 path，`registry.get()` 精确匹配失败
→ 素材被**静默跳过**（zip 照常生成但 `assets/` 为 0，「新的眼睛」即此坑）。b84247ae 只补了
`）】` 是半修，2026-08-05 根治：排除集补 `]`/反引号/`（`/`【`，`_extract_locators` 额外剔除
path 为空的占位误匹配（如文档里的 `scheme://host/<file>`）。

### 打包代码迁入 moshi app（所有权归位，2026-08）

`course_bundle.py` 是 moshi 独占功能（唯一消费者 `apps/ui/moshi/src/toolbox.py`），
不再住在共享 framework。迁至 `.moss_ws/apps/ui/moshi/src/course_bundle.py`，
app 内以 `src.course_bundle` 导入。`course.py` / `local_audio` / `local_video` 留在
framework（host 侧 `show_moshi/resources.py` 要 `CourseResourceStorageMeta` 寻址、
`genkits/video` + host manifests 用 audio/video）——它们不是打包功能独占的。