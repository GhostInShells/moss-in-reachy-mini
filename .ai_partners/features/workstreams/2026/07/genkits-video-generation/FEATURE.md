---
created: 2026-07-22
depends: []
description: 视频生成——基于豆包 Seedance 2.0 API 异步提交+轮询+下载转码管线，支持文生视频/图生视频， PanelServer 进度监控，Signal
  完成通知，输出 local-webm 格式与 moshi 播放体系对接。
milestone: null
priority: P2
status: completed
status_note: 核心实现完成；07-23 诊断启动失败（锁冲突）+视频生成无响应（进程静默死亡），添加 20 个诊断日志点，待下次启动定位根因
title: Genkits Video Generation
updated: '2026-07-23'
---

# Genkits Video Generation

> Use `moss features set-status genkits-video-generation <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

`apps/genkits/image`（图片生成）已完成。视频生成是 genkits 的第二步——分钟级等待、
异步轮询、下载后转码等差异使其不能简单复用图片管线。`apps/genkits/video` 的骨架
（`moss apps create` 生成的 hello-world）已存在但未实现，本 feature 补齐完整功能。

参考项目：`/Users/scy/Documents/code/t2i`（Streamlit 封装的豆包 Seedance 2.0 调用），
实现在 MOSS Channel 体系内的同等能力。

## Design Index

- Key design documents: `design/`（本 feature 无独立设计文档，设计决策记录在本文中）
- Key discussion records: `discuss/`

## Key Decisions

### 1. 异步轮询模式（submit → poll → download → convert）

视频 API（`POST /api/v3/contents/generations/tasks`）是异步的：
提交后返回 `task_id`，需每 5s 轮询 GET 查询状态，完成后从 `video_url` 下载。

图片 API 是同步的（直接返回 URL），因此架构上最大的差异是 `video_generator.py`
必须包含**后台轮询循环**。

**实现方式**：`asyncio.create_task(self._poll_loop(...))` 非阻塞轮询。
`generate()` 提交后立即返回 task_id，不阻塞 Channel，Ghost 可继续说话。

**否掉**：在 `generate()` 内部同步轮询等 600s。理由：阻塞 Channel 过长，
Ghost 失去控制权，不符合 MOSS 的非阻塞哲学。

### 2. 输出格式：MP4 → WebM 转码

豆包 API 仅输出 MP4（H.264 + AAC）。moshi 的播放链路是
`rx.video() → PySide6 WebEngineView → 浏览器 <video>`，实际项目中所有视频
均已收敛到 WebM（VP9 + Opus），MP4 依赖系统解码器跨平台一致性差。

**管线**：
```
API 返回 mp4 url → 下载(2-5s) → LocalWebmStorage.put()（内部 ffmpeg VP9/Opus 3-20s）
```

转码耗时相对 API 生成时间（60-300s）可忽略（3-5%）。
转码由 `LocalWebmStorage.put()` 唯一负责，Generator 不做转码——消除双重编码。

**存储方案**：直接使用已有的 `src/framework/resources/local_video.py` 中的
`LocalWebmStorage`（scheme `local-webm`），不做 app 内自建。理由：已有实现
完备（JSONL 索引+文件系统+转换管线），与 moshi 的视频播放体系原生对接。

**ffmpeg 命令**：`ffmpeg -y -i input.mp4 -c:v libvpx-vp9 -b:v 0 -c:a libopus output.webm`

### 3. 三阶段状态模型

| 状态 | 含义 | Ghost 可见 | 面板可见 |
|------|------|-----------|---------|
| `pending` | 已提交给 API，等待中 | ✅ 命令返回值（task_id） | ✅ 蓝色呼吸卡片 |
| `running` | API queued/running，生成中 | ❌ 不通知（避免噪音） | ✅ 走字计时 |
| `completed` | 下载+转码完成，locator 可用 | ✅ Signal 通知 | ✅ 绿色完成卡片 |
| `failed` | API 错误/超时 | ✅ Signal 通知 | ✅ 红色错误卡片 |

**中间态不通知 Ghost**：API 的 queued/running 状态只在 PanelServer 暴露，不发 Signal。
只有终态（completed/failed）发 Signal，避免频繁打断 Ghost。这是与 genkits/image 一致的设计。

### 4. Signal 时机

只在完成或失败时发送一次 Signal，中间状态不发。
`emit_generation_signal(result)` 统一构造：COMPLETED → PRIORITY.NOTICE，FAILED → PRIORITY.ERROR。

**否掉**：每阶段都发 Signal。理由：视频生成分钟级，中间在排队/运行对 Ghost 无决策价值，
只会打断当前话题。

### 5. 参考输入：URL 列表

支持 `reference_images`、`reference_videos`、`reference_audios` 三个可选参数，
值均为逗号分隔的 URL 字符串。后续可打通 image channel 输出的 locator→URL 互操作，
但初版不做。

**否掉**：直接传 locator。理由：genkits/image 生成的图片存在本地，
对外只暴露 `pil-image://` locator，Seedance API 需要公网 URL。
locator→URL 转换需要 resource_server 介入，当前不做这个桥接。

### 6. 面板模式：复用 PanelServer + iframe

与 genkits/image 完全一致的模式：
- App 自带 panel.html（SSE 全量快照）
- PanelServer 监听 127.0.0.1:20884
- Home layout 经 `genvideo` pane（kind=panel, tier=float）iframe 内嵌

端口纪律：20880 resource_server、20881 reminder、20882 email、20883 genimg、20884 genvideo。

### 7. 只做豆包 Seedance 2.0

t2i 项目和 genkits/image 都只支持豆包（VOLCENGINE_API_KEY）。
视频同样从豆包开始，千问视频是完全不同的 API（同步模式），后续独立 feature。

## Implementation Notes

### 文件清单

```
.moss_ws/apps/genkits/video/
├── APP.md              # 补端口标注 20884
├── CLAUDE.md           # 更新
├── main.py             # 重写：Channel + PanelServer + snapshot
├── video_generator.py  # 新建：ABC + DoubaoVideoGenerator + IoC Provider
├── panel.html          # 新建：SSE 进度页
├── prompt_guide.md     # 新建：视频 prompt 写作指南
├── .env.example        # 新建
└── .gitignore          # 已有
```

### 核心架构：类图

```
VideoGenerationStatus(Enum)       # PENDING / RUNNING / COMPLETED / FAILED
VideoGenerationResult(BaseModel)  # 完整状态值对象

VideoGenerator(ABC)
  ├── generate(prompt, tag, *, ref_images, ref_videos, ref_audios,
  │            resolution, ratio, duration, generate_audio) → str | None
  └── get_state() → dict[str, VideoGenerationResult]

BaseVideoGenerator(ABC)
  ├── _state: dict[id, VideoGenerationResult]
  ├── _storage: LocalWebmStorage
  ├── _poll_tasks: dict[id, asyncio.Task]
  ├── _begin() / _finish()  → 状态写入助手
  └── _download_and_convert() → mp4 下载 + ffmpeg 转 webm

DoubaoVideoGenerator(BaseVideoGenerator)
  ├── TASK_ENDPOINT = "https://ark.cn-beijing.volces.com/api/v3/contents/generations/tasks"
  ├── DEFAULT_MODEL = "doubao-seedance-2-0-260128"
  ├── POLL_INTERVAL = 5, MAX_WAIT = 600
  ├── _submit_task() → api_task_id
  ├── _poll_loop(task_id, api_task_id) → 后台轮询到终态
  └── _extract_video_url() → 兼容 content object/array 两种格式

DoubaoVideoGeneratorProvider(Provider[VideoGenerator])
  └── factory: 从 Workspace 拿 assets/videos 目录 → LocalWebmStorage → DoubaoVideoGenerator
```

### 时序：完整生成周期

```
t=0s    Ghost: <genkits_video:generate prompt="夕阳跑马" duration=8 />
t=0s    → 返回 "v_abc123"（Ghost 可见）
t=0s    → PanelServer: status=pending
t=0s    → 后台: POST /tasks → api_task_id
t=5s    → 后台: GET /tasks → queued → PanelServer: running
t=10s   → 后台: GET → running（状态不变，不推 SSE）
...     → 每 5s 轮询，面板本地走字
t=85s   → 后台: GET → succeeded, video_url
t=87s   → 下载 mp4 完成
t=99s   → ffmpeg→webm 完成 → LocalWebmStorage.put()
t=99s   → PanelServer: completed, elapsed=99s
t=99s   → Signal → Ghost 收到通知
t=100s  → Ghost: <ui_reflex:append_videos locator="local-webm://..."/>
        → 视频出现在 home layout，用户看到
```

### 轮询实现细节

```python
POLL_INTERVAL = 5   # 秒
MAX_WAIT = 600      # 秒（10分钟）

async def _poll_loop(self, task_id, api_task_id):
    waited = 0
    while waited < MAX_WAIT:
        await asyncio.sleep(POLL_INTERVAL)
        waited += POLL_INTERVAL
        result = await self._check_status(api_task_id)
        status = result["status"]

        if status in ("queued", "running"):
            self._mark_running(task_id)  # 首次标记为 RUNNING
        elif status == "succeeded":
            video_url = self._extract_video_url(result)
            webm_path = await self._download_and_convert(video_url, task_id)
            locator = await self._store_webm(webm_path, ...)
            self._finish(task_id, COMPLETED, locator=locator)
            await emit_generation_signal(...)
            return
        elif status in ("failed", "cancelled", "expired"):
            self._finish(task_id, FAILED, error=status)
            await emit_generation_signal(...)
            return

    self._finish(task_id, FAILED, error="timeout: 600s")
    await emit_generation_signal(...)
```

### Channel 命令设计

```python
chan = new_channel(
    name="text_to_video",
    description="文生视频/图生视频:用文字 prompt 生成视频(text-to-video/image-to-video)。"
    "返回 task_id，完成后通过 Signal 通知 Ghost。",
)

@chan.build.command(name="generate", blocking=False, timeout=600.0)
async def generate(
    prompt: str,
    tag: str = "",
    reference_images: str = "",    # 逗号分隔 URL
    reference_videos: str = "",    # 逗号分隔 URL
    reference_audios: str = "",    # 逗号分隔 URL
    resolution: str = "720p",      # 480p/720p/1080p/4k
    ratio: str = "16:9",           # 16:9/9:16/1:1/4:3/3:4/21:9/adaptive
    duration: int = 5,             # 4-15s 或 -1 智能
    generate_audio: bool = True,
) -> str | None:
```

### 后续

- home layout 的 `home/app_endpoints.yaml` 补 `genvideo: http://127.0.0.1:20884`
- home layout 的 `panes.py` 补 genvideo PaneSpec（kind=panel, tier=float）
- 以上变更不在本 feature scope，另开 PR

---

## 实现记录 (2026-07-22)

### 已创建/修改文件

```
.moss_ws/apps/genkits/video/
├── video_generator.py  # 新建：VideoGenerator ABC + DoubaoVideoGenerator + Provider
├── main.py             # 重写：Channel(text_to_video) + PanelServer(20884) + Signal 通知
├── panel.html           # 新建：SSE 进度页，四状态 pending/running/completed/failed
├── prompt_guide.md      # 新建：视频 prompt 写作指南
├── .env.example         # 新建：VOLCENGINE_API_KEY 模板
├── .env                 # 新建：从 image app 复制 API key
├── APP.md               # 更新：标注端口 20884
└── CLAUDE.md            # 更新：架构说明 + 实现状态
```

### Framework 修复

`src/framework/resources/local_video.py` — `LocalWebmStorage.put()`:
- **问题**：强制使用源文件的 stem 作为文件名，忽略 `item.info.file_name`
- **影响**：临时文件（`tmpg092cu05.webm`）的名字被写进 JSONL，locator 路径与实际文件名不一致
- **修复**：`webm_filename = item.info.file_name or f"{source_path.stem}.webm"`，允许调用者指定文件名
- **对照**：父类 `LocalVideoStorage.put()` 已有 `meta.file_name or source_path.name` 的兼容逻辑，
  `LocalWebmStorage.put()` 漏掉了

### 存储流程（与 image 对照）

| | image | video |
|---|---|---|
| **存储类** | `LocalImageStorage` | `LocalWebmStorage` |
| **scheme** | `pil-image` | `local-webm` |
| **locator** | `pil-image://workspace-assets/{uuid}` | `local-webm://workspace-assets/genvideo_{task_id}.webm` |
| **path 来源** | 自动 uuid | 显式设 `genvideo_{task_id}.webm` |
| **file_name 来源** | `{path}.{fmt}` 自动 | 显式设，确保与 locator path 一致 |
| **数据目录** | `.moss_ws/assets/pil-image/` | `.moss_ws/assets/videos/local-webm/` |
| **索引文件** | `.moss_ws/assets/pil-image/pil-image.jsonl` | `.moss_ws/assets/videos/local-webm.jsonl` |

**关键设计差异**：image 的 `_download_and_store()` 不设 path/file_name，让 `LocalImageStorage.put()` 自动生成 uuid，事后用唯一 locator 引用。video 的 `_store_webm()` 显式设置 path/file_name 为 `genvideo_{task_id}.webm`，因为视频文件名需要可读追溯（视频生成耗时长、成本高，不能是无意义 uuid）。

### 实测结果

端到端测试：`一只猫在窗边打哈欠`（5s, 720p, 无音频）

```
提交 → pending(5s) → running(10s-215s) → 下载 mp4 + ffmpeg → completed(220s)
输出: local-webm://workspace-assets/genvideo_{task_id}.webm (647KB)
```

管线全部走通：API 提交 ✅ → 轮询 ✅ → mp4 下载 ✅ → ffmpeg VP9/Opus ✅ → JSONL 登记 ✅ → locator 返回 ✅

### 查看路径

- genkits image 实现（对照）：`.moss_ws/apps/genkits/image/main.py`、`image_generator.py`
- genkits image feature（参照）：`.ai_partners/features/workstreams/2026/07/genkits-image-home-embed/FEATURE.md`
- t2i 参考实现：`/Users/scy/Documents/code/t2i/core/video_gen.py`
- LocalWebmStorage（已修复）：`src/framework/resources/local_video.py`（`LocalWebmStorage` 类）
- PanelServer：`src/framework/apps/panel_server.py`

## 修复记录 (2026-07-22)

### 双重编码消除

**问题**：`BaseVideoGenerator._download_and_convert()` 将 mp4 转 webm 后，传给
`LocalWebmStorage.put()` 又调 ffmpeg 重编码一次，浪费一次 ffmpeg 子进程 + I/O。

**修复**：删除 `BaseVideoGenerator._encode_to_webm()`，将 `_download_and_convert()`
重命名为 `_download_mp4()`（只下载），转码统一由 `LocalWebmStorage.put()` 负责。
与之配套，`_store_webm()` 重命名为 `_store_video()`，接收 mp4 路径并在存储后清理临时文件。

### Submit 失败 Signal 缺失

**问题**：`generate()` 在 submit 失败时返回 `None`，导致 `_watch_completion()`
静默退出，Ghost 无 Signal 通知。

**修复**：`generate()` 在 submit 失败时返回 `task_id`（非 `None`），
`_watch_completion()` 检测到 FAILED 状态后正常发送 Signal。

## 诊断记录 (2026-07-23)

会话 transcript：`0723.md`（视频生成无响应、面板空白、Dynamic 无 pending 任务的完整 moment 日志）。

### 问题一：bringup 启动失败（锁冲突）

**症状**：`moss apps start genkits/video` 失败，stderr：
```
RuntimeError: Matrix failed to lock moss-cell-app-genkits_video
```

**根因**：之前 `moss apps test genkits/video`（17:03）残留进程（PID 68835）持有 `FileLocker`（fcntl.flock），新进程 `acquire(timeout=3.0)` 失败。

锁机制：`ghoshell_moss/host/matrix.py:618-620` — `Matrix.__aenter__` 必须获取进程互斥锁，保证同一 App 单实例。`FileLocker` 使用 `fcntl.flock` + 文件写 PID，位于 `.moss_ws/runtime/locks/moss-cell-app-genkits_video.lock`。

**修复**：`kill` 残留进程 → 内核释放 flock。注意 `kill -9` 不会触发 `finally: release()`，但内核随 fd 关闭自动释放 flock。

### 问题二：视频生成无响应（进程静默死亡）

**症状（来自 0723.md）**：
```
16:44:18  genkits/video 启动（PID 22156），panel 就绪
16:44:29  用户请求风景图 → genkits_image 正常完成
16:45:58  Ghost 发出 <apps.genkits_video:generate prompt="胖变瘦" duration=8>
          → 无 COMMAND-RESULT
          → Ghost 乐观回复"正在生成..."（nonblocking，不知道失败）
16:46:25  用户问"能看到视频进度吗"
          → channel_context 返回"当前无正在生成的任务"
          → Ghost: "没有视频在生成"
16:46:40  打开视频面板 → 空白（state 为空）
```

**诊断过程**：
1. 检查 stderr：只有三次启动记录（14:48 [11621]、16:24 [20721]、16:44 [22141]），之后**无任何 crash 堆栈**
2. 检查 stdout：**0 字节**（完全空，缓冲丢失或输出被重定向）
3. 检查进程：`kill -0 22156` → **no such process**（已死亡）
4. 检查系统日志：无 OOM、无 crash 记录
5. 锁文件 stale：内容为 22156（死 PID）
6. `respawn: false` → 不是 Circus 重启，三次启动是手动拉起的

**根因假设**（需下次日志确认）：
- 进程在 `await _matrix.provide_channel(chan)` 处阻塞
- Zenoh/Matrix 连接断开 → `provide_channel()` 返回 → `finally: panel.cleanup()` → 进程干净退出
- 因为没有异常抛出，stderr 无 crash 堆栈，看起来像"静默消失"
- 间隔缩短（96min → 20min → ?）暗示连接不稳定性增加

**根本问题**：`genkits/video` 不在 Mode 的 `bringup_apps` 中 → 不是自动管理 → 进程死了没人知道 → Ghost 调用时 Channel 不可用 → `blocking=False` 命令静默失败 → Ghost 不知道失败。

另外，`genkits/*` 不在 Mode 的 `apps` 白名单中（只有 `browsers/*`, `games/*`, `tools/*`, `ui/*`, `sensors/*`），但实际 genkits_image 能正常工作，说明白名单未严格拦截 Channel 调用。

### 已实施：日志增强（20 个监控点）

为捕获下次启动的完整执行路径，在 `main.py` 和 `video_generator.py` 中添加了 stderr 直写日志：

**main.py** — 进程生命周期：
- `sys.excepthook`：捕获所有未处理异常 `UNHANDLED: {type}: {msg}`
- `main()`: starting → provider registered/NO KEY → panel starting/started → providing channel → **provide_channel returned（死亡关键点）** → exited
- `generate()` handler: called → fetching generator → got generator → calling generate → returned task_id → watcher created
- `channel_context()`: state has N tasks / KeyError

**video_generator.py** — 生成器状态机：
- `factory()`: creating generator (api_key=set/MISSING)
- `_begin()` / `_finish()`: 任务创建/终态
- `generate()`: submit OK（含 api_task_id）/ submit FAILED（含异常信息）
- `_poll_loop()`: 每次状态查询（queued/running + waited秒）、succeeded（video_url 是否存在）、API failed/expired（含错误码）、TIMEOUT after 600s
- `_store_video()`: transcoding start / done（含 locator）

所有日志使用 `print(..., file=sys.stderr, flush=True)` 确保立即落盘不丢失。

### 暂未解决

进程静默死亡的确切原因——等下次启动后从新日志确认。最可能的是 Zenoh/Matrix 连接断开导致 `provide_channel()` 返回。如果是，需要加重连逻辑或在 bringup 中管理生命周期。

### 待办

- [ ] 监控下次启动日志，确认进程死亡原因
- [ ] 考虑将 `genkits/video` 加入 Mode `bringup_apps` 或在 Mode 的 `apps` 白名单中补 `genkits/*`
- [ ] `genkits_image` 同样不在白名单但能工作——确认 channel 调用是否绕过白名单检查