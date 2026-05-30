---
title: Vision Optimization
status: draft
priority: P1
created: 2026-05-30
updated: 2026-05-30
depends: [moss-upgrade]
milestone:
description: >-
  重构视觉模块的线程模型、类拓扑和项目结构，修复已知的线程安全和内存泄漏问题。
---

# Vision Optimization

## Motivation

当前视觉模块存在三类严重问题：

1. **线程安全 bug**：`known_faces` 字典无锁并发读写、`target_track_name` 锁使用不一致、`CameraFrame.copy()` 浅拷贝导致跨线程共享 numpy 引用
2. **内存泄漏**：InsightFace 全局 ImageCache 持续增长（每次 `app.get()` 写入永不释放）、每帧 3-4 份独立副本、ONNX 配置通过禁掉内存池来换取低内存（牺牲性能）
3. **架构混乱**：四种不同的 "frame" 命名、CameraWorker 职责过重（检测+识别+追踪+标注+存储）、轮询而非事件驱动、VideoRecorder 走两条不同的帧源路径

这些问题的根因不是某一行的错误，而是**类拓扑和线程模型一开始就没有清晰的设计**，之后在迭代中不断打补丁加深了混乱。

## Current Architecture (As-Is)

### Thread Topology

```
FrameHub._loop              [thread, 25fps]    唯一摄像头读取
  │  get_latest_frame() [Lock, copy]
  ▼
CameraWorker.working_loop   [thread, ~5fps]    检测+识别+追踪+标注+存储
  │  get_latest_frame() [Lock, copy]
  ├──→ HeadTracker.run      [async, 50fps]     头部电机驱动
  ├──→ Head.context_msgs    [async]            LLM context
  ├──→ Vision.look/enroll   [async]            MOSS commands
  └──→ VideoRecorderWorker  [thread, ~10fps]   录像
```

### Known Bugs

| # | Bug | 严重度 | 位置 |
|---|-----|--------|------|
| 1 | `known_faces` 字典无锁并发读写，`recognize()` 迭代时 `enroll()` 可能修改 → RuntimeError | 高 | face_recognizer.py:222 |
| 2 | `target_track_name` 锁使用不一致：120 行用锁读，140 行不用锁读 | 中 | camera_worker.py:140 |
| 3 | `CameraFrame.copy()` 浅拷贝：Position 对象共享引用，内部 numpy array 可能被 InsightFace 复用覆盖 | 低 | model.py:66-73 |
| 4 | InsightFace `image.ImageCache.data.clear()` 是给全局泄漏打补丁 | 高 | face_recognizer.py:71,99 |
| 5 | 每帧 3-4 份拷贝：FrameHub copy → CameraWorker copy → CameraFrame image + raw_image | 中 | camera_worker.py:245-265 |
| 6 | ONNX 禁掉内存池（`enable_cpu_mem_arena=False`）换低内存 | 中 | magic.py:31-33 |
| 7 | 死代码：`elif self.last_face_detected_time is None ... pass` | 低 | camera_worker.py:181-184 |

### Naming Confusion

代码中有四种东西都叫 "frame"：

| 出现位置 | 实际类型 | 含义 |
|---------|---------|------|
| `frame_hub._latest_frame` | `NDArray` | 原始 BGR 图像 |
| `camera_worker.latest_frame` | `CameraFrame` | 含位置+追踪+图像的数据类 |
| `camera_worker.working_loop` 局部 `frame` | `NDArray` | 从 FrameHub 取的 BGR |
| `head_tracker.latest_frame` | `CameraFrame` | 从 CameraWorker 取的数据类 |

### Current File Structure

```
camera/
├── camera_worker.py    # 检测+识别+追踪+标注+存储 (270 lines, 太多职责)
├── face_recognizer.py  # InsightFace 封装 + known_faces 管理
├── frame_hub.py        # 单一摄像头读取
├── model.py            # Position, KnownFace, CameraFrame
├── drawer.py           # 人脸框绘制
└── magic.py            # ONNX monkey-patch (脆弱)
```

## Proposed Architecture (To-Be)

### Design Principles

1. **单一入口**：FrameProcessor 是视觉数据的唯一来源，消费者不需要知道内部实现
2. **职责正交**：FrameProcessor 输出 facts（谁在画面里），HeadTracker 做 decisions（看谁、怎么动）
3. **线程安全内置**：FaceRecognizer 加锁保护 known_faces，ProcessedFrame 不可变快照
4. **快慢双路径**：InsightFace 检测节流在慢路径，tracking 计算（纯几何）每帧都跑快路径
5. **最小拷贝**：ProcessedFrame 只存一份 image，消费者通过 lock 共享引用
6. **消灭冗余概念**：没有独立 Hub、没有 CameraCapture、没有 FaceTracker 类

### Final Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                                                                   │
│  ┌──────────────────────────────────────────────────────────┐    │
│  │         FrameProcessor [thread, max 25fps]                 │    │
│  │                                                            │    │
│  │  职责: 采集 + 检测 + 识别。                                │    │
│  │  输出: ProcessedFrame { image, positions[], timestamp }   │    │
│  │                                                            │    │
│  │  _loop():                                                  │    │
│  │    raw = mini.media.get_frame()   ← 唯一摄像头读点          │    │
│  │    if raw is None: continue                                │    │
│  │                                                            │    │
│  │    if tick % N == 0:              ← 慢路径，~8fps           │    │
│  │      dets = detector.detect(raw.copy())            # copy: InsightFace may mutate input                    │    │
│  │      for d in dets:                                        │    │
│  │        d.name, _ = recognizer.match(d.embedding)           │    │
│  │      self._cached_dets = dets                              │    │
│  │                                                            │    │
│  │    with self._lock:               ← 快路径，每帧都跑        │    │
│  │      self._latest = ProcessedFrame(                        │    │
│  │        image = raw.copy(),  # copy: next get_frame() would overwrite                                  │    │
│  │        positions = self._cached_dets,                       │    │
│  │        timestamp = time.monotonic(),                        │    │
│  │      )                                                     │    │
│  │      self._version += 1                                    │    │
│  │                                                            │    │
│  │    time.sleep(max(0, 1/25 - elapsed))                     │    │
│  │                                                            │    │
│  │  ┌──────────────────────────────────────────────────┐      │    │
│  │  │ 内部 (同线程调用，零锁):                           │      │    │
│  │  │                                                   │      │    │
│  │  │  FaceDetector        FaceRecognizer [Lock]        │      │    │
│  │  │  InsightFace          known_faces CRUD            │      │    │
│  │  │  detect(bgr)→[Det]    match(emb)→(name,score)    │      │    │
│  │  │  自动清理缓存          add/remove/rename          │      │    │
│  │  └──────────────────────────────────────────────────┘      │    │
│  │                                                            │    │
│  │  public:                                                   │    │
│  │    get_latest() → (ProcessedFrame | None, version: int)   │    │
│  │    start() / stop()                                        │    │
│  └────────────────────────┬─────────────────────────────────┘    │
│                           │                                       │
│                    get_latest()                                    │
│                           │                                       │
│     ┌─────────────────────┼───────────────────┐                   │
│     ▼                     ▼                   ▼                   │
│  ┌──────────────┐  ┌─────────────────┐  ┌──────────────────┐     │
│  │ HeadTracker  │  │ Vision + Head   │  │ VideoRecorder    │     │
│  │ [async task] │  │ [async]         │  │ [thread]          │     │
│  │              │  │                 │  │                   │     │
│  │ set_target() │  │ look()          │  │ image → ffmpeg   │     │
│  │  → run() 循环│  │ enroll()        │  │                   │     │
│  │              │  │ unenroll()      │  │                   │     │
│  │ run():       │  │ rename()        │  │                   │     │
│  │  find target │  │ context_msgs()  │  │                   │     │
│  │  look_at()   │  │                 │  │                   │     │
│  │  *0.6 scale  │  │                 │  │                   │     │
│  │  SmoothFilter│  │                 │  │                   │     │
│  │  set_target()│  │                 │  │                   │     │
│  │              │  │                 │  │                   │     │
│  │ track_lost:  │  │                 │  │                   │     │
│  │  2s → 插值   │  │                 │  │                   │     │
│  │  10s → 清    │  │                 │  │                   │     │
│  └──────────────┘  └─────────────────┘  └──────────────────┘     │
│                                                                   │
│  线程: 2 (FrameProcessor + VideoRecorder)                         │
│  文件: camera/{processor, detector, recognizer, models, onnx_config}│
│  消失: FrameHub, CameraWorker, CameraCapture, VisionHub,         │
│        FaceTracker, drawer, magic                                │
│  公开类: FrameProcessor (其余都是内部实现)                         │
│                                                                   │
└──────────────────────────────────────────────────────────────────┘
```

### Key Design Decisions

#### 1. FrameProcessor 自己就是入口，不需要独立 Hub

理由：
- 所有消费者都用 `get_latest()` 同步快照，没有一个需要 `wait_frame()` 事件通知
- 增加独立 Hub 只多一个类、多一层间接、多一把锁，没有收益
- `get_latest()` 在 Lock 内返回引用，消费者共享同一份 ProcessedFrame，零额外拷贝

#### 2. 追踪逻辑全部在 HeadTracker，不在 FrameProcessor

FrameProcessor 只输出 ProcessedFrame { image, positions[], timestamp }。它不知道"追踪"是什么。

HeadTracker 承担完整的视觉伺服 pipeline：

```
[追踪中] ──face found──▶ look_at + SmoothFilter → set_target
     │
     └──face lost──▶ [等待 2s] ──still lost──▶ [插值 1s] ──done──▶ neutral
                              │                              │
                              └──face back──▶ [追踪中]        │
                                                             │
                                              [计时 10s] ──▶ 清 target + stop
```

对比旧架构：
- `look_at_image()` 调用从 CameraWorker 线程移到 HeadTracker async context
- `*0.6` 缩放系数留在 HeadTracker
- 平滑插值逻辑从 CameraWorker 移到 HeadTracker

#### 3. 快慢双路径解耦帧率约束

```
慢路径 (每 N 帧):  raw → detector.detect() → recognizer.match() → 更新 _cached_dets
快路径 (每帧):      raw → raw.copy() + _cached_dets → ProcessedFrame → get_latest()
```

- InsightFace 推理耗时 ~100ms，只在慢路径执行，不拖快路径
- 检测滞后 1 帧（40ms @ 25fps），人脸移动速度远低于此，不可感知
- 外部消费者始终以 25fps 拿到最新图像 + 最近一次检测结果

#### 4. ProcessedFrame 是最小化的事实快照

ProcessedFrame 包含三个字段：

- image — BGR 格式的单份帧副本
- positions — 画面中的人脸列表（可能是上一次检测缓存的结果）
- timestamp — monotonic 采集时刻

对比旧 CameraFrame 6 字段，砍掉了 tracking offsets、track_name、track_lost、raw_image。这些要么是 HeadTracker 内部状态，要么是冗余数据。

#### 5. FaceRecognizer 内置锁

FaceRecognizer 接口约束：

- match(embedding) — 在 Lock 内遍历 known_faces，返回 (name|None, score)
- add_known_face / remove_known_face / rename_known_face — 在 Lock 内修改 + 持久化
- get_known_faces — Lock 内返回名字快照
- crop_face_from_bbox — 无状态工具方法，不需要锁

锁内写 JSON 可能耗时几十 ms，enroll 是低频操作，这个代价可接受。

#### 6. InsightFace 内存管理

- `FaceDetector` 内部持有 `app` 实例
- `detect()` 方法内 try/finally 确保 `image.ImageCache.data.clear()`
- 不再依赖外部调用者记得清理
- `onnx_config.py` 替代 `magic.py` 的 monkey-patch 方式

### New File Structure

```
camera/
├── processor.py      # FrameProcessor（唯一公开类）
├── detector.py       # FaceDetector（InsightFace 封装，内部组件）
├── recognizer.py     # FaceRecognizer（known_faces + Lock，内部组件）
├── models.py         # ProcessedFrame, Position, KnownFace, Detection
├── onnx_config.py    # ONNX SessionOptions 工厂
└── __init__.py
```

5 个文件，1 个公开类。每个文件单一职责。

### Additional Design Notes

这些是实现时容易踩坑的点，提前说清楚。

#### Detection 与 Position 是两个类型

当前系统只有 Position，FaceRecognizer 同时做检测和识别，输出一个混合了未识别面部的列表。拆成 FaceDetector + FaceRecognizer 后，需要两个类型来承载不同阶段的数据：

- **Detection**：FaceDetector 的原始输出 — bbox、embedding（512d）、confidence。此时还不知道是谁
- **Position**：FaceRecognizer 匹配后的输出 — 在 Detection 基础上增加 center（归一化坐标）、name、is_recognized

这样做的好处：
- 检测和识别的职责边界由类型系统表达，不会混
- FaceDetector 只依赖 InsightFace，FaceRecognizer 只依赖 known_faces 字典，各自可独立测试
- HeadTracker / Vision 等消费者只接触 Position，不需要知道 Detection 的存在

#### 消费者数据安全

`get_latest()` 在 Lock 内返回 `(ProcessedFrame, version)` 的引用。消费者持有引用期间，下一次 `_loop()` 迭代创建**新的** ProcessedFrame 赋给 `self._latest`，不会修改旧对象。ProcessedFrame.image 是 `raw.copy()` 创建的独立 numpy 数组，positions 引用的 Position 列表在两次慢路径之间保持不变。因此消费者不需要额外拷贝，可以安全持有返回值。旧 ProcessedFrame 在所有引用释放后由 GC 正常回收。

#### FaceDetector / FaceRecognizer 切分边界

旧 FaceRecognizer 从 `__init__` 接收模型参数（model_name、det_thresh、det_size、device）和识别参数（recognition_threshold、known_faces_storage）。切分原则：

- **FaceDetector 拿走模型参数**：持有 InsightFace `app` 实例，暴露 `detect(bgr) → list[Detection]`。内部自动处理 ImageCache 清理
- **FaceRecognizer 只保留识别逻辑**：持有 known_faces 字典（Lock 保护），暴露 `match(embedding) → (name|None, score)` 和 `add/remove/rename/get_known_faces/crop_face_from_bbox`
- 两者之间通过 embedding（512d float32 数组）传递，不共享任何可变状态

#### ONNX 从 monkey-patch 到显式配置

旧方案在 `magic.py` 模块导入时替换 `model_zoo.get_model`，全局副作用、隐式、调试困难。新方案约束：

- ONNX SessionOptions 的创建集中在 `onnx_config.py`，作为纯函数暴露
- FaceDetector 初始化时显式接收配置，不依赖模块级状态
- `enable_cpu_mem_arena` 和 `enable_mem_pattern` 的关闭仍然保留（已验证的降内存手段），但作为参数而非隐式行为

#### 旧→新 映射表

Phase 2 实现时需要在旧代码和新位置之间导航：

| 旧位置 | 新位置 | 说明 |
|--------|--------|------|
| CameraWorker.working_loop — 取帧 | FrameProcessor._loop — 内联 get_frame() | FrameHub 消失 |
| CameraWorker — InsightFace 调用 | `detector.py` FaceDetector.detect() | 独立类 |
| FaceRecognizer.__init__ — model 参数 | FaceDetector + `onnx_config.py` | 移走 |
| FaceRecognizer.get_face_positions() | FrameProcessor._loop 内联调用 detector + recognizer | 编排逻辑上移 |
| FaceRecognizer.recognize() | `recognizer.py` FaceRecognizer.match() | 加锁 |
| CameraWorker — look_at + 偏移计算 | `head_tracker.py` HeadTracker.run() | 线程→async |
| CameraWorker — 插值回 neutral | `head_tracker.py` HeadTracker._handle_lost() | 线程→async |
| CameraWorker.face_tracking_lock | 删除（look_at 不再跨线程） | — |
| FrameHub | 删除 | FrameProcessor 内联 |
| drawer.draw_detections | 删除 | 不再绘制标注 |
| magic.get_model | `onnx_config.py` 纯函数 | monkey-patch→工厂 |
| CameraFrame (6字段) | ProcessedFrame (3字段) | 砍掉追踪状态 |
| CameraFrame.raw_image | 删除 | 仅 enroll 临时需要时可从 image 转 |
| CameraWorker.set_target_track_name() | HeadTracker.set_target() | 只改入口 |

#### HeadTracker 的 run() 频率

旧设计 `asyncio.sleep(0.02)` 50fps 控制频率。新设计保持这个频率，通过 `version` 去重跳过重复帧。实际电机指令下发频率由 SmoothFilter 的 `min_movement_threshold` 自然控制（微小位移不下发命令）。这样帧率变化不影响控制质量。

### Migration Strategy

**Phase 1 — 修复 bug（不改结构）**

- FaceRecognizer 加锁（fix #1）
- CameraWorker target_track_name 锁一致化（fix #2）
- 删除死代码（fix #7）
- 加固 InsightFace 内存清理
- 可直接合并到 moss-upgrade

**Phase 2 — 重构结构（保持外部接口兼容）**

- 新建 `camera/processor.py`、`detector.py`、`onnx_config.py`
- 迁移 `face_recognizer.py`（加锁重构）→ `recognizer.py`
- 迁移 `model.py` → `models.py`（CameraFrame → ProcessedFrame）
- HeadTracker 重构：收入 `look_at`、插值、track_lost 完整状态机
- 消费者迁移到 FrameProcessor.get_latest()
- 删除旧文件：frame_hub, camera_worker, drawer, magic
- Head、Vision 的 MOSS 命令接口不变（move/reset/start_tracking_face 等方法签名保持），但构造函数依赖从 CameraWorker 改为 FrameProcessor

**Phase 3 — 优化**

- 评估帧 buffer 池化
- Python 3.12 + 新版 ONNX 验证
- VideoRecorder 路径统一和优化（待深入评估，见下方）

## VideoRecorder Pending Investigation

VideoRecorder 当前有独特的架构问题，Phase 2 中只做最小迁移（从 FrameHub/CameraWorker 切到 FrameProcessor.get_latest()），不做重构。以下问题需要后续单独评估：

- **双帧源路径**：当前 `frame_source` 配置在 raw/annotated 间切换，新架构下 annotated 模式面临删减，需要确认是否影响上层功能
- **线程开销**：VideoRecorder 自己开一个线程 + ffmpeg 子进程，是否可以用更轻的方式（比如直接写到文件而非 pipe 给 ffmpeg？或者改为按需启动而非常驻？）
- **从 FrameProcessor 读帧的拷贝问题**：当前 25fps 录制意味着每帧都要 `get_latest()` → `.tobytes()` 序列化，内存吞吐需要实测
- **MicHub 和帧数据的对齐**：录制音画同步依赖 monotonic 时间戳，但相机帧和音频使用独立时钟源，是否有漂移风险

这些不影响 Phase 1/2 的实施，但 Phase 3 开始前需要完成评估。

## Rejected Alternatives

- **不改结构，只修 bug** — 类拓扑的混乱会在后续 Proactive Interaction 开发中持续制造问题，不值得拖延
- **全异步化（把 FaceDetector 改为 async）** — InsightFace ONNX 推理是 CPU 密集型，放 async 会阻塞事件循环。线程做推理是对的
- **引入 multiprocessing** — 跨进程共享 numpy 的复杂度远超收益
- **引入独立 VisionHub** — 所有消费者用 `get_latest()` 同步快照即可，不需要事件通知层。Hub 只增加了类和锁，没有实际收益
- **CameraCapture 独立线程** — 只有 FrameProcessor 一个消费者，不需要单独的采集线程
- **FaceTracker 独立类** — 偏移计算、插值、track_lost 是 HeadTracker 的视觉伺服逻辑，不应拆开
