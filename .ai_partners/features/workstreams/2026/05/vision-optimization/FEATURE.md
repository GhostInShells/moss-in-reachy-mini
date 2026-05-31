---
title: Vision Optimization
status: draft
priority: P1
created: 2026-05-30
updated: 2026-05-31
depends: [moss-upgrade]
milestone:
description: >-
  重构视觉模块的线程模型、类拓扑和项目结构；基于 MOSS 原生架构重新设计人脸录入流程，使其成为可独立复用的 App。
---

# Vision Optimization

## Revival Guide

> 第一次接手这个 feature 先看这里。**必须看完架构图再往下读。**

**一句话**：把当前 4 线程、6 文件、CameraWorker 一头独大的混乱视觉模块，重构成 3 线程、5 文件、FrameProcessor 单一入口的精简架构。

**目标架构图**：

```
┌──────────────────────────────────────────────────────────────────┐
│                                                                   │
│  ┌──────────────────────────────────────────────────────────┐    │
│  │         FrameProcessor [thread, max 25fps]                 │    │
│  │                                                            │    │
│  │  职责: 采集 + 检测 + 识别。                                │    │
│  │  输出: ProcessedFrame { image, positions[], timestamp }   │    │
│  │                                                            │    │
│  │  _loop() 每帧执行:                                          │    │
│  │    1. mini.media.get_frame() — 唯一摄像头读点              │    │
│  │    2. 慢路径 (每 N 帧): detector + recognizer → 更新缓存   │    │
│  │    3. 快路径 (每帧): raw.copy() + 缓存 → ProcessedFrame   │    │
│  │    4. Lock 内替换 _latest, version++                     │    │
│  │    5. 自适应 sleep 补齐 25fps 间隔                        │    │
│  │                                                            │    │
│  │  ┌──────────────────────────────────────────────────┐      │    │
│  │  │ 内部 (同线程调用，零锁):                           │      │    │
│  │  │  FaceDetector        FaceRecognizer [Lock]        │      │    │
│  │  │  InsightFace          known_faces CRUD            │      │    │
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
│  │              │  │ context_msgs()  │  │                   │     │
│  │ run():       │  │                 │  │                   │     │
│  │  find target │  │                 │  │                   │     │
│  │  look_at()   │  │                 │  │                   │     │
│  │  SmoothFilter│  │                 │  │                   │     │
│  │  set_target()│  │                 │  │                   │     │
│  │              │  │                 │  │                   │     │
│  │ track_lost:  │  │                 │  │                   │     │
│  │  2s → 插值   │  │                 │  │                   │     │
│  │  10s → 清    │  │                 │  │                   │     │
│  └──────────────┘  └─────────────────┘  └──────────────────┘     │
│                                                                   │
│  线程: 3 (FrameProcessor, HeadTracker, VideoRecorder)             │
│  消失: FrameHub, CameraWorker, CameraCapture, VisionHub,         │
│        FaceTracker, drawer, magic                                │
│  公开: FrameProcessor (其余内部实现)                               │
└──────────────────────────────────────────────────────────────────┘
```

**关键设计决策（理解 why）**：

1. FrameProcessor 自己就是入口，不需要独立 VisionHub
2. 追踪逻辑（look_at、插值、track_lost）全部在 HeadTracker，FrameProcessor 只管输出 "画面里有什么"
3. 快慢双路径：InsightFace 检测节流（~8fps 慢路径），tracking 计算每帧都跑（25fps 快路径）
4. ProcessedFrame 只有 3 个字段（image、positions、timestamp），旧 CameraFrame 的 6 个字段砍掉追踪状态冗余

**依赖关系**：

```
moss-upgrade (前置，已完成)
  └── vision-optimization (本 feature)
        └── proactive-interaction (后置，依赖视觉模块稳定)
```

**怎么开始**：

1. 读 Motivation → 理解为什么要做
2. 读 Current Problems → 理解现有 7 个 bug + 架构问题
3. 读 Key Design Decisions → 理解 6 个设计决策 + Rejected Alternatives
4. 按 Migration Strategy 三阶段推进
5. Phase 2 实现时参考 Old→New Mapping 表

**代码位置**：

| 关注点 | 路径 |
|--------|------|
| 当前视觉模块 | `src/moss_in_reachy_mini/camera/` (6 文件) |
| 消费者 | `components/vision.py`, `components/head_tracker.py`, `components/head.py` |
| 启动入口 | `.moss_ws/apps/body/reachy_mini/main.py` |
| 录像 | `video/recorder_worker.py` (待后续评估) |

## Motivation

当前视觉模块存在三类严重问题，根因不是某一行的错误，而是**类拓扑和线程模型一开始就没有清晰的设计**，之后在迭代中不断打补丁加深了混乱。

1. **线程安全 bug**：`known_faces` 字典无锁并发读写、`target_track_name` 锁使用不一致、`CameraFrame.copy()` 浅拷贝导致跨线程共享 numpy 引用
2. **内存泄漏**：InsightFace 全局 ImageCache 持续增长（每次 `app.get()` 写入永不释放）、每帧 3-4 份独立副本、ONNX 配置通过禁掉内存池来换取低内存（牺牲性能）
3. **架构混乱**：四种不同的 "frame" 命名、CameraWorker 职责过重（检测+识别+追踪+标注+存储）、轮询而非事件驱动、VideoRecorder 走两条不同的帧源路径

## Current Problems

### Thread Topology (As-Is)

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

## Target Design

### Design Principles

1. **单一入口**：FrameProcessor 是视觉数据的唯一来源，消费者不需要知道内部实现
2. **职责正交**：FrameProcessor 输出 facts（谁在画面里），HeadTracker 做 decisions（看谁、怎么动）
3. **线程安全内置**：FaceRecognizer 加锁保护 known_faces，ProcessedFrame 不可变快照
4. **快慢双路径**：InsightFace 检测节流在慢路径，tracking 计算（纯几何）每帧都跑快路径
5. **最小拷贝**：ProcessedFrame 只存一份 image，消费者通过 lock 共享引用
6. **消灭冗余概念**：没有独立 Hub、没有 CameraCapture、没有 FaceTracker 类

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

### Thread Model

3 线程：FrameProcessor（采集+检测+识别）、HeadTracker（async task，视觉伺服）、VideoRecorder（录像）。

消失的组件：FrameHub、CameraWorker、CameraCapture、VisionHub、FaceTracker、drawer、magic。

## Key Design Decisions

### 1. FrameProcessor 自己就是入口，不需要独立 Hub

所有消费者都用 `get_latest()` 同步快照，没有一个需要 `wait_frame()` 事件通知。增加独立 Hub 只多一个类、多一层间接、多一把锁，没有收益。`get_latest()` 在 Lock 内返回引用，消费者共享同一份 ProcessedFrame，零额外拷贝。

### 2. 追踪逻辑全部在 HeadTracker，不在 FrameProcessor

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

变化：`look_at_image()` 从 CameraWorker 线程移到 HeadTracker async context；`*0.6` 缩放系数留在 HeadTracker；平滑插值逻辑从 CameraWorker 移到 HeadTracker。旧 `face_tracking_lock` 删除（look_at 不再跨线程）。

HeadTracker 的 `run()` 保持 ~50fps（`asyncio.sleep(0.02)`），通过 `version` 去重跳过重复帧。电机指令下发频率由 SmoothFilter 的 `min_movement_threshold` 自然控制。

### 3. 快慢双路径解耦帧率约束

```
慢路径 (每 N 帧):  raw → detector.detect() → recognizer.match() → 更新 _cached_dets
快路径 (每帧):      raw → raw.copy() + _cached_dets → ProcessedFrame → get_latest()
```

InsightFace 推理耗时 ~100ms，只在慢路径执行，不拖快路径。检测滞后 1 帧（40ms @ 25fps），人脸移动速度远低于此，不可感知。外部消费者始终以 25fps 拿到最新图像 + 最近一次检测结果。

### 4. ProcessedFrame 是最小化的事实快照

三个字段：image（BGR 单份副本）、positions（人脸列表，可能是上一次检测缓存）、timestamp（monotonic 采集时刻）。

对比旧 CameraFrame 6 字段，砍掉了 tracking offsets、track_name、track_lost、raw_image。这些要么是 HeadTracker 内部状态，要么是冗余数据。

### 5. FaceRecognizer 内置锁

接口约束：

- `match(embedding)` — Lock 内遍历 known_faces，返回 `(name|None, score)`
- `add_known_face / remove_known_face / rename_known_face` — Lock 内修改 + 持久化
- `get_known_faces` — Lock 内返回名字快照
- `crop_face_from_bbox` — 无状态工具方法，不需要锁

锁内写 JSON 可能耗时几十 ms，enroll 是低频操作，代价可接受。

### 6. InsightFace 内存管理 + ONNX 显式配置

- `FaceDetector` 内部持有 `app` 实例，`detect()` 方法内 try/finally 确保 `image.ImageCache.data.clear()`，不再依赖外部调用者记得清理
- ONNX SessionOptions 创建集中在 `onnx_config.py` 纯函数，FaceDetector 初始化时显式接收配置，不依赖模块级状态
- `enable_cpu_mem_arena` 和 `enable_mem_pattern` 的关闭保留（已验证的降内存手段），但作为参数而非隐式 monkey-patch

## Additional Implementation Notes

实现时容易踩坑的点：

### Detection 与 Position 是两个类型

拆成 FaceDetector + FaceRecognizer 后，需要两个类型：

- **Detection**：FaceDetector 原始输出 — bbox、embedding（512d）、confidence。此时还不知道是谁
- **Position**：FaceRecognizer 匹配后输出 — 在 Detection 基础上增加 center（归一化坐标）、name、is_recognized

好处：检测和识别的职责边界由类型系统表达；各自可独立测试；HeadTracker / Vision 等消费者只接触 Position。

### 消费者数据安全

`get_latest()` 在 Lock 内返回 `(ProcessedFrame, version)` 的引用。下一次 `_loop()` 迭代创建**新的** ProcessedFrame 赋给 `self._latest`，不会修改旧对象。ProcessedFrame.image 是 `raw.copy()` 的独立 numpy 数组，positions 引用的 Position 列表在两次慢路径之间保持不变。消费者不需要额外拷贝。旧 ProcessedFrame 在所有引用释放后由 GC 正常回收。

### FaceDetector / FaceRecognizer 切分边界

- **FaceDetector 拿走模型参数**：持有 InsightFace `app` 实例，暴露 `detect(bgr) → list[Detection]`。内部自动处理 ImageCache 清理
- **FaceRecognizer 只保留识别逻辑**：持有 known_faces 字典（Lock 保护），暴露 `match(embedding) → (name|None, score)` 和 CRUD 方法
- 两者通过 embedding（512d float32 数组）传递，不共享任何可变状态

## Migration Strategy

### Phase 1 — 修复 bug（不改结构）

- FaceRecognizer 加锁（fix #1）
- CameraWorker target_track_name 锁一致化（fix #2）
- 删除死代码（fix #7）
- 加固 InsightFace 内存清理
- 可直接合并到 moss-upgrade

### Phase 2 — 重构结构（保持外部接口兼容）

- 新建 `camera/processor.py`、`detector.py`、`onnx_config.py`
- 迁移 `face_recognizer.py`（加锁重构）→ `recognizer.py`
- 迁移 `model.py` → `models.py`（CameraFrame → ProcessedFrame）
- HeadTracker 重构：收入 `look_at`、插值、track_lost 完整状态机
- 消费者迁移到 FrameProcessor.get_latest()
- 删除旧文件：frame_hub, camera_worker, drawer, magic
- Head、Vision 的 MOSS 命令接口不变（方法签名保持），但构造函数依赖从 CameraWorker 改为 FrameProcessor

### Phase 3 — 优化

- 评估帧 buffer 池化
- Python 3.12 + 新版 ONNX 验证
- VideoRecorder 路径统一和优化（待深入评估）

## Old → New Mapping

Phase 2 实现时的导航表：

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

## Pending: VideoRecorder

VideoRecorder 当前有独特的架构问题，Phase 2 中只做最小迁移（从 FrameHub/CameraWorker 切到 FrameProcessor.get_latest()），不做重构。以下问题需要后续单独评估：

- **双帧源路径**：`frame_source` 配置在 raw/annotated 间切换，新架构下 annotated 模式面临删减，需确认是否影响上层功能
- **线程开销**：VideoRecorder 自己开一个线程 + ffmpeg 子进程，是否可以用更轻的方式（直接写文件而非 pipe 给 ffmpeg？按需启动而非常驻？）
- **从 FrameProcessor 读帧的拷贝问题**：25fps 录制意味着每帧都要 `get_latest()` → `.tobytes()` 序列化，内存吞吐需要实测
- **音画同步**：MicHub 和帧数据依赖 monotonic 时间戳对齐，但相机帧和音频使用独立时钟源，是否有漂移风险

这些不影响 Phase 1/2 的实施，但 Phase 3 开始前需要完成评估。

## Face Enrollment: MOSS-Native Redesign

### Current State

人脸录入目前有两条路径，都不是正确的 MOSS 原生做法：

**路径 A — EnrollingState（`state/enrolling.py`）**
- 把整个录入流程（采集→训练→验证）塞进 `on_startup()` 的后台 `asyncio.Task`
- `on_idle()` 只是 `await asyncio.Future()` 永久阻塞
- TTS 文本硬编码，LLM 完全无感知
- **本质问题**：把 ChannelState 当脚本执行器用，绕过了状态机制的核心价值

**路径 B — Vision.enroll()（`components/vision.py:74`）**
- 单帧录入，无多角度、无验证
- 作为 LLM 命令挂在 vision 子 channel 上
- **本质问题**：只是一个原子操作，无法承载多步交互流程

### Why Current Approach Is Wrong

ChannelState 的核心语义是**切换可用命令集**，不是**编排多步流程**。它的生命周期是：

```
on_startup → on_running → on_idle(循环) → on_close
```

EnrollingState 把整个流程塞进 `on_startup()`，等于把状态当一次性脚本跑。LLM 在此期间看不到任何进度，也无法干预。

更根本的问题是：**人脸录入不是一个"模式切换"**。它不是 waken/boring/asleep 这种"机器人处于什么状态"的概念，而是一个**有结构的、多步的、需要和人持续交互的长程任务**。

### MOSS-Native Design

基于 MOSS 的核心抽象，人脸录入应该这样分层：

```
┌──────────────────────────────────────────────────────────────┐
│                       Ghost（任务大脑）                        │
│                                                              │
│  职责：管"我是谁、我要做什么、做到哪了"                        │
│  - memories() 持久化录入进度（等待人脸/已采集N张/训练完成）     │
│  - 跨轮次生命周期，不随一次 articulate 结束而消失               │
│  - 超时主动提醒用户（反身性），而非被动等待                     │
│  - 引导策略写在 prompt 里，不硬编码在代码里                     │
└──────────────────────────┬───────────────────────────────────┘
                           │
┌──────────────────────────▼───────────────────────────────────┐
│                    Mindflow（调度中枢）                         │
│                                                              │
│  职责：管"现在该听还是该说、谁的信号更重要"                      │
│                                                              │
│  感知循环(Nucleus)  →  思考循环(Ghost)  →  执行循环(Channel)    │
│       ↓                      ↓                    ↓          │
│    摄像头帧              "左转一点"           语音/画面引导      │
│    人脸检测结果          "这张可以"           保存图片          │
│    用户语音应答          "重新来"             更新进度          │
│                                                              │
│  Impulse 优先级 + Attention 抢占：                             │
│  - 用户说"等一下" → 高优先级 Impulse → 中断采集 → 等待状态      │
│  - 人脸质量合格 → 自动采集 → 触发下一阶段引导                   │
└──────────────────────────┬───────────────────────────────────┘
                           │
┌──────────────────────────▼───────────────────────────────────┐
│                   Channel 树（能力反射）                        │
│                                                              │
│  职责：管"我能操作什么"，只暴露原子能力，不包含编排逻辑           │
│                                                              │
│  face_enrollment (StatefulChannel)                            │
│  ├── camera (Channel)                                        │
│  │   ├── start_preview() / stop_preview()                    │
│  │   └── capture_frame()                                     │
│  ├── face_detector (Channel)                                 │
│  │   ├── detect()                                            │
│  │   └── quality_check()                                     │
│  ├── face_store (Channel)                                    │
│  │   ├── save_face()                                         │
│  │   ├── train()                                             │
│  │   ├── verify()                                            │
│  │   └── list_faces()                                        │
│  └── user_guide (Channel)                                    │
│      ├── show_instruction(text)                              │
│      └── play_voice(text)                                    │
└──────────────────────────────────────────────────────────────┘
```

### Decoupling: Face Enrollment as Independent App

人脸录入不应耦合在当前项目中。它应该是一个独立的 MOSS App，可以在其他项目中复用：

```
workspace/apps/sensing/face_enrollment/
├── APP.md                   # App 元信息声明
├── pyproject.toml           # 独立依赖（insightface, opencv 等）
├── main.py                  # App 入口，实现 Cell 接口
├── channels/
│   ├── camera_channel.py    # 摄像头控制
│   ├── detector_channel.py  # 人脸检测
│   ├── store_channel.py     # 人脸存储+训练+验证
│   └── guide_channel.py     # 用户引导（语音/画面）
├── ghost/
│   ├── enrollment_ghost.py  # Ghost 实现，管理录入生命周期
│   └── prompts/
│       └── guide.zh.md      # 引导行为 prompt（可替换风格）
└── mindflow/
    └── enrollment_mindflow.py  # Mindflow 配置，定义感知/思考/执行循环
```

**解耦的关键设计点**：

1. **App 通过 Matrix 注册为 Cell**，独立进程运行，通过 zenoh 总线与主 Ghost 通讯。崩溃不影响主流程
2. **Channel 只暴露原子能力**：`capture_frame()`、`detect()`、`save_face()`、`train()`、`verify()`。不包含任何"录入流程"的逻辑
3. **Ghost 持有任务状态**：录入进度、重试次数、超时策略都在 Ghost 的 `memories()` 里，可序列化，进程重启可恢复
4. **引导策略是 prompt 不是代码**：不同项目可以替换 `guide.zh.md` 来改变交互风格（耐心的/简洁的/幽默的）
5. **不依赖 ReachyMini 硬件**：摄像头抽象为 `capture_frame() → image` 接口，人脸检测抽象为 `detect(image) → faces` 接口。具体硬件实现在 App bootstrap 时注入

### Interaction Flow

```
用户: "帮我录入人脸"
  ↓
Ghost 通过 AppStore 打开 face_enrollment App
  ↓
Ghost 通过 Channel 启动摄像头预览
  ↓
┌─────────────────────────────────────────────┐
│  Mindflow 循环                               │
│                                             │
│  感知: 摄像头帧 → face_detector.detect()    │
│  思考: "检测到人脸, 但角度偏左"              │
│  执行: user_guide.play_voice("请向右转一点") │
│                                             │
│  感知: 用户语音 "好了吗"                      │
│  思考: "用户不耐烦, 当前质量已可用, 先采集"   │
│  执行: face_store.save_face() + "好了!"      │
│                                             │
│  ... 重复直到采集满足要求 ...                  │
└─────────────────────────────────────────────┘
  ↓
Ghost 训练 + 验证，更新 memories()，关闭 App
```

### What Happens to Existing Code

| 现有代码 | 去向 |
|---------|------|
| `EnrollingState` | **删除**。ChannelState 不适合做长程任务编排 |
| `Vision.enroll()` | **删除**。替换为 face_enrollment App 的 Channel 命令 |
| `Vision.unenroll()` / `Vision.rename()` | **保留**。这些是简单的 CRUD 操作，适合作为 Channel 命令 |
| `train_face.py` | 迁移到 face_enrollment App 的 `store_channel.train()` |
| `MossInReachyMini.start_enrolling()` | **删除**。替换为 Ghost 打开 face_enrollment App |
| `FaceRecognizer.add_known_face()` 等 | **保留**。作为底层能力被 face_enrollment App 调用 |

### Design Principles for Face Enrollment

1. **任务状态不下沉到 Channel**。Channel 只暴露原子能力。录入进度、重试次数、用户偏好——这些属于 Ghost 的记忆层
2. **引导策略写成 prompt 而非代码**。不同用户需要不同的引导风格，通过 Ghost 的 prompt 控制，而不是硬编码 if-else
3. **感知超时要优雅降级**。Mindflow 的 Impulse 应有超时机制，超时后 Ghost 主动降低优先级，进入"等待用户回来"的静默状态
4. **App 独立性**：人脸录入 App 可以独立迭代、独立测试。不依赖 ReachyMini 的具体硬件实现
5. **双工交互**：不是"用户发消息 → AI 回复"，而是全双工——AI 主动说话，用户用语音和动作自然回应

## Rejected Alternatives

- **不改结构，只修 bug** — 类拓扑的混乱会在后续 Proactive Interaction 开发中持续制造问题，不值得拖延
- **全异步化（FaceDetector 改为 async）** — InsightFace ONNX 推理是 CPU 密集型，放 async 会阻塞事件循环。线程做推理是对的
- **引入 multiprocessing** — 跨进程共享 numpy 的复杂度远超收益
- **引入独立 VisionHub** — 所有消费者用 `get_latest()` 同步快照即可，不需要事件通知层。Hub 只增加了类和锁，没有实际收益
- **CameraCapture 独立线程** — 只有 FrameProcessor 一个消费者，不需要单独的采集线程
- **FaceTracker 独立类** — 偏移计算、插值、track_lost 是 HeadTracker 的视觉伺服逻辑，不应拆开
