---
created: 2026-05-30
depends:
- moss-upgrade
description: 重构视觉模块的线程模型、类拓扑和项目结构；基于 MOSS 原生架构重新设计人脸录入流程，使其成为可独立复用的 App。
milestone: null
priority: P1
status: completed
status_note: Phase 1-3 全部完成。人脸录入独立为 face-enrollment-app feature。
title: Vision Optimization
updated: '2026-06-02'
---

# Vision Optimization

## Revival Guide

> 第一次接手这个 feature 先看这里。**必须看完架构图再往下读。**

**一句话**：把当前 4 线程、6 文件、CameraWorker 一头独大的混乱视觉模块，重构成以 FacePerceiver 为感知核心、FrameSource 协议解耦硬件、独立消费者各取所需的精简架构。

**目标架构图**：

```
                        ┌─────────────────────────┐
                        │   ReachyMini SDK         │
                        │                          │
                        │  mini.media.get_frame()  │
                        │  mini.set_target_*()     │
                        │  mini.enable_motors()    │
                        │  mini.goto_sleep()       │
                        └──────┬────────────┬──────┘
                               │            │
               ┌───────────────┘            └───────────────┐
               ▼                                            ▼
┌──────────────────────────┐              ┌──────────────────────────┐
│ ReachyFrameSource        │              │ HeadTracker              │
│ (FrameSource impl)       │              │ [async, ~50fps]          │
│                          │              │                          │
│ 唯一 import ReachyMini   │              │ 视觉伺服，必须绑定硬件     │
│ 做帧采集的代码            │              │                          │
└──────────┬───────────────┘              │ 从 FacePerceiver 拿      │
           │                              │ Perception               │
           │                              │ 调用 SDK 控制电机         │
           ▼                              │                          │
┌──────────────────────┐                  │ run():                   │
│ FrameSource          │                  │  find target             │
│ (Protocol)           │                  │  look_at() → SDK         │
│ get_frame() → NDArray│                  │  SmoothFilter            │
└──────────┬───────────┘                  │  set_target() → SDK      │
           │                              │                          │
           │                              │ track_lost:              │
     ┌─────┴─────┐                        │  2s → 插值               │
     ▼           ▼                        │  10s → 清 target         │
┌───────────┐ ┌──────────────┐            └──────────────────────────┘
│FacePerceiver│ │VideoRecorder│
│[thread]    │ │[thread]      │
│ ~8fps      │ │ ~25fps       │
│            │ │              │
│ 依赖:      │ │ 依赖:        │
│ FrameSource│ │ FrameSource  │
│ 协议(非SDK)│ │ 协议(非SDK)   │
│            │ │              │
│ frame =    │ │ frame =      │
│  source    │ │  source      │
│  .get_frame│ │  .get_frame  │
│ faces =    │ │ ffmpeg       │
│  app.get() │ │  .write      │
│ positions =│ │  (frame)     │
│  recognizer│ │              │
│  .match()  │ │              │
│            │ │              │
│ 产出:      │ └──────────────┘
│ Perception │
│ {image,    │
│  positions,│
│  timestamp,│
│  version}  │
└─────┬──────┘
      │
      │  get_latest() 缓存

┌───────────────┐         ┌──────────────────────┐
│GestureDetector│         │ Vision [async]       │
│[thread]       │         │                      │
│ ~15fps        │         │ 依赖: FacePerceiver  │
│               │         │ (非 SDK)              │
│ 依赖:         │         │                      │
│ FrameSource   │         │ look()               │
│ 协议(非SDK)    │         │ context_msgs()       │
│               │         │ enroll() → 将来替换  │
│ frame = source │         │  为 App              │
│  .get_frame() │         └──────────────────────┘
│ 多帧运动分析   │
│ 手部检测/光流  │
│               │
│ 产出:         │
│ GestureEvent  │
│ {type,        │
│  direction,   │
│  confidence}  │
└───────────────┘


解耦边界:
  ┌─ FrameSource 协议层 ─────────────────────────┐
  │ FacePerceiver, GestureDetector, VideoRecorder │
  │ 换硬件 = 换 ReachyFrameSource，其他不变        │
  └───────────────────────────────────────────────┘

  ┌─ 必然绑定硬件的组件 ──────────────────────────┐
  │ HeadTracker（电机控制）                        │
  │ ReachyFrameSource（帧采集）                    │
  └───────────────────────────────────────────────┘
```


**关键设计点**：

1. **帧源层解耦，消费者无限扩展**：FacePerceiver、GestureDetector、VideoRecorder 只依赖 FrameSource 协议，不依赖 ReachyMini SDK。换摄像头硬件只需换适配器。加任何新感知（手势、表情、姿态）只需要加一个新的独立消费者，现有代码零改动。
2. **HeadTracker 必然绑定硬件**：它需要调用 SDK 的电机控制 API（set_target_body_yaw、enable_motors 等），这是不可避免的。但它不直接从 SDK 取帧——感知数据从 FacePerceiver 拿，电机指令直接调 SDK。
3. **FacePerceiver 合并检测+识别**：InsightFace 一次推理同时出 bbox 和 embedding，不拆成 FaceDetector + FaceRecognizer 两个类。
4. **GestureDetector 是独立消费者（本 feature 不实现，但架构保证其扩展性）**：它从 FrameSource 取连续多帧，做运动分析（光流/手部检测），产出 GestureEvent。与 FacePerceiver 完全独立，各自控制帧率。

**依赖关系**：

```
moss-upgrade (前置，已完成)
  └── vision-optimization (本 feature)
        └── proactive-interaction (后置，依赖视觉模块稳定)
```

**怎么开始**：

1. 读 Motivation → 理解为什么要做
2. 读 Current Problems → 理解现有 7 个 bug + 架构问题
3. 读 Target Design → 理解新架构的设计原则和文件结构
4. 读 Key Design Decisions → 理解每个决策的 why
5. 按 Migration Strategy 三阶段推进
6. Phase 2 实现时参考 Old→New Mapping 表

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

| # | Bug | 严重度 | 状态 |
|---|-----|--------|------|
| 1 | `known_faces` 字典无锁并发读写，`recognize()` 迭代时 `enroll()` 可能修改 → RuntimeError | 高 | **已修复** — `face_recognizer.py`: 加 `threading.Lock`，所有 CRUD + `recognize()` 锁内执行 |
| 2 | `target_track_name` 锁使用不一致：120 行用锁读，140 行不用锁读 | 中 | **已修复** — `camera_worker.py`: 140 行加锁 |
| 3 | `CameraFrame.copy()` 浅拷贝：Position 对象共享引用，内部 numpy array 可能被 InsightFace 复用覆盖 | 低 | **已修复** — `model.py`: `copy()` 深拷贝 Position 内 numpy 数组 |
| 4 | InsightFace `image.ImageCache.data.clear()` 是给全局泄漏打补丁 | 高 | **Phase 1 维持现状** — 两处 `app.get()` 后均有 `clear()`，Phase 2 由 FacePerceiver try/finally 封装 |
| 5 | 每帧 3-4 份拷贝：FrameHub copy → CameraWorker copy → CameraFrame image + raw_image | 中 | **已修复** — `camera_worker.py`: 非追踪路径不存 `raw_image`，减少一份大数组 |
| 6 | ONNX 禁掉内存池（`enable_cpu_mem_arena=False`）换低内存 | 中 | **已修复** — 删除 `magic.py` monkey-patch，ONNX 1.23 默认配置替代 |
| 7 | 死代码：`elif self.last_face_detected_time is None ... pass` | 低 | **已修复** — 删除无用代码块 |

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

1. **消费者模式**：每个感知/处理任务（人脸检测识别、视觉伺服、录像）是独立消费者，各自从帧源按自己频率取帧
2. **帧源协议解耦**：FrameSource 是极简协议，消费者只依赖协议不依赖 SDK。换设备只需换适配器
3. **检测+识别不拆分**：InsightFace 一次推理同时出 bbox 和 embedding，FacePerceiver 合并两者，不创建虚拟边界
4. **感知结果为不可变快照**：FacePerceiver 产出 `Perception {image, positions[], timestamp, version}`，消费者通过 `get_latest()` 读取，共享引用不拷贝
5. **视觉伺服独立于感知**：HeadTracker 从 FacePerceiver 读感知结果，自己决定"看谁、怎么动"
6. **无中心化帧分发**：不存在 FrameHub 或 FrameProcessor 这类中间层，消费者各自从帧源取帧

### FrameSource Protocol

```python
class FrameSource(Protocol):
    """帧源协议。消费者只依赖此协议，不依赖任何具体硬件 SDK。"""
    def get_frame(self) -> NDArray: ...
    def close(self) -> None: ...
```

SDK 适配器是这个协议的唯一实现：

```python
class ReachyFrameSource:
    """ReachyMini SDK → FrameSource 协议适配器。唯一 import ReachyMini 做帧采集的代码。"""
    def __init__(self, mini: ReachyMini): ...
    def get_frame(self) -> NDArray:
        return self._mini.media.get_frame()
    def close(self) -> None: ...
```

### New File Structure

```
camera/
├── frame_source.py    # FrameSource 协议 + ReachyFrameSource 适配器
├── perceiver.py       # FacePerceiver（InsightFace 检测+识别，独立线程）
├── recognizer.py      # known_faces 管理（Lock 保护，CRUD + 持久化）
├── models.py          # Perception, Position, KnownFace
├── onnx_config.py     # ONNX SessionOptions 工厂
└── __init__.py
```

6 个文件。公开类：`FrameSource`、`ReachyFrameSource`、`FacePerceiver`。

### Thread Model

3 线程：FacePerceiver（人脸检测+识别）、HeadTracker（async task，视觉伺服）、VideoRecorder（录像）。

**线程间数据流**：

```
ReachyMini SDK
  │
  ├── ReachyFrameSource.get_frame()
  │     ├── FacePerceiver._loop()        [thread, ~8fps]
  │     │     └── source.get_frame() → app.get() → recognizer.match()
  │     │           → self._latest = Perception(...)
  │     │
  │     └── VideoRecorder._loop()        [thread, ~25fps]
  │           └── source.get_frame() → ffmpeg
  │
  └── HeadTracker.run()                  [async, ~50fps]
        ├── perceiver.get_latest() → 视觉伺服（look_at、SmoothFilter）
        └── mini.set_target_*()    → 电机控制（硬件绑定）
```

依赖关系：
- FacePerceiver → 只依赖 FrameSource 协议（解耦硬件）
- VideoRecorder → 只依赖 FrameSource 协议（解耦硬件）
- HeadTracker → 依赖 FacePerceiver（感知） + ReachyMini SDK（电机控制，必然绑定）
- Vision → 只依赖 FacePerceiver（解耦硬件）
- ReachyFrameSource → 依赖 ReachyMini SDK（帧采集适配器，必然绑定）

消失的组件：FrameHub、CameraWorker、CameraCapture、VisionHub、FrameProcessor、FaceDetector、FaceTracker、drawer、magic。

### FacePerceiver 内部结构

```python
class FacePerceiver:
    def __init__(self, source: FrameSource, recognizer: FaceRecognizer, onnx_config=None):
        self._source = source
        self._app = FaceAnalysis(...)  # InsightFace 实例
        self._recognizer = recognizer  # known_faces CRUD + Lock
        self._latest: Perception | None = None
        self._version = 0

    def _loop(self):
        while self._running:
            frame = self._source.get_frame()
            faces = self._app.get(frame.copy())
            image.ImageCache.data.clear()  # 防止全局泄漏

            positions = []
            for face in faces:
                embedding = face.normed_embedding.astype(np.float32)
                name, score = self._recognizer.match(embedding)
                positions.append(Position(
                    bbox=face.bbox,
                    center=self._compute_center(face.bbox, frame.shape),
                    confidence=face.det_confidence,
                    name=name,
                    embedding=embedding,
                    is_recognized=name is not None,
                ))

            self._latest = Perception(
                image=frame.copy(),
                positions=positions,
                timestamp=time.monotonic(),
                version=self._version,
            )
            self._version += 1
            self._sleep_remainder()  # 补齐到 ~8fps

    def get_latest(self) -> Perception | None:
        return self._latest
```

FacePerceiver 不拆分 FaceDetector + FaceRecognizer 两个类，因为 InsightFace 的 `app.get()` 一次推理就出 bbox + embedding，拆分类只会增加概念负担和参数传递，没有实际收益。

### FaceRecognizer（known_faces 管理）

```python
class FaceRecognizer:
    """已知人脸库，Lock 保护并发读写。"""

    def __init__(self, storage: Storage | None = None): ...

    def match(self, embedding: np.ndarray) -> tuple[str | None, float]:
        """Lock 内遍历 known_faces，返回 (name, score)"""

    def add(self, name: str, embedding: np.ndarray) -> None:
        """Lock 内写入 + 自动持久化"""

    def remove(self, name: str) -> bool: ...
    def rename(self, old: str, new: str) -> bool: ...
    def get_names(self) -> list[str]: ...

    def load(self) -> None: ...
    def save(self) -> None: ...
```

FaceRecognizer 不再持有 InsightFace `app`。模型参数（model_name、det_thresh、det_size）移到 FacePerceiver 的构造参数。FaceRecognizer 只管 known_faces 的 CRUD 和余弦相似度匹配。

## Key Design Decisions

### 1. FrameSource 协议解耦硬件

FacePerceiver 和 VideoRecorder 不 import ReachyMini。它们只依赖 `FrameSource` 协议。整个项目中只有 `ReachyFrameSource` 知道 SDK。

换设备时：写一个新的 FrameSource 适配器（比如 `USBCameraSource`），FacePerceiver 和 VideoRecorder 一行不改。

### 2. 无中心化帧分发

不存在 FrameHub / FrameProcessor 这类中间层。每个消费者各自从 FrameSource 取帧：

- FacePerceiver ~8fps（InsightFace 推理 ~100ms 决定）
- VideoRecorder ~25fps（视频帧率要求）

消费者采样率本就不同，不需要也不应该共享同一帧。各自取各自需要的频率。

### 3. FacePerceiver 合并检测和识别

InsightFace `app.get()` 一次推理同时出 bbox 和 embedding。强行拆成 FaceDetector + FaceRecognizer 两个类只会：
- 增加 embedding 传递的中间结构
- 让调用方必须理解检测→识别的顺序
- 产生一个不解决实际问题的概念边界

FacePerceiver 内部直接做完整流程：取帧 → InsightFace 推理 → known_faces 匹配 → 产出 Perception。

### 4. 追踪逻辑全部在 HeadTracker

FacePerceiver 只输出 `Perception {image, positions[], timestamp, version}`。它不知道"追踪"是什么。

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

`look_at_image()` 从 CameraWorker 线程移到 HeadTracker async context；`*0.6` 缩放系数留在 HeadTracker；平滑插值逻辑从 CameraWorker 移到 HeadTracker。旧 `face_tracking_lock` 删除（look_at 不再跨线程）。

HeadTracker 的 `run()` 保持 ~50fps（`asyncio.sleep(0.02)`），通过 `version` 去重跳过重复帧。电机指令下发频率由 SmoothFilter 的 `min_movement_threshold` 自然控制。

### 5. Perception 是最小化的事实快照

三个字段：image（BGR 单份副本）、positions（人脸列表，已包含识别结果）、timestamp（monotonic 采集时刻）。无追踪状态。

`get_latest()` 返回引用。下一轮 `_loop()` 创建新的 Perception 赋值给 `self._latest`，不会修改旧对象。消费者不需要额外拷贝。

### 6. FaceRecognizer 内置锁

`match()` 和所有 CRUD 方法在 Lock 内执行。锁内写 JSON 可能耗时几十 ms，enroll 是低频操作，代价可接受。

### 7. InsightFace 内存管理 + ONNX 显式配置

- FacePerceiver 内 try/finally 确保 `image.ImageCache.data.clear()`，不依赖外部调用者
- ONNX SessionOptions 在 `onnx_config.py` 纯函数创建，FacePerceiver 初始化时显式接收配置
- `enable_cpu_mem_arena` 和 `enable_mem_pattern` 的关闭保留（已验证的降内存手段），但作为参数而非隐式 monkey-patch

## Additional Implementation Notes

### Position 是一个类型

Detection 和 Position 不需要拆成两个类型。FacePerceiver 内部 InsightFace 推理后直接构造 Position（含 bbox、embedding、center、name、is_recognized）。没有中间类型。

### 扩展性：手势识别等新感知

加任何新感知只是加一个新的消费者：

```
FrameSource
  │
  ├── FacePerceiver [thread]     ← 现有
  ├── GestureDetector [thread]   ← 新增，不需要改动任何现有代码
  └── VideoRecorder [thread]     ← 现有
```

GestureDetector 从 FrameSource 取连续多帧做运动分析，产出 GestureEvent。FacePerceiver 不受影响。

### ONNX 配置

`onnx_config.py` 是纯函数模块，不持有全局状态：

```python
def create_session_options(
    enable_mem_arena: bool = False,
    enable_mem_pattern: bool = False,
) -> ort.SessionOptions: ...
```

FacePerceiver 在 `__init__` 时调用此函数创建配置，传入 InsightFace 的 `providers` 参数中。

## Migration Strategy

### Phase 1 — 修复 bug（不改结构）✅ 已完成 2026-05-31

- FaceRecognizer 加锁（fix #1）
- CameraWorker target_track_name 锁一致化（fix #2）
- 删除死代码（fix #7）
- 加固 InsightFace 内存清理
- **附加**：Python 3.10 → 3.12，ONNX 1.15.0 → 1.23.0，删除 `magic.py` monkey-patch
- 可直接合并到 moss-upgrade

### Phase 2 — 重构结构（保持外部接口兼容）✅ 已完成 2026-05-31

- 新建 `framework/vision/`：FrameSource 协议、FacePerceiver、FaceRecognizer、models、onnx_config（通用代码独立于 ReachyMini）
- 新建 `camera/frame_source.py`：ReachyFrameSource 适配器（唯一 import ReachyMini 做帧采集的代码）
- 迁移 `face_recognizer.py`（去模型参数，加锁，纯 CRUD）→ `framework/vision/recognizer.py`
- 迁移 `model.py` → `framework/vision/models.py`（CameraFrame → Perception，砍掉追踪状态）
- HeadTracker 重构：收入 `look_at`、插值、track_lost 完整状态机
- 消费者迁移：HeadTracker/Vision 从 FacePerceiver 读感知结果，VideoRecorder 从 FrameSource 取帧
- 删除旧文件：frame_hub, camera_worker, drawer, magic, face_recognizer, model
- `main.py` 组装：创建 ReachyFrameSource → FacePerceiver(source) → HeadTracker(perceiver) → ...
- **实施偏差**：通用部分（FrameSource 协议、FacePerceiver、FaceRecognizer 等）提取到 `src/framework/vision/` 而非 `camera/`，便于跨项目复用。`camera/` 只保留 ReachyFrameSource 适配器和重导出 `__init__.py`。
- VideoRecorder `annotated` 帧源模式随 drawer 删除一并移除，统一为 raw 模式。

**Phase 2 代码审查 (2026-06-01)**：
- 架构方向确认正确：消费者模式、FrameSource 解耦、FacePerceiver 合并检测识别、HeadTracker 独立追踪均落在架构上。
- 线程安全无问题，内存管理合理，消费者接入正确。

审查后发现并修复 4 个小问题：
- `FacePerceiver.__init__` 移除未使用的 `onnx_session_options` 参数（ONNX 1.23 默认配置已足够）
- `FacePerceiver.stop()` 增加 `self._source.close()` 调用，补全 FrameSource 协议契约
- `FaceRecognizer.remove()` 的 `save` 默认值从 `False` 改为 `True`，与 `add()` / `rename()` 一致
- `recorder_worker.py` 两处残留注释 `FrameHub` → `FrameSource`

**追踪行为修复 (2026-06-01)**：

持久化 `SmoothFilter` 首次 `update()` 时 `self.pos` 为 `None`，直接复制 target 返回，导致首帧跳变且后续平滑输出锚定在 target 而非物理头部姿态。修复方案：
- `SmoothFilter` 新增 `reset(pos, rot)` 方法，用物理头部姿态初始化内部状态并清零速度
- `HeadTracker._seed_smooth_filter()` 在追踪启动（首帧）或从插值恢复时调用，锚定 filter 到现实
- 不在每帧重建 filter（旧版做法），保留持久化 filter 的跨帧速度预测优势
- `.moss_ws/runtime/vision/` 添加 `.gitignore`，运行时人脸图片不入版本控制

### Phase 3 — 优化 ✅ 已完成 2026-06-01

- **帧 buffer 池化** ✅ 已评估，不做
- **Python 3.12 + 新版 ONNX 验证** ✅ 已验证
- **VideoRecorder 路径统一和优化** ✅ 已完成

**帧 buffer 池化决策**：Phase 2 已将旧架构"每帧 3-4 份拷贝"降到 2 份（frame.copy 给 InsightFace + cv2.cvtColor 出 Perception.image），拷贝开销不是瓶颈（InsightFace ONNX 推理 ~100ms vs 分配 ~0.1ms）。Perception.image 跨线程共享（get_latest 返回引用），池化会破坏不可变快照语义，需要多缓冲轮转 + 引用计数，复杂度远超收益。不做。

**VideoRecorder 优化（2026-06-01）**：
- 双帧源路径：annotated 模式随 Phase 2 drawer 删除已移除，统一为 raw。清理 `settings.py` 中无人读取的 `video_record_frame_source` 字段。
- BGR→RGB 拷贝：`_get_latest_video_frame()` 消除 `raw[:, :, ::-1].copy()`，ffmpeg 原生支持 bgr24 像素格式，零拷贝直传 SDK 原始帧。25fps 省 150MB/s 分配。
- 线程开销：Worker 线程常驻 + ffmpeg 子进程按需启停，开销可忽略，不需要改。
- 音画同步：视频帧和音频均使用 `time.monotonic()` 共用时钟源，无漂移风险。

## 运控平滑优化 (2026-06-02)

Phase 3 完成后发现人脸追踪运控存在三个问题：**抽搐**（head jitter）、**颈部下沉**（neck drift）、**延迟**（lag）。问题链：

```
InsightFace bbox 抖动（±2-3px）→ look_at 目标角度跳动
  → 二阶速度预测滤波器 overshoot → 电机抽搐
  → 实时 current_pos 正反馈 → 颈部逐渐下沉
  → 版本门控导致滤波器 8fps 更新 → 响应延迟
```

修改文件：`src/moss_in_reachy_mini/components/head_tracker.py`。

### 1. SmoothFilter 从二阶降为一阶

**Why**: 旧版 `update()` 对速度做 EMA + 位置预测 + 混合，形成二阶系统。bbox 抖动时 `error/dt` 放大噪声（0.1mm 误差 → 5mm/s 虚假速度），预测项产生 overshoot。

**Change**: 去掉 `dt`、`pos_vel`、`rot_vel`，改为纯一阶 EMA：
```python
self.pos = (1 - alpha) * self.pos + alpha * target_pos
self.rot = self.rot + alpha * angle_diff(target_rot, self.rot)
```
一阶系统无 overshoot，对阶跃输入单调收敛。参数：`alpha_pos=0.5, alpha_rot=0.3`（tuned for 50fps 更新率）。

### 2. 颈部参考位置锁定

**Why**: 旧版每次从 `get_current_head_pose()` 读取实时位置作为目标。硬件因重力/机械柔顺性有微小下沉趋势 → 实时读数偏低 → 滤波器跟踪偏低值 → 电机驱动更低位置 → 正反馈 → 颈部逐渐缩入不再抬起。

**Change**: 追踪启动时在 `_seed_smooth_filter()` 中锁定 `_reference_pos`。后续始终使用锁定的参考位置构建 target_pose，不再读取实时位置。

### 3. 目标更新与滤波器执行频率解耦

**Why**: 上一版将滤波器更新放在版本门控内（~8fps），单次更新只修正 40%，需要三个感知周期（~375ms）才能接近目标，延迟明显。

**Change**: 两层速率分离：
- **目标层（8fps）**: 版本门控 + 死区检查 → 更新缓存的 `_active_target_rot`
- **执行层（50fps）**: 每轮迭代调用 `_apply_offsets_from_target()`，用缓存目标驱动滤波器

效果：6 次小步进（每步 30%）在一个感知周期内收敛至 88%，既平滑又跟手。

### 4. Target 死区

**Why**: bbox 抖动导致连续感知帧的目标角度在均值附近波动，滤波器会追逐这些波动。

**Change**: 新目标与 `_active_target_rot` 的角差距 < `0.015 rad`（~0.86°）时丢弃更新。死区在目标层面工作，不影响滤波器对已接受目标的收敛。使用 `SmoothFilter._angle_diff()` 处理角度环绕。

### 5. 参数调整

| 参数 | 旧值 | 新值 | 原因 |
|------|------|------|------|
| `min_movement_threshold` | 0.05 rad | 0.08 rad (~4.6°) | 减少微小抖动指令 |
| `_target_deadband` | (不存在) | 0.015 rad (~0.86°) | 抑制检测抖动 |
| `alpha_rot` | 0.25(旧二阶)→0.4(初一阶) | 0.3 | 适配 50fps 执行层 |

### 插值路径

人脸丢失 → neutral 的插值仍走 `_apply_offsets_interpolated()`，不经 SmoothFilter，保证动画精确。也使用锁定的 `_reference_pos` 防止回 neutral 时颈部跳动。

## Old → New Mapping

Phase 2 实现时的导航表：

| 旧位置 | 新位置 | 说明 |
|--------|--------|------|
| FrameHub._loop — 取帧 | FacePerceiver/Videorecorder 各自调 source.get_frame() | FrameHub 消失 |
| CameraWorker.working_loop — InsightFace 调用 | `perceiver.py` FacePerceiver._loop | 独立线程，只做检测+识别 |
| FaceRecognizer.__init__ — model 参数 | FacePerceiver 构造参数 | InsightFace 实例由 FacePerceiver 持有 |
| FaceRecognizer.get_face_positions() | FacePerceiver._loop 内部调用 app.get() + recognizer.match() | 合并 |
| FaceRecognizer.recognize() | `recognizer.py` FaceRecognizer.match() | 加锁，纯 CRUD |
| FaceRecognizer.add_known_face() 等 | `recognizer.py` FaceRecognizer.add() 等 | 加锁 |
| CameraWorker — look_at + 偏移计算 | `head_tracker.py` HeadTracker.run() | 线程→async |
| CameraWorker — 插值回 neutral | `head_tracker.py` HeadTracker._handle_lost() | 线程→async |
| CameraWorker.face_tracking_lock | 删除（look_at 不再跨线程） | — |
| FrameHub | 删除 | 消费者各自从 FrameSource 取帧 |
| drawer.draw_detections | 删除 | 不再绘制标注 |
| magic.get_model | `onnx_config.py` 纯函数 | monkey-patch→工厂 |
| CameraFrame (6 字段) | Perception (3 字段: image, positions, timestamp + version) | 砍掉追踪状态 |
| CameraFrame.raw_image | 删除 | 不再保留原始帧 |
| CameraWorker.set_target_track_name() | HeadTracker.set_target() | 只改入口 |

## Pending: VideoRecorder

VideoRecorder 当前有独特的架构问题，Phase 2 中只做最小迁移（从 FrameHub 切到 FrameSource.get_frame()），不做重构。以下问题需要后续单独评估：

- **双帧源路径**：`frame_source` 配置在 raw/annotated 间切换，新架构下 annotated 模式面临删减，需确认是否影响上层功能
- **线程开销**：VideoRecorder 自己开一个线程 + ffmpeg 子进程，是否可以用更轻的方式（直接写文件而非 pipe 给 ffmpeg？按需启动而非常驻？）
- **从 FrameSource 读帧的拷贝问题**：25fps 录制意味着每帧都要 get_frame() → tobytes() 序列化，内存吞吐需要实测
- **音画同步**：MicHub 和帧数据依赖 monotonic 时间戳对齐，但相机帧和音频使用独立时钟源，是否有漂移风险

这些不影响 Phase 1/2 的实施，但 Phase 3 开始前需要完成评估。

## Face Enrollment: MOSS-Native Redesign

### Current State

人脸录入目前有两条路径，都不是正确的 MOSS 原生做法：

**路径 A — EnrollingState（`state/enrolling.py`）**
- 把整个录入流程（采集→训练→验证）塞进 `on_startup()` 的后台 `asyncio.Task`
- `on_idle()` 只是 `await asyncio.Future()` 永久阻塞
- TTS 文本硬编码，LLM 完全无感知
- 本质问题：把 ChannelState 当脚本执行器用，绕过了状态机制的核心价值

**路径 B — Vision.enroll()（`components/vision.py:74`）**
- 单帧录入，无多角度、无验证
- 作为 LLM 命令挂在 vision 子 channel 上
- 本质问题：只是一个原子操作，无法承载多步交互流程

### Why Current Approach Is Wrong

ChannelState 的核心语义是切换可用命令集，不是编排多步流程。它的生命周期是 `on_startup → on_running → on_idle(循环) → on_close`。

更根本的问题是：人脸录入不是一个"模式切换"。它不是 waken/boring/asleep 这种"机器人处于什么状态"的概念，而是一个有结构的、多步的、需要和人持续交互的长程任务。这个性质决定了它不适合用 ChannelState 实现。

### MOSS-Native Design

基于 MOSS 的核心抽象分层：

```
Ghost（任务大脑）
  职责：管"我是谁、我要做什么、做到哪了"
  - memories() 持久化录入进度
  - 跨轮次生命周期，不随一次 articulate 结束而消失
  - 超时主动提醒用户（反身性）
  - 引导策略写在 prompt 里，不硬编码在代码里

Mindflow（调度中枢）
  职责：管"现在该听还是该说、谁的信号更重要"
  感知循环(Nucleus) → 思考循环(Ghost) → 执行循环(Channel)
  Impulse 优先级 + Attention 抢占仲裁多源并发

Channel 树（能力反射）
  职责：管"我能操作什么"，只暴露原子能力，不包含编排逻辑
  face_enrollment (StatefulChannel)
  ├── camera: capture_frame()
  ├── face_store: save_face() / train() / verify()
  └── user_guide: show_instruction() / play_voice()
```

### Decoupling: Face Enrollment as Independent App

人脸录入是独立的 MOSS App，可以跨项目复用：

```
workspace/apps/sensing/face_enrollment/
├── APP.md
├── pyproject.toml
├── main.py                  # App 入口
├── channels/                # Channel 树（原子能力）
├── ghost/                   # Ghost（任务状态 + prompt）
└── mindflow/                # Mindflow 配置
```

解耦要点：

1. App 通过 Matrix 注册为 Cell，独立进程，通过 zenoh 总线通讯
2. Channel 只暴露原子能力，不包含录入流程逻辑
3. Ghost 持有任务状态（进度、重试、超时），可序列化，进程重启可恢复
4. 引导策略是 prompt 不是代码，不同项目可替换 prompt 改变交互风格
5. 不依赖 ReachyMini 硬件：摄像头抽象为 `capture_frame() → image`，人脸检测抽象为 `detect(image) → faces`，具体实现在 bootstrap 时注入

### What Happens to Existing Code

| 现有代码 | 去向 |
|---------|------|
| `EnrollingState` | 删除。ChannelState 不适合做长程任务编排 |
| `Vision.enroll()` | 删除。替换为 face_enrollment App 的 Channel 命令 |
| `Vision.unenroll()` / `Vision.rename()` | 保留。简单的 CRUD 操作，适合作为 Channel 命令 |
| `train_face.py` | 迁移到 face_enrollment App 的 store_channel.train() |
| `MossInReachyMini.start_enrolling()` | 删除。替换为 Ghost 打开 face_enrollment App |
| `FaceRecognizer.add_known_face()` 等 | 保留。作为底层能力被 face_enrollment App 调用 |

### Design Principles for Face Enrollment

1. 任务状态不下沉到 Channel。录入进度、重试次数、用户偏好属于 Ghost 的记忆层
2. 引导策略写成 prompt 而非代码。不同用户需要不同的引导风格
3. 感知超时要优雅降级。Mindflow Impulse 超时后 Ghost 进入静默等待状态
4. App 独立性：可独立迭代、独立测试，不依赖 ReachyMini 具体硬件
5. 双工交互：AI 主动说话，用户用语音和动作自然回应

## Rejected Alternatives

- **不改结构，只修 bug** — 类拓扑的混乱会在后续开发中持续制造问题
- **FrameProcessor（采集+检测+识别）单一入口** — 把不同性质的计算（IO 采集 vs ONNX 推理）塞进同一个循环，和 CameraWorker 犯了同样的错误。正确的边界是：感知（FacePerceiver）和采集是独立消费者，各自从帧源按自己的频率取帧
- **FaceDetector + FaceRecognizer 拆分成两个类** — InsightFace 一次推理同时出 bbox 和 embedding，拆分只增加概念负担和参数传递，不解决实际问题。FacePerceiver 合并两者
- **引入中心化帧分发（FrameHub / SharedFrameSource）** — 消费者采样率本就不同，不需要也不应该共享同一帧。各自从 FrameSource 取各自需要的频率
- **全异步化（FacePerceiver 改为 async）** — InsightFace ONNX 推理是 CPU 密集型，放 async 会阻塞事件循环。线程做推理是对的
- **引入 multiprocessing** — 跨进程共享 numpy 的复杂度远超收益
- **FaceTracker 独立类** — 偏移计算、插值、track_lost 是 HeadTracker 的视觉伺服逻辑，不应拆开
- **人脸录入保留 EnrollingState 改进** — ChannelState 机制本身不适合长程多步交互任务。正确的做法是 Ghost + Mindflow + App，与 ChannelState 是两个维度的抽象