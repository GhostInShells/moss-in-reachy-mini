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

代码中有四种东西都叫 "frame"，追踪数据流时非常容易出错：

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

1. **单一数据源**：VisionHub 是唯一持有最新处理后帧的地方，所有消费者统一从此读取
2. **职责拆分**：CameraWorker → FrameProcessor(orchestrator) + FaceDetector + FaceTracker + FrameAnnotator
3. **线程安全内置**：用锁保护所有跨线程共享数据，不依赖 "刚好没触发" 的运气
4. **异步事件通知**：用 `asyncio.Event` 替代轮询，消费者只在有新帧时才被唤醒
5. **内存可控**：修复 InsightFace 泄漏的根因而非补丁，评估帧 buffer 池化
6. **命名清晰**：CameraFrame → ProcessedFrame，FrameHub → CameraCapture，numpy array 不加 frame 后缀

### New Class Topology

```
┌─────────────────────────────────────────────────────────────┐
│ CameraCapture           [thread, 25fps]                     │
│   唯一职责：调用 mini.media.get_frame()                       │
│   输出：原始 BGR NDArray（通过 Lock 保护）                     │
└────────────────────┬────────────────────────────────────────┘
                     │ raw BGR NDArray
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ FrameProcessor          [thread, ~5fps]                     │
│   编排 Detection → Recognition → Tracking 流水线             │
│   输入：原始 BGR                                         │
│   输出：ProcessedFrame → 写入 VisionHub                       │
│                                                             │
│   内部组件（同线程，无跨线程问题）：                            │
│   ├── FaceDetector    InsightFace 检测，返回 bboxes          │
│   ├── FaceRecognizer  余弦匹配 + known_faces 管理（内置锁）   │
│   ├── FaceTracker     追踪偏移 + 平滑插值                    │
│   └── FrameAnnotator  人脸框 + 名字标注（按需）                │
└────────────────────┬────────────────────────────────────────┘
                     │ ProcessedFrame [Lock]
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ VisionHub               [thread-safe bridge]                 │
│   持有最新 ProcessedFrame + asyncio.Event 通知               │
│   所有消费者的统一入口                                        │
│   方法：get_latest() → ProcessedFrame                        │
│         wait_next() → awaitable (事件驱动)                    │
└────────┬──────────┬──────────────┬──────────────────────────┘
         │          │              │
         ▼          ▼              ▼
   HeadTracker   Vision         VideoRecorder
   [async]       [async]        [thread]
```

对比旧架构的核心变化：
- **消失**：CameraWorker（拆成 FrameProcessor + 内部组件）
- **新增**：VisionHub（统一消费入口 + 事件通知）
- **重命名**：FrameHub → CameraCapture，CameraFrame → ProcessedFrame
- **FaceRecognizer 内置锁**：消除 known_faces 并发问题

### New File Structure

```
camera/
├── capture.py          # CameraCapture (was FrameHub)
├── processor.py        # FrameProcessor (orchestrator)
├── detector.py         # FaceDetector — InsightFace 检测封装
├── recognizer.py       # FaceRecognizer — 识别 + known_faces 管理（线程安全）
├── tracker.py          # FaceTracker — 追踪偏移 + 平滑插值
├── annotator.py        # FrameAnnotator (was drawer) — 人脸框绘制
├── hub.py              # VisionHub — thread-safe 分发 + 事件通知
├── models.py           # ProcessedFrame, Position, KnownFace 数据类
├── onnx_config.py      # ONNX 配置（独立文件，非 monkey-patch）
└── __init__.py
```

### Key Implementation Decisions

#### 1. VisionHub 作为统一消费入口

```python
class VisionHub:
    """Thread-safe latest ProcessedFrame + async notification."""

    def __init__(self):
        self._lock = threading.Lock()
        self._latest: ProcessedFrame | None = None
        self._event = asyncio.Event()
        self._version: int = 0  # 单调递增，消费者可判断是否有新帧

    def publish(self, frame: ProcessedFrame) -> None:
        with self._lock:
            self._latest = frame
            self._version += 1
        self._event.set()  # 唤醒所有等待的 async 消费者

    def get_latest(self) -> tuple[ProcessedFrame | None, int]:
        with self._lock:
            return self._latest, self._version
```

所有消费者（HeadTracker、Vision、VideoRecorder）只通过 VisionHub 获取帧。不再有直接读 CameraWorker/FrameHub 的路径。

#### 2. FaceRecognizer 线程安全

```python
class FaceRecognizer:
    def __init__(self, ...):
        self._known_faces_lock = threading.Lock()
        ...

    def recognize(self, embedding) -> tuple[str|None, float]:
        with self._known_faces_lock:
            # 在锁内遍历 known_faces，安全
            ...

    def add_known_face(self, name, embedding):
        with self._known_faces_lock:
            self._known_faces[name] = ...
            self._save_locked()

    def load_known_faces(self):
        with self._known_faces_lock:
            ...
```

所有对 `known_faces` 的读写都在同一把锁下进行。

#### 3. InsightFace 内存管理

- 将 InsightFace 的 `app` 封装在 `FaceDetector` 内部
- 每次 `get()` 调用后用 try/finally 确保 `image.ImageCache.data.clear()`
- 不依赖外部调用者记得手动清理
- 后续考虑升级 Python 3.12 + 新版 ONNX 时单独验证内存行为

#### 4. 帧拷贝优化

- CameraCapture 只做一次 copy 给 FrameProcessor
- ProcessedFrame 只存一份 image（RGB），标注按需生成
- raw_image（BGR）仅在 enrollment 需要裁剪人脸时临时获取，不常驻

#### 5. HeadTracker 从轮询改为事件驱动

```python
async def run(self):
    last_version = -1
    while True:
        frame, version = await self._hub.wait_next(last_version, timeout=0.1)
        if version == last_version:
            continue
        last_version = version
        # 处理新帧...
```

当前 50fps 轮询中 90% 是重复帧，改为事件驱动后只在有新帧时才被唤醒（实际 ~5fps）。

### Migration Strategy

分三个阶段，每个阶段独立可合并、可测试：

**Phase 1 — 修复 bug（不改结构）**
- FaceRecognizer 加锁（fix bug #1）
- CameraWorker target_track_name 锁一致化（fix bug #2）
- 删除死代码（fix bug #7）
- 加固 InsightFace 内存清理逻辑
- 可直接合并到 moss-upgrade，不影响其他模块

**Phase 2 — 重构结构（保持外部接口兼容）**
- 创建 VisionHub（新文件 `camera/hub.py`）
- 拆分 CameraWorker → FrameProcessor + FaceDetector + FaceTracker + FrameAnnotator
- FrameHub → CameraCapture，CameraFrame → ProcessedFrame
- 消费者逐步迁移到 VisionHub
- 保持 Vision、HeadTracker、Head 的 public API 不变

**Phase 3 — 优化 + 升级**
- HeadTracker 改为事件驱动
- 帧 buffer 池化优化内存
- Python 3.12 + 新版 ONNX 验证

### Risks

- **Phase 2 回归风险**：Head 追踪行为和录像行为不能退化。需要在真实硬件上 A/B 对比。
- **InsightFace monkey-patch**：`magic.py` 的 `model_zoo.get_model` 替换是全局生效的，拆分后需确保新 detector 中正确应用。
- **VideoRecorderWorker 双帧源**：需统一为从 VisionHub 读取（支持 raw/annotated 模式），避免退化为多路径。

## Rejected Alternatives

- **不改结构，只修 bug** — 类拓扑的混乱会在后续 Proactive Interaction 开发中持续制造问题，不值得拖延
- **全异步化（把 FaceDetector 改为 async）** — InsightFace ONNX 推理是 CPU 密集型，放 async 会阻塞事件循环，反而更差。线程做推理是对的
- **引入 multiprocessing** — 跨进程共享 numpy 的复杂度远超收益，当前线程模型足够
