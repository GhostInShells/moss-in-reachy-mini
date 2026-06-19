---
title: Pluggable Vision Backend
status: completed
priority: P0
created: 2026-06-12
updated: 2026-06-19
status_note: FaceBackend / GestureBackend、默认实现、IoC 装配和集成测试均已完成，并通过真机验证。
depends: []
milestone:
description: >-
  解耦 Perceiver 与底层 ML 框架（InsightFace / MediaPipe），通过 Protocol 定义 FaceBackend 和 GestureBackend
  接口。保留现有 InsightFace + MediaPipe 作为默认实现，验证架构低耦合性，为后续 RDK X5 NPU 等框架替换做准备。
---

# Pluggable Vision Backend

## Motivation

当前视觉感知核心 `Perceiver`（`src/framework/vision/perceiver.py:132`）直接硬编码依赖 `insightface.app.FaceAnalysis`：

- `__init__` 中直接实例化 `FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])` 并调用 `prepare()`
- `_loop()` 中直接调用 `self._app.get(frame)` 做人脸检测 + 特征提取
- `extract_embedding()` 也直接绑死 `self._app.get()`

同时，`WaveDetector`（`src/framework/vision/wave_detector.py:54`）直接硬编码依赖 MediaPipe `HandLandmarker`，模型下载 URL 写死。

这导致两个维度都无法替换：
1. **框架级替换**：无法将 CPU InsightFace 换成 RDK X5 NPU SDK 等其他推理引擎
2. **模型级切换**：`model_name="buffalo_l"` 只是 `Perceiver` 构造函数的默认参数，不是真正的可插拔抽象

本 feature 的目标是将 `Perceiver` 改造成纯 orchestrator（调度器），所有框架级依赖通过 Protocol 注入。

---

## Key Decisions

### 1. 两个独立的 Protocol，不是一个大而全的 VisionBackend

将人脸检测/识别和手势检测拆分为 `FaceBackend` 和 `GestureBackend` 两个独立 Protocol。

**原因**：
- 两个能力替换的维度完全不同。人脸 backend 关心的是检测模型 + 嵌入模型（insightface / RDK NPU / ONNXRuntime），手势 backend 关心的是手部关键点检测（MediaPipe / OpenPose / 自定义模型）。
- 未来可能只替换其中一个。比如保留 MediaPipe 挥手检测，但人脸换成 NPU 加速模型。合并成一个 Protocol 会强迫替换方实现不需要的能力。
- `Perceiver` 内部对两者的调用时机和生命周期管理本来就不同（人脸每帧必调，手势每帧调但独立初始化）。

### 2. FaceBackend 的返回格式：FaceDetectionResult 值对象

`FaceBackend.detect_faces(frame_bgr) -> List[FaceDetectionResult]`

```python
@dataclass
class FaceDetectionResult:
    bbox: NDArray[np.float32]          # [x1, y1, x2, y2]
    center_norm: NDArray[np.float32]   # [-1, 1] 归一化中心点
    embedding: NDArray[np.float32]     # 特征向量
    confidence: float                  # 检测置信度
```

**原因**：
- `Perceiver._loop()` 目前从 `insightface.Face` 对象中提取 `bbox`, `embedding`, `det_confidence` 并计算 `center_norm`。这个提取逻辑属于框架细节，不应留在 orchestrator 中。
- 将提取逻辑下放到 `InsightFaceBackend`，`Perceiver` 只消费标准化后的值对象，实现真正的框架无关。
- `center_norm` 的计算需要知道图像宽高，backend 在检测时自然拥有这个信息，比传回原始坐标让 `Perceiver` 再转换更合理。

### 3. GestureBackend 不是直接暴露 WaveDetector，而是做一层薄代理

`MediaPipeWaveBackend` 内部持有 `WaveDetector` 实例，而不是让 `Perceiver` 直接持有 `WaveDetector`。

**原因**：
- `WaveDetector` 的接口（`detect()`, `is_ready`, `ensure_loaded_async()`, `close()`, `hands`, `tracked_handedness` 等）非常丰富，但 `GestureBackend` Protocol 只需要 `detect()` + `prepare_async()` + `close()` 三个方法。
- 薄代理层让 `Perceiver` 只依赖最小接口，未来替换为其他手势检测方案时不需要了解 `WaveDetector` 的复杂状态。
- `MediaPipeWaveBackend.detect()` 内部处理 `is_ready` guard 和异常捕获，避免 `Perceiver._loop()` 中出现手势相关的防御性代码。

### 4. Perceiver 移除所有 insightface / mediapipe import

重构后 `perceiver.py` 中不能出现 `insightface` 或 `mediapipe` 的 import。

**原因**：
- 这是验证低耦合性的硬性指标。如果 `Perceiver` 还 import 任何框架，说明抽象不完整。
- `FaceTracker`, `PresenceDetector`, `FaceRecognizer` 已经是框架无关的，只缺 `Perceiver`。

### 5. IoC Provider 模式注册 backends，每个 mode 都要注册

项目使用 MOSS 的 IoC 容器（`ghoshell_container`）。Provider 声明放在 `.moss_ws/src/MOSS/modes/*/providers.py`，每个 mode 独立声明。

**原因**：
- 这是项目现有模式。`ReachyMiniFrameSourceProvider` 已经在每个 mode 的 `providers.py` 中声明（`frame_source_provider = ReachyMiniFrameSourceProvider()`）。
- 不同 mode 可能使用不同 backend 实现（比如 `live_stream` mode 用轻量模型，`default` mode 用高精度模型），mode 级注册提供这种灵活性。
- MOSS 启动时自动扫描 `providers.py` 中的 `<name>_provider` 变量并注入容器。

### 6. train_face.py 直接构造 InsightFaceBackend，不走 IoC

`src/moss_in_reachy_mini/scripts/train_face.py` 是独立脚本，不经过 MOSS runtime。它应直接 `from framework.vision.backends import InsightFaceBackend` 并构造，不通过 container。

**原因**：
- 独立脚本没有 IoC container，走 container 需要额外 bootstrap 成本。
- 脚本只用到 `extract_embedding()`，用 `_DummyFrameSource` + `_DummyGestureBackend` + `InsightFaceBackend` 显式注入即可。

---

## Execution Plan

### Phase 1: Define Protocols

**New files**:
- `src/framework/vision/face_backend.py`
- `src/framework/vision/gesture_backend.py`

**`face_backend.py`**:
```python
from typing import Protocol, Optional, List
from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray


@dataclass
class FaceDetectionResult:
    bbox: NDArray[np.float32]
    center_norm: NDArray[np.float32]
    embedding: NDArray[np.float32]
    confidence: float


class FaceBackend(Protocol):
    def detect_faces(self, frame_bgr: NDArray[np.uint8]) -> List[FaceDetectionResult]: ...
    def extract_embedding(self, face_img_rgb: NDArray[np.uint8]) -> Optional[NDArray[np.float32]]: ...
    def prepare_async(self) -> None: ...
    def close(self) -> None: ...
```

**`gesture_backend.py`**:
```python
from typing import Protocol
import numpy as np
from numpy.typing import NDArray


class GestureBackend(Protocol):
    def detect(self, frame_bgr: NDArray[np.uint8]) -> bool: ...
    def prepare_async(self) -> None: ...
    def close(self) -> None: ...
```

### Phase 2: Create Backend Implementations

**New directory**: `src/framework/vision/backends/`

**`src/framework/vision/backends/__init__.py`**:
```python
from framework.vision.backends.insightface_backend import InsightFaceBackend
from framework.vision.backends.mediapipe_wave_backend import MediaPipeWaveBackend

__all__ = ["InsightFaceBackend", "MediaPipeWaveBackend"]
```

**`src/framework/vision/backends/insightface_backend.py`**:

将 `perceiver.py` 中所有 `insightface` 相关逻辑搬迁至此：

- `__init__` 接收 `model_name`, `det_thresh`, `det_size`, `providers`, `logger`
- `_ensure_loaded()`：懒加载 `FaceAnalysis`，同步 prepare
- `detect_faces(frame_bgr)`：调用 `self._app.get(frame_bgr)`，遍历结果构建 `FaceDetectionResult` 列表。注意要 `insight_image.ImageCache.data.clear()`
- `extract_embedding(face_img_rgb)`：RGB→BGR 转换后调用 `self._app.get()`，取 `faces[0].normed_embedding`
- `prepare_async()`：空操作
- `close()`：`self._app = None`

**`src/framework/vision/backends/mediapipe_wave_backend.py`**:

- `__init__` 接收 `logger`，内部构造 `WaveDetector(...)`
- `detect(frame_bgr)`：如果 `self._wave_detector.is_ready` 为 False 返回 False；否则代理到 `self._wave_detector.detect(frame_bgr)`，异常时 log warning 并返回 False
- `prepare_async()`：代理到 `self._wave_detector.ensure_loaded_async()`
- `close()`：代理到 `self._wave_detector.close()`

### Phase 3: Refactor Perceiver

**Modified file**: `src/framework/vision/perceiver.py`

具体变更（按行号）：

1. **移除 import**（第 9-10 行）：
   ```python
   # 删除
   from insightface.app import FaceAnalysis
   from insightface.data import image as insight_image
   ```

2. **新增 import**：
   ```python
   from framework.vision.face_backend import FaceBackend
   from framework.vision.gesture_backend import GestureBackend
   ```

3. **移除 WaveDetector import**（第 17 行）：
   ```python
   # 删除
   from framework.vision.wave_detector import WaveDetector
   ```

4. **`__init__` 签名变更**（第 135-145 行）：
   从：
   ```python
   def __init__(
       self,
       source: FrameSource,
       recognizer: FaceRecognizer,
       *,
       model_name: str = "buffalo_l",
       det_thresh: float = 0.5,
       det_size: Tuple[int, int] = (480, 480),
       fps: float = 8.0,
       logger = None,
   ):
   ```
   改为：
   ```python
   def __init__(
       self,
       source: FrameSource,
       recognizer: FaceRecognizer,
       *,
       face_backend: FaceBackend,
       gesture_backend: GestureBackend,
       fps: float = 8.0,
       logger = None,
   ):
   ```

5. **移除 `FaceAnalysis` 实例化**（第 150-152 行）：
   删除 `providers = ['CPUExecutionProvider']`、`self._app = FaceAnalysis(...)`、`self._app.prepare(...)` 三行。

6. **替换 `_wave_detector` 为 `_gesture_backend`**（第 161 行）：
   删除 `self._wave_detector = WaveDetector(logger=self.logger)`，改为使用传入的 `gesture_backend`。

7. **`start()` 变更**（第 174-181 行）：
   将 `self._wave_detector.ensure_loaded_async()` 改为 `self._gesture_backend.prepare_async()`

8. **`stop()` 变更**（第 183-189 行）：
   将 `self._wave_detector.close()` 改为 `self._gesture_backend.close()`

9. **`extract_embedding()` 变更**（第 224-235 行）：
   整个方法体替换为：
   ```python
   def extract_embedding(self, face_img: NDArray[np.uint8]) -> Optional[NDArray[np.float32]]:
       return self._face_backend.extract_embedding(face_img)
   ```

10. **`crop_face_from_bbox()`**：保持不变，这是纯图像处理逻辑，框架无关。

11. **`_loop()` 人脸检测块变更**（第 279-297 行）：
    从：
    ```python
    faces = self._app.get(frame.copy())
    insight_image.ImageCache.data.clear()
    h, w = frame.shape[:2]
    face_dets = []
    for face in faces:
        embedding = face.normed_embedding.astype(np.float32)
        name, _score = self.recognizer.match(embedding)
        center_x = (face.bbox[0] + face.bbox[2]) / 2.0
        center_y = (face.bbox[1] + face.bbox[3]) / 2.0
        norm_x = (center_x / w) * 2.0 - 1.0
        norm_y = (center_y / h) * 2.0 - 1.0
        face_dets.append({...})
    ```
    改为：
    ```python
    face_results = self._face_backend.detect_faces(frame.copy())
    face_dets = []
    for face in face_results:
        name, _score = self.recognizer.match(face.embedding)
        face_dets.append({
            "name": name,
            "center": face.center_norm,
            "bbox": face.bbox,
            "embedding": face.embedding,
            "confidence": face.confidence,
        })
    ```

12. **`_loop()` 挥手检测块变更**（第 348-356 行）：
    从：
    ```python
    if self._wave_detector.is_ready:
        try:
            if self._wave_detector.detect(frame):
                self.push_event(PresenceEvent("user_waving", ...))
        except Exception:
            self.logger.warning("WaveDetector detect() crashed!")
            self.logger.exception("WaveDetector crash in loop")
    ```
    改为：
    ```python
    try:
        if self._gesture_backend.detect(frame):
            self.push_event(PresenceEvent("user_waving", ...))
    except Exception:
        self.logger.warning("gesture_backend.detect() crashed!")
        self.logger.exception("GestureBackend crash in loop")
    ```

### Phase 4: IoC Providers + Assembly

**New file**: `src/moss_in_reachy_mini/vision/providers.py`

```python
from ghoshell_common.contracts import LoggerItf
from ghoshell_container import IoCContainer, Provider

from framework.vision.face_backend import FaceBackend
from framework.vision.gesture_backend import GestureBackend
from framework.vision.backends import InsightFaceBackend, MediaPipeWaveBackend


class InsightFaceBackendProvider(Provider[FaceBackend]):
    def singleton(self) -> bool:
        return True

    def factory(self, con: IoCContainer) -> FaceBackend:
        logger = con.force_fetch(LoggerItf)
        return InsightFaceBackend(
            model_name="buffalo_l",
            det_thresh=0.5,
            det_size=(480, 480),
            logger=logger,
        )


class MediaPipeWaveBackendProvider(Provider[GestureBackend]):
    def singleton(self) -> bool:
        return True

    def factory(self, con: IoCContainer) -> GestureBackend:
        logger = con.force_fetch(LoggerItf)
        return MediaPipeWaveBackend(logger=logger)
```

**Modified file**: `src/moss_in_reachy_mini/channel.py`

在 `_bootstrap_reachy_mini` 的 vision pipeline try 块中：
1. 新增 import：`from framework.vision.face_backend import FaceBackend` 和 `from framework.vision.gesture_backend import GestureBackend`
2. `frame_source = container.force_fetch(FrameSource)` 后添加：
   ```python
   face_backend = container.force_fetch(FaceBackend)
   gesture_backend = container.force_fetch(GestureBackend)
   ```
3. `Perceiver(...)` 构造时传入 `face_backend=face_backend, gesture_backend=gesture_backend`

**Modified files**（每个 mode 的 providers.py）：
- `.moss_ws/src/MOSS/modes/default/providers.py`
- `.moss_ws/src/MOSS/modes/show/providers.py`
- `.moss_ws/src/MOSS/modes/ghost_a/providers.py`
- `.moss_ws/src/MOSS/modes/ghost_b/providers.py`
- `.moss_ws/src/MOSS/modes/live_stream/providers.py`

每个文件添加：
```python
from moss_in_reachy_mini.vision.providers import InsightFaceBackendProvider, MediaPipeWaveBackendProvider

insightface_backend_provider = InsightFaceBackendProvider()
mediapipe_wave_backend_provider = MediaPipeWaveBackendProvider()
```

### Phase 5: Update train_face.py

**Modified file**: `src/moss_in_reachy_mini/scripts/train_face.py`

1. 新增 import：`from framework.vision.backends import InsightFaceBackend`
2. 在 `face_recognizer` 创建后，构造 `face_backend = InsightFaceBackend(model_name="buffalo_l")`
3. 添加 dummy gesture backend：
   ```python
   class _DummyGestureBackend:
       def detect(self, frame): return False
       def prepare_async(self): pass
       def close(self): pass
   ```
4. `Perceiver(...)` 构造时传入 `face_backend=face_backend, gesture_backend=_DummyGestureBackend()`

### Phase 6: Tests

**New file**: `tests/vision/mock_backends.py`

```python
from typing import List, Optional
import numpy as np
from numpy.typing import NDArray

from framework.vision.face_backend import FaceBackend, FaceDetectionResult
from framework.vision.gesture_backend import GestureBackend


class MockFaceBackend(FaceBackend):
    def __init__(self, detections: List[FaceDetectionResult] | None = None):
        self.detections = detections or []
        self.prepare_async_called = False
        self.close_called = False
        self.extract_calls: List[NDArray[np.uint8]] = []

    def prepare_async(self) -> None:
        self.prepare_async_called = True

    def detect_faces(self, frame_bgr: NDArray[np.uint8]) -> List[FaceDetectionResult]:
        return list(self.detections)

    def extract_embedding(self, face_img_rgb: NDArray[np.uint8]) -> Optional[NDArray[np.float32]]:
        self.extract_calls.append(face_img_rgb)
        return np.random.randn(512).astype(np.float32)

    def close(self) -> None:
        self.close_called = True


class MockGestureBackend(GestureBackend):
    def __init__(self, should_detect: bool = False):
        self.should_detect = should_detect
        self.prepare_async_called = False
        self.close_called = False
        self.detect_calls: List[NDArray[np.uint8]] = []

    def prepare_async(self) -> None:
        self.prepare_async_called = True

    def detect(self, frame_bgr: NDArray[np.uint8]) -> bool:
        self.detect_calls.append(frame_bgr)
        return self.should_detect

    def close(self) -> None:
        self.close_called = True
```

**New file**: `tests/vision/test_perceiver.py`

测试用例：
1. `test_perceiver_init_with_mocks`：用 `MockFaceBackend` + `MockGestureBackend` + dummy frame source 构造 `Perceiver`，验证无异常
2. `test_start_calls_gesture_prepare_async`：`start()` 后断言 `mock_gesture.prepare_async_called is True`
3. `test_stop_calls_gesture_close_and_source_close`：`stop()` 后断言 `mock_gesture.close_called is True`，dummy source 的 `close()` 被调用
4. `test_extract_embedding_delegates_to_face_backend`：调用 `perceiver.extract_embedding(img)`，断言 `mock_face.extract_calls` 包含该 img
5. `test_loop_produces_perception_with_correct_positions`：构造一个带 1 个 detection 的 `MockFaceBackend`，让 `FaceRecognizer` match 返回已知名字。启动 loop，sleep 短暂时间，获取 `get_latest()`，验证 `Perception.positions` 长度和字段正确
6. `test_loop_generates_waving_event_when_gesture_detects`：`MockGestureBackend(should_detect=True)`，启动 loop，sleep 后 `drain_events()`，验证包含 `user_waving` 事件

**现有测试**：`tests/vision/test_wave_detector.py` 和 `tests/face_enrollment/test_service.py` 不应需要修改。`test_wave_detector.py` 测试 `WaveDetector` 内部算法，与 `MediaPipeWaveBackend` 薄代理无关。`test_service.py` 使用 `FakeFaceDetector`，与 `Perceiver` 解耦。

### Phase 7: Verification

1. `pytest tests/vision/ tests/face_enrollment/ -v` —— 所有现有测试通过
2. `pytest tests/vision/test_perceiver.py -v` —— 新增测试通过
3. 运行 `python -c "from framework.vision.backends import InsightFaceBackend, MediaPipeWaveBackend; print('OK')"` 验证模块可导入
4. 手动验证：启动项目，确认人脸识别和挥手检测行为与重构前一致

---

## Rejected Alternatives

### 单一大 Protocol `VisionBackend`

将人脸检测、特征提取、手势检测合并为一个 `VisionBackend` Protocol。

**Rejected because**：
- 人脸和手势的替换维度完全不同。合并后如果想只换人脸模型，必须同时实现手势接口的 passthrough，增加无意义代码。
- 两个 backend 的生命周期和调用频率差异大（人脸每帧必调，手势检测错误容忍度更高），合并会模糊这种差异。

### Perceiver 保留懒加载模型参数，通过配置字符串切换

`Perceiver.__init__` 保留 `model_name`, `det_thresh` 等参数，内部根据 `backend_type: str` 构造不同实现。

**Rejected because**：
- 这是工厂模式的反模式。`Perceiver` 作为 orchestrator 不应该知道任何框架特定的参数（如 `det_size`, `providers`）。
- 不同 backend 的参数集合完全不同（InsightFace 有 `det_size`，RDK NPU 可能有 `device_id` / `quantization_mode`），无法用一个统一配置覆盖。
- 构造 backend 的职责应上移到 IoC Provider 层或调用方。

### 直接让 WaveDetector 实现 GestureBackend Protocol

不创建 `MediaPipeWaveBackend` 代理，直接修改 `WaveDetector` 使其满足 `GestureBackend`。

**Rejected because**：
- `WaveDetector` 是一个具体类，已经有丰富的公开接口（`hands`, `samples`, `tracked_handedness` 等诊断属性）。直接改它会影响现有测试和潜在的外部使用者。
- 代理模式让 `WaveDetector` 保持不变，新增层只负责接口适配，风险最小。

---

## Implementation Notes

- `insightface` 的 `ImageCache.data.clear()` 调用必须在每次 `self._app.get()` 后执行，否则内存泄漏。这个细节要搬迁到 `InsightFaceBackend.detect_faces()` 和 `extract_embedding()` 中。
- `Perceiver._loop()` 中 `frame.copy()` 的语义保持不变。`InsightFaceBackend.detect_faces()` 接收的是 BGR 帧，负责内部处理。
- `FaceEnrollmentService`（`src/moss_in_reachy_mini/face_enrollment/service.py`）依赖的 `FaceDetector` Protocol（`src/moss_in_reachy_mini/face_enrollment/contracts.py`）要求 `get_latest()` 和 `extract_embedding()`。`Perceiver` 仍保留这两个方法，所以 `FaceEnrollmentService` 无需修改。
- `HeadTracker` 和 `Head` 组件通过 `Perceiver.get_latest()` 消费 `Perception`，与 backend 无关，无需修改。
- `FaceRecognizer` 只负责已知人脸库的 cosine similarity 匹配，不持有模型，无需修改。
- `PresenceDetector` 只消费识别后的名字集合，无需修改。
- `FaceTracker` 只消费归一化后的中心点坐标，无需修改。
- 如果新增 backend 实现时需要不同的 embedding 维度（如 256-d vs 512-d），`FaceRecognizer` 的 cosine similarity 逻辑不受影响，但已保存的 `known_faces.json` 需要重新训练。这不属于本 feature 的范围。
- Mode providers 注册方式：MOSS 启动时扫描 `providers.py` 中以 `_provider` 结尾的变量名，自动调用 `container.register()`。因此变量名必须是 `insightface_backend_provider` 和 `mediapipe_wave_backend_provider`（或类似以 `_provider` 结尾）。

---

## Progress

> 记录 feature 实现过程中的关键变更和状态，不修改上方设计文档。

### 2026-06-13: 前置优化完成

重构前对当前代码库做了两项优化，后续实现 Phase 2-3 时需对齐：

**1. 人脸识别模型升级：`buffalo_l` → `buffalo_m`**

| 项目 | 旧值 | 新值 |
|---|---|---|
| 模型名 | `buffalo_l` | `buffalo_m` |
| 推理 providers | `['CPUExecutionProvider']` | `['CoreMLExecutionProvider', 'CPUExecutionProvider']` |
| 默认 FPS | 8.0 | 15.0 |

涉及文件：`src/framework/vision/perceiver.py`（`Perceiver.__init__`）

Phase 2 `InsightFaceBackend` 和 Phase 4 `InsightFaceBackendProvider` 需使用以上新默认值。

**2. 挥手检测算法升级**

`WaveDetector`（`src/framework/vision/wave_detector.py`）从简单方向变化计数升级为多手追踪 + 混合检测管线：

- **多手追踪**：基于 handedness + 空间邻近度做跨帧手部 ID 匹配，每只手独立维护样本缓冲
- **检测管线顺序**：空间位移 → 质心漂移 → FFT 周期性（主检测）→ 方向变化（宽松确认）
- **FFT 频谱集中度**：新增 `min_spectral_concentration` 检测，防止宽带噪声通过 ratio 检查
- **中值滤波**：仅用于方向变化计数（不用于 FFT 输入），去除单帧离群点
- **当前默认参数**：

| 参数 | 值 |
|---|---|
| `window_s` | 2.0 |
| `min_displacement` | 0.02 |
| `max_displacement` | 0.45 |
| `max_centroid_drift` | 0.15 |
| `min_direction_changes` | 3 |
| `direction_dead_zone` | 0.02 |
| `min_spectral_ratio` | 2.0 |
| `min_spectral_concentration` | 0.35 |
| `min_freq` / `max_freq` | 1.5 / 5.0 Hz |
| `cooldown_s` | 3.0 |

Phase 2 `MediaPipeWaveBackend` 内部构造 `WaveDetector` 时已包含以上逻辑，无需额外工作。

### 实现完成

- [x] Phase 1: 定义 `FaceBackend` / `GestureBackend` Protocol
- [x] Phase 2: 创建 `InsightFaceBackend` / `MediaPipeWaveBackend`
- [x] Phase 3: 重构 `Perceiver` 移除 insightface/mediapipe 直接依赖
- [x] Phase 4: IoC Provider 注册 + `channel.py` 装配
- [x] Phase 5: 更新 `train_face.py`
- [x] Phase 6: 添加 mock backends + Perceiver 集成测试（6 个测试用例）
- [x] Phase 7: 验证（53 个测试全部通过，真机验证通过）

---

### 2026-06-16: 真机验证与问题修复

真机验证中发现并修复了以下问题。

**1. WiFi 连接时序问题**

**现象**：重构后 channel 启动超时，ReachyMini 机身连接失败。

**根因**：旧代码在 `Perceiver.__init__` 中同步调用 `FaceAnalysis.prepare()`，模型加载耗时约 10s。这个加载窗口恰好为 ReachyMini WiFi 连接提供了稳定缓冲——`WakenState.on_startup()` 调用 `enable_motors()` / `wake_up()` 时 WiFi 已就绪。

重构将模型加载改为懒加载（`_ensure_loaded()` 在首次 `detect_faces()` 调用时触发），`Perceiver.__init__` 不再有这段同步耗时，WiFi 连接来不及稳定。

**修复**：`InsightFaceBackend.prepare_async()` 改为实际触发 `_ensure_loaded()` 同步加载模型。在 `channel.py` 中，`Perceiver` 构造前调用 `face_backend.prepare_async()`，使模型加载发生在与旧代码相同的位置，自然恢复 ~10s 的 WiFi 缓冲窗口。删除 `time.sleep(10)` 硬编码。

**涉及文件**：
- `src/framework/vision/backends/insightface_backend.py` — `prepare_async()` 调用 `_ensure_loaded()`
- `src/moss_in_reachy_mini/channel.py` — 构造 Perceiver 前触发 face backend 模型加载

**2. 挥手检测阈值未触发**

MediaPipe 手部检测正常，`WaveDetector` FFT 分析正常，但频谱集中度（`ratio>=2.0`）和频谱集中度（`concentration>=0.35`）阈值在当前用户挥手动作下达不到。实际值约 ratio=1.28, concentration 偏低。

这是 `WaveDetector` 算法参数问题，与可插拔视觉后端重构无关。WaveDetector 本身未经修改，阈值行为与重构前一致。后续单独调整阈值参数。

**3. 测试精简**

`test_perceiver.py` 删除了 2 个与 backend 解耦无关的测试用例：
- `test_crop_face_from_bbox` — 测试未改动的图像裁剪工具函数
- `test_enter_exit_motion` — 测试简单布尔状态 setter

保留 spec 要求的 6 个测试，全部通过。
