---
created: 2026-07-23
updated: 2026-07-23
status: planned
parent: FEATURE.md (Reachy Mini App Migration)
---

# Step 10: Vision-Identity 解耦 & Vision 独立 App

**目标**：将 ONNX 视觉模型（人脸检测/embedding + 手势识别）抽成独立 `apps/utility/vision_infer/` App（全局单例加载），通过 HTTP 对外提供视觉推理服务；引入 `face_id` 匿名标识符解耦 vision 与 identity；ReachyMini app 通过 HTTP client 调 vision_infer 获取检测结果，不直接 import ONNX 依赖。

## 1. 架构设计

```
apps/utility/vision_infer/ (独立进程)         apps/bodies/reachy_mini/
──────────────────────────────────            ─────────────────────────
aiohttp HTTP server (:19876)                  Camera 采集 → JPEG 编码
  │                                             │
  ├─ GET /health → {"status":"ready"}           ├─ GET /health → 探测可用性
  │                                               │
  └─ POST /detect ← JPEG bytes                  ├─ POST /detect(jpeg) → JSON
       │                                          │     face_id, bbox, embedding
       ├─ ONNX 模型(全局唯一加载)                  │     hands: [{name, bbox, score}]
       ├─ insightface 检测 + embedding             │
       ├─ mediapipe 手势识别                       ├─ PersonBinderClient
       ├─ AnonymousFaceMatcher.match()             │     resolve(face_id) → person_id
       │                                          │
       └─ 返回 JSON: face_id, embedding, hands    └─ Perceiver → CTML → Ghost
```

### 关键设计决策

1. **Vision 是独立 MOSS app**，有自己的 `pyproject.toml`（声明 ONNX 依赖：`insightface`、`onnxruntime`、`mediapipe` 等）。所有 ML 模型在 vision_infer 进程内加载一次，多摄像头源共享同一份模型。

2. **数据面走 HTTP，不走 Matrix**。帧数据是 JPEG bytes（30-50KB/帧，5-10fps = 150-500KB/s），Matrix stream（Zenoh pub/sub）设计目标是轻量 topic 广播，不适合点对点高频图像传输。aiohttp 做 HTTP server `POST /detect`，双向请求-响应自然携带结果，不需要两套单向通道拼接。

3. **固定端口 + 配置覆盖**。默认 `127.0.0.1:19876`，两端各自 yml 可覆盖。不需要 Cache 做服务发现——端口是约定的，发请求就知道在不在。

4. **ReachyMini 不 import ONNX 依赖**。app 只依赖 `aiohttp`（client 做 HTTP 请求）。视觉模型是 vision_infer app 的部署依赖，不是 reachy_mini 的代码依赖。

5. **优雅降级**。vision_infer app 未部署或不可用时，ReachyMini 打印错误日志，跳过人脸/手势检测，其他能力（语音、躯体控制、舞蹈等）不受影响。

6. **手势也走 vision_infer**。mediapipe 手势模型与 insightface 人脸模型同样依赖 ONNX runtime，放在同一进程避免多进程各自加载、浪费 GPU/内存资源。

## 2. HTTP API 契约

```
GET /health
  → 200 {"status": "loading"}    # ONNX 模型加载中
  → 200 {"status": "ready"}      # 就绪，可接收 /detect 请求
  → 连接失败/timeout              # vision_infer 未部署

POST /detect
  Content-Type: application/octet-stream
  Body: JPEG bytes
  → 200 {
      "face": {
        "face_id": "tmp_3a8f",          # 匿名标识符（无脸时为 null）
        "bound": false,                  # 是否为已录入人脸
        "bbox": [x, y, w, h],           # 人脸框（像素坐标）
        "embedding": [0.1, ...]          # 512-dim embedding
      },
      "hands": [                         # 手势列表（可为空）
        {"name": "open_palm", "bbox": [x1, y1, x2, y2], "score": 0.92}
      ],
      "ts": 1711234567.89               # 时间戳
    }
  → 500 {"error": "..."}                # 推理异常
```

## 3. 设计原则：face_id 解耦

**"看见脸"是躯体的事，"认识谁"是 Ghost 的事。** `face_id` 是匿名标识符，gallery 永远不知道 person 概念，只返回 face_id。person 映射由 Ghost 侧的 PersonBinder 维护。

### AnonymousFaceMatcher（vision_infer app 内）

```
依赖: numpy, cv2, insightface（纯 ML 库，零 identity 依赖）

_bound: Dict[face_id, embedding]        ← known_faces.json，启动加载
_strangers: LRUPool(max_size=64)         ← 纯内存，LRU 淘汰

match(embedding) → face_id | None
  → 查 _bound → 查 _strangers → 新 face_id 放入 _strangers
```

- 新脸自动分配 face_id 进 LRU 池，不写盘
- LRU 池变化 → debounce 写 known_faces.json，vision_infer 自管
- match 返回 face_id，不返回 person_id

### PersonBinder（Ghost 侧写入，Cache 同步到 App）

```
Ghost 进程:
  PersonBinder.bind(face_id, name)
    → person_id = make_person_id(name)
    → 写 bindings.jsonl: face_id → person_id
    → cache.set("identity/bindings/<face_id>", person_id)

ReachyMini 进程（启动时）:
  PersonBinderClient.load_all()
    → 从 Cache 批量拉所有 bindings → 本地 Dict
    → 订阅 Cache 变更 → 增量更新

ReachyMini 进程（运行时）:
  PersonBinderClient.resolve(face_id) → person_id | None
    → 本地内存查表，零延迟
```

### 数据所有权

| 数据 | 位置 | 写入者 | 语义 |
|------|------|--------|------|
| `known_faces.json` | vision_infer runtime | AnonymousFaceMatcher（自管） | "这张脸长什么样" |
| `bindings.jsonl` | Ghost runtime/identity/ | PersonBinder | "这张脸是谁" |
| 名字/Profile | Ghost identity/ | IdentityService | "这个人叫什么" |

## 4. Enroll 流程

```
陌生脸出现:
  POST /detect(jpeg) → {"face": {"face_id": "tmp_3a8f", "bound": false}, "hands": [], ...}
  PersonBinderClient.resolve("tmp_3a8f") → None
  Perceiver → CTML → LLM context: "一张陌生面孔，face_id=tmp_3a8f"

Ghost 决定录入:
  LLM 输出 CTML:
    identity:bind_face face_id="tmp_3a8f" name="Alice"

  IdentityChannel（Ghost 进程内）:
    PersonBinder.bind("tmp_3a8f", "Alice")
      → person_id = "alice_001"
      → 写 bindings.jsonl
      → cache.set("identity/bindings/tmp_3a8f", "alice_001")
      → ReachyMini 侧 PersonBinderClient 增量更新

同一张脸以后再出现:
  POST /detect(jpeg) → {"face": {"face_id": "tmp_3a8f"}, ...}
  PersonBinderClient.resolve("tmp_3a8f") → "alice_001"   ← 本地内存，零延迟
  IdentityService.resolve_name("alice_001") → "Alice"
  → LLM context: "Alice 出现了"
```

## 5. Identity Channel 命令（给 LLM 看）

注册在 Ghost 侧：

```
identity:bind_face       face_id, name             给陌生脸命名，创建 person
identity:unbind_face     face_id                   解除绑定（person 保留）
identity:merge_faces     from_face_id, to_face_id  合并两张脸到同一个人
identity:list_persons    -                         列出所有认识的人
identity:rename          old_name, new_name        改名字
```

## 6. 改动清单

### 新增：`apps/utility/vision_infer/` App

- `APP.md` — app 元信息
- `main.py` — aiohttp HTTP server（`GET /health` + `POST /detect`），加载 ONNX 模型，构造 `AnonymousFaceMatcher`
- `pyproject.toml` — 声明 `insightface`、`onnxruntime`、`mediapipe`、`aiohttp` 等 ML 依赖
- `configs/vision_infer.yml` — `port: 19876`（可覆盖）
- `src/engine.py` — `VisionEngine`：ONNX 模型加载 + 人脸检测 + 手势识别 + embedding 提取 + gallery 匹配
- `src/backends/` — ML 实现（从 reachy_mini 搬入）
  - `face/` — insightface / yolo_mobileface
  - `gesture/` — mediapipe / yolo_gesture
  - `model_store.py`、`runner.py`
- `src/face_backend.py` — `FaceBackend` ABC + `FaceDetectionResult` dataclass
- `src/gesture_backend.py` — `GestureBackend` ABC + `HandGesture` dataclass
- `src/gallery/anonymous_face_matcher.py` — `FaceMatcher` ABC + `AnonymousFaceMatcher`（LRU 池 + embedding 匹配 + 自管持久化）
- `src/gallery/__init__.py`
- `tests/` — vision_infer app 专属测试

### 修改：`apps/bodies/reachy_mini/`

- `main.py` — 新增 HTTP client（连 vision_infer app），构造 `PersonBinderClient`；删除 face_backend/gesture_backend 本地初始化
- `configs/reachy_mini.yml` — 新增 `vision_infer_endpoint: "http://127.0.0.1:19876"`
- `src/vision/perceiver.py` — 视觉路径改为：HTTP 调 vision_infer → 拿 face_id + hands → `PersonBinderClient.resolve()` → FaceTracker + PresenceDetector
- `src/vision/base.py` — 移除 `FaceMatcher` ABC（已搬走），只保留 `BasePerceiver`
- `src/vision/` — 移除 `face_backend.py`、`gesture_backend.py`、`backends/`
- `src/components/vision.py` — 构造函数：`identity` → `binder`
- `src/matcher/` — 整体移除（`anonymous_face_matcher.py` → vision_infer，`person_binder_client.py` → framework）
- `pyproject.toml` — 移除 ONNX/insightface/mediapipe 依赖

### 新增（framework 内）

- `src/framework/vision/types.py` — 轻量类型定义（HTTP API 响应 dataclass），供 reachy_mini 和 vision_infer 共享
- `src/framework/vision/__init__.py` — 只导出轻量类型

### 修改（framework 内）

- `src/framework/identity/` — 搬入 `person_binder_client.py`（从 reachy_mini/src/matcher/）
- `src/framework/identity/__init__.py` — 导出 `PersonBinder`、`PersonBinderClient`

### 删除/清理

- `apps/bodies/reachy_mini/src/vision/backends/` → 迁入 `apps/utility/vision_infer/src/backends/`
- `apps/bodies/reachy_mini/src/vision/face_backend.py` → 迁入 `apps/utility/vision_infer/src/`
- `apps/bodies/reachy_mini/src/vision/gesture_backend.py` → 迁入 `apps/utility/vision_infer/src/`
- `apps/bodies/reachy_mini/src/matcher/` → 分解迁出
- 顶层 `pyproject.toml` 中的 ONNX/insightface/mediapipe 依赖声明（如果 reachy_mini 是最后使用者）
- `tests/vision/` → `apps/utility/vision_infer/tests/`（ML 相关测试）

## 7. ReachyMini app 启动时的视觉初始化

```python
# main.py 中
import aiohttp

vision_endpoint = cfg.vision_infer_endpoint  # 默认 http://127.0.0.1:19876
vision_available = False

async with aiohttp.ClientSession() as http:
    try:
        async with http.get(f"{vision_endpoint}/health") as resp:
            if resp.status == 200:
                data = await resp.json()
                if data.get("status") == "ready":
                    vision_available = True
    except Exception:
        logger.error("vision_infer app 未部署或不可用，视觉感知不可用")

    if vision_available:
        # 启动视觉感知循环，定时 POST /detect
        ...
```

## 8. 依赖关系

```
Step 10 依赖:
  Step 6 (app 目录已规范化，源码在 src/ 下)
  Step 8 (E2E 验证通过，RemoteSpeech 连接正常)

Step 10 与 Step 9 可并行:
  Step 8 → Step 9 (改名) / Step 10 (vision 解耦)
```
