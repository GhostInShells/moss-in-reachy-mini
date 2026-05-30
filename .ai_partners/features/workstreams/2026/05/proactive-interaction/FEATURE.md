---
title: Proactive Interaction
status: draft
priority: P1
created: 2026-05-26
updated: 2026-05-30
depends: [moss-upgrade, vision-optimization]
milestone:
description: >-
  在 MOSS ChannelState 架构下重新设计主动交互系统：分层级递进模型替代旧版随机概率搭话。
---

# Proactive Interaction

## Motivation

Main 分支的 WakenState 有一套基于随机概率的主动搭话系统（`_run_idle_move` 中按空闲时长计算概率、随机选 `Proactive_Prompts` 模板、通过 `ReactAgentEvent` 发送给 LLM）。moss-upgrade 分支迁移到 ChannelState 架构后，这套系统被整体移除，当前 WakenState 只有被动响应能力（等用户说话 → LLM 回复）。

**旧方案的核心问题：**

1. **纯随机触发** — 不感知用户状态，可能在用户正要开口时打断
2. **三套固定模板轮换** — 几轮就重复，没有真正的情境感知
3. **概率只依赖空闲时长** — 「越久不说话越可能搭话」过于粗暴
4. **只有一种表达粒度** — 任何搭话都走 LLM full generation，但很多场景非语言表达（歪头、触角动）更合适
5. **EventBus/ReactAgentEvent 已不存在** — 新架构下需要通过 MOSS Signal 机制触发

## Design Index

- 核心讨论见本文件 Key Decisions
- 实现文件：`src/moss_in_reachy_mini/state/waken.py`（WakenState 的 on_idle / 新增 signal handler）
- signal 协议定义：待定（`src/moss_in_reachy_mini/signals/` 或内联）
- MOSS Signal 参考：`ghoshell_moss.core.blueprint.mindflow.Signal`、`CommandUtil.send_signal()`

## Key Decisions

### 1. 分层递进交互模型（替代概率开关）

五层递进，层级越高表达越重、越需要 LLM 参与：

| 层级 | 表达方式 | 触发条件 | LLM | 延迟要求 |
|------|---------|---------|-----|---------|
| L0 静默陪伴 | 呼吸灯 + 眼神追踪 | 默认状态 | 否 | — |
| L1 非语言 | 歪头、触角轻动、好奇注视 | 检测到用户动作/抬头 | 否 | <500ms |
| L2 极简语音 | 语气词「嗯？」「咦？」 | L1 后用户有回应迹象 | 可选 | <1s |
| L3 轻互动 | 短句搭话 5-15 字 | 长时间无交互 + 用户没在忙 | 是（signal） | <5s |
| L4 完整对话 | 上下文相关的多轮 | 用户回应 L3 | 是（signal） | 正常 |

L1/L2 使用预设动作/语音库，不走 LLM。只有 L3+ 才发 signal 触发 LLM 思考。

**Why:** 绝大多数「主动表达」不需要完整语言能力。非语言表达更快、更省 token、更不容易突兀。

### 2. 事件驱动触发（替代随机概率）

不靠 `random.random() < threshold`，靠真实事件发 signal：

| Signal 名称 | 来源 | 触发层级 | 说明 |
|-------------|------|---------|------|
| `vision:person_appeared` | CameraWorker | L1→L3 | 画面中出现人 |
| `vision:person_left` | CameraWorker | L0 | 人离开，回归静默 |
| `vision:user_looking` | HeadTracker | L1→L2 | 用户在看向机器人 |
| `vision:user_waving` | CameraWorker | L3 | 用户在挥手 |
| `timer:idle_5min` | WakenState.on_idle | L2 | 5 分钟无交互 |
| `timer:idle_30min` | WakenState.on_idle | L3 | 30 分钟无交互 |
| `context:silence_after_talk` | conversation context | L2→L3 | 对话结束后 N 秒沉默 |
| `context:morning_greet` | 时间检测 | L3 | 当天首次看到人 |

**Why:** 事件有语义，信号优先级的仲裁由 MOSS Mindflow/Nucleus 统一管理，避免各模块各自随机。

### 3. Signal 发送机制

在 ChannelState 生命周期（`on_idle`）或 Command 中，通过 `CommandUtil.send_signal()` 发送：

```python
from ghoshell_moss.core.blueprint.mindflow import Signal, Priority
from ghoshell_moss.core.blueprint.channel_builder import CommandUtil

signal = Signal.new(
    "timer:idle_5min",
    Message.new().with_content("用户已经 5 分钟没有互动，可以做一个轻量的存在感表达。"),
    priority=Priority.INFO,
    description="waken idle 5min",
)
CommandUtil.send_signal(signal)
```

需要 IoC 容器中注册了 `Session` 合约。

**Why:** Signal 是新架构的标准感知通道，不同于旧的 EventBus 专有通道。所有感知源统一通过 Signal → Nucleus → Impulse → Attention 链路处理。

### 4. 非语言动作库（L1/L2）

预设动作列表，不走 LLM，由 WakenState 直接在 `on_idle` 中调度：

```python
_non_verbal_actions = [
    ("head_tilt", "歪头，表示好奇"),        # 1000ms
    ("antennas_sway", "触角左右轻摆"),      # 800ms
    ("look_around", "左右张望"),            # 1500ms
    ("micro_nod", "微微点头"),             # 500ms
]
```

通过 `asyncio.create_task` 并行执行，不阻塞 idle loop。

### 5. 层级状态机

不同于旧版的单层 waken 状态，在 waken 内部维护子状态：

```
waken
├── L0 (silent)     ← 默认
├── L1 (non_verbal) ← 看到人/听到动静
├── L2 (minimal)    ← 5min idle
└── L3 (active)     ← 30min idle / user waved
```

子状态影响 `on_idle` 的行为和家长 context messages 给 LLM 的提示。

## Implementation Notes

- WakenState 当前没有 `Session` 依赖。发 signal 需要 `CommandUtil.get_contract(Session)`，而 Session 需要 IoC 容器注册。确认 body app 的 container 是否已经注册 Session。
- L1/L2 预设动作需要考虑和 HeadTracker（眼神追踪）的协调——歪头时追踪可能要短暂挂起。
- 时间检测（morning_greet）不引入额外依赖，直接在 idle loop 中用 `datetime.now()` 判断。
- 如果需要处理信号来源的 camera frame 分析（person detection 等），需要先确认 CameraWorker 当前的能力边界。旧版 `_has_stranger` 的逻辑依赖 `face_recognizer.known_faces`，这部分可能在迁移中也有变化。

## Vision Module Analysis (2026-05-30)

当前视觉模块架构分为两层：

### 底层 Camera Pipeline

```
FrameHub (thread, 25fps) —— 唯一摄像头读取点，服务多个消费者
  └─ CameraWorker (thread, ~5fps) —— 人脸检测 + 追踪偏移 + 平滑插值
       └─ FaceRecognizer (InsightFace buffalo_l) —— 检测 + 识别 + 已知人脸库
```

| 文件 | 职责 |
|------|------|
| `camera/frame_hub.py` | 单一采集循环，`get_latest_frame()` 给多消费者 |
| `camera/camera_worker.py` | 人脸检测 + `look_at_image` 追踪偏移，线程安全帧存储 |
| `camera/face_recognizer.py` | InsightFace 封装，余弦相似度匹配，known_faces JSON 持久化 |
| `camera/model.py` | `Position`、`KnownFace`、`CameraFrame` 数据类 |
| `camera/drawer.py` | 人脸框 + 名字标注（PIL 中文渲染） |
| `camera/magic.py` | ONNX 优化：关内存池/模式优化降低 CPU 内存 |

### 上层 MOSS Channel 组件

| 文件 | 职责 |
|------|------|
| `components/vision.py` | MOSS Channel：`look`/`enroll`/`unenroll`/`rename` + context_messages |
| `components/head_tracker.py` | 异步头部追踪（50fps），SmoothFilter 平滑，track_lost 检测（10s） |
| `components/head.py` | idle mode 管理（hold/breathing/head_tracking），`on_idle()` 调度 |
| `state/waken.py` | 启动 head_tracker，300s 超时切 boring，`on_idle()` 跑 head 循环 |

### 现有能力 vs 主动交互所需

| 已有 | 缺失 |
|------|------|
| 人脸检测 + 识别 | 人物出现/消失状态机（presence detection） |
| 单目标头部追踪 | 注视方向检测（user_looking） |
| 追踪丢失检测 | 手势识别（user_waving） |
| 给 LLM 的视觉 context | Signal 发射桥接（CameraWorker 是同步线程） |
| 人脸录入/管理 | 对话时间线（silence_after_talk） |

### 实现关注点

1. **CameraWorker 线程 vs MOSS Signal**：CameraWorker 是同步线程，Signal 发送依赖 async/IoC 上下文。需要在 CameraWorker 中维护事件队列（presence_changed 等），由 WakenState.on_idle 消费并发送 Signal。
2. **L1 <500ms 延迟 vs 推理成本**：InsightFace 每帧推理有 CPU/GPU 开销，当前 idle 时已节流到 2s 间隔。L1 触发需要更灵敏的检测，需要在响应性和资源间平衡。
3. **HeadTracker suppress/resume 可复用**：L1 非语言动作（歪头等）期间可以 suppress track_lost，动作完 resume。
4. **Presence 状态机**建议加在 CameraWorker 内（线程安全），维护 `last_person_seen_time` / `presence_changed` 队列。

## Rejected Alternatives

- **直接移植旧版概率系统** — 与 MOSS Signal 架构不匹配，且设计本身有缺陷
- **完全由 LLM 决定何时主动说话** — 延迟不可控、token 消耗大、可能在静默时发起不必要的完整对话
- **全部用非语言表达，不主动说话** — 失去了主动语言交互的价值（问候、关心提醒等）
