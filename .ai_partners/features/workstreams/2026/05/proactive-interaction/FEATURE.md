---
title: Proactive Interaction
status: in-progress
priority: P1
created: 2026-05-26
updated: 2026-06-02
depends: [moss-upgrade, vision-optimization]
milestone:
description: >-
  在 MOSS ChannelState 架构下重新设计主动交互系统：分层级递进模型替代旧版随机概率搭话。
  视觉 Signal 桥接已实现 (person_appeared / person_left / user_waving)，待实机测试。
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

## Implementation: Vision Signals (2026-06-02) ✅

### 架构概览

```
FacePerceiver._loop (同步线程, ~8fps)
  │
  ├─ InsightFace 检测 + FaceRecognizer 识别
  │     │
  │     └─ PresenceDetector ──▶ person_appeared / person_left
  │         (仅跟踪认识的人, 3s 消失阈值消抖)
  │
  └─ WaveDetector (隔帧 ~4fps, MediaPipe HandLandmarker)
        │
        └─ user_waving (任何人挥手都检测, 5帧确认 + 30s冷却)
             │
             ▼
        Event Queue (deque + threading.Lock)
             │
    drain_events() 每 1s 轮询
             │
        WakenState._send_signal()
             │
        CommandUtil.send_signal() ──▶ MOSS Brain
```

### 新增文件

| 文件 | 职责 |
|------|------|
| `src/framework/vision/presence_detector.py` | 人物出现/消失状态机，线程安全。根据每帧识别结果追踪 seen/appeared，3s 消失阈值，同一人只触发一次 |
| `src/framework/vision/wave_detector.py` | MediaPipe HandLandmarker 挥手检测。懒加载 + 自动下载模型 `~/.cache/moss_in_reachy_mini/hand_landmarker.task`。wrist landmark x 坐标方向变化分析，5 帧确认，30s 冷却 |

### 修改文件

| 文件 | 改动 |
|------|------|
| `src/framework/vision/perceiver.py` | 集成 PresenceDetector + WaveDetector；添加 thread-safe event queue (`push_event`/`drain_events`)；`_loop` 中每帧调 presence，隔帧调 wave |
| `src/moss_in_reachy_mini/state/waken.py` | `on_idle` 每 1s 轮询 `drain_events()` → `_send_signal()` → `CommandUtil.send_signal()` |
| `pyproject.toml` | 添加 `mediapipe>=0.10.0` |

### 已实现的 Signal（3/8）

| Signal | 触发条件 | 向大脑传递的信息 | 状态 |
|--------|---------|-----------------|------|
| `vision:person_appeared` | 识别到已知人脸首次出现 | "你看到了 {name}，可以主动打招呼" | ✅ 已实现 |
| `vision:person_left` | 已知人脸消失 3s+ | "{name} 离开了你的视野" | ✅ 已实现 |
| `vision:user_waving` | 任意人手部挥手动作 | "有人在向你挥手打招呼" | ✅ 已实现 |
| `vision:user_looking` | — | — | ⏳ 待实现 |
| `timer:idle_5min` | — | — | ⏳ 待实现 |
| `timer:idle_30min` | — | — | ⏳ 待实现 |
| `context:silence_after_talk` | — | — | ⏳ 待实现 |
| `context:morning_greet` | — | — | ⏳ 待实现 |

### 关键决策

1. **MediaPipe Tasks API (0.10.x)** 替代旧 Solutions API。HandLandmarker 懒加载，模型首次运行时从 Google CDN 自动下载到 `~/.cache/moss_in_reachy_mini/`。5 帧确认 + 30s 冷却防止误触发。

2. **PresenceDetector 仅跟踪认识的人** (`is_recognized and name is not None`)。未识别的人不触发 `person_appeared`，避免陌生人反复触发。

3. **WaveDetector 独立于人脸识别**，直接消费原始 BGR 帧。任何人（包含陌生人）挥手都能触发 `user_waving`。

4. **线程通信**用 `deque + threading.Lock`，不用 `queue.Queue`。因为消费者是一次性 drain 全量事件（不需要阻塞等待），deque 更轻量。

5. **Signal 发送不在 FacePerceiver 线程内**（避免线程安全问题），而是由 WakenState.on_idle 在主 async loop 中轮询消费后发送。

### 测试

单元测试位于 `tests/vision/`，19 个用例全部通过：

| 模块 | 测试数 | 覆盖点 |
|------|--------|--------|
| PresenceDetector | 9 | appeared/left 触发、去重、多人、消失阈值、再次出现 |
| WaveDetector | 10 | _is_waving 算法、静止/漂移过滤、方向变化阈值、小抖动过滤、冷却、懒加载 |

WaveDetector 测试不依赖真实 HandLandmarker 模型（懒加载设计），直接测试纯算法逻辑。

## ⚠️ 待实机测试

以下项目需要人类工程师在真实 Reachy Mini 硬件上验证：

1. **MediaPipe HandLandmarker 模型下载**：首次运行时能否正常从 Google CDN 下载模型文件。网络受限环境需手动放置 `hand_landmarker.task` 到 `~/.cache/moss_in_reachy_mini/`。
2. **挥手检测灵敏度**：实际使用中 `direction_changes_min`(3)、`confirm_frames`(5)、`cooldown_s`(30) 参数是否需要调整。挥手速度、距离摄像头远近对检测率的影响。
3. **Signal 发送链路**：`CommandUtil.send_signal()` 在 WakenState.on_idle 上下文中是否能正常工作，大脑是否能正确接收并响应 `vision:user_waving` / `vision:person_appeared` / `vision:person_left`。
4. **Presence 延迟**：`disappear_threshold=3.0s` 的离开检测延迟是否合适，是否会因为短暂的遮挡误触发 `person_left`。
5. **CPU/GPU 负载**：FacePerceiver 线程增加 PresenceDetector（极轻量）和 WaveDetector（MediaPipe 隔帧推理）后的整体 CPU 占用。
6. **WaveDetector ROI**：当前仅检测画面上部 70% 区域 (`hand_roi_top=0.0, hand_roi_bottom=0.7`)，实际挥手位置是否在此区域内。

## Rejected Alternatives

- **直接移植旧版概率系统** — 与 MOSS Signal 架构不匹配，且设计本身有缺陷
- **完全由 LLM 决定何时主动说话** — 延迟不可控、token 消耗大、可能在静默时发起不必要的完整对话
- **全部用非语言表达，不主动说话** — 失去了主动语言交互的价值（问候、关心提醒等）
