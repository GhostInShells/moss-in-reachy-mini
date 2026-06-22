---
title: Proactive Interaction
status: in-progress
priority: P1
created: 2026-05-26
updated: 2026-06-04
depends: [moss-upgrade, vision-optimization]
milestone:
description: >-
  在 MOSS ChannelState 架构下重新设计主动交互系统：分层级递进模型替代旧版随机概率搭话。
  视觉 Signal 桥接已实现 (person_appeared / person_left / user_waving / person_not_found)，Motion Gate 已实现，待实机测试。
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
| `vision:person_appeared` | Perceiver | L1→L3 | 画面中出现人 |
| `vision:person_left` | Perceiver | L0 | 人离开，回归静默 |
| `vision:user_looking` | HeadTracker | L1→L2 | 用户在看向机器人 |
| `vision:user_waving` | Perceiver | L3 | 用户在挥手 |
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
- L1/L2 预设动作需要考虑和 HeadTracker（眼神追踪）的协调。`spatial-listening` 落地 AttentionArbiter 后，主动交互动作应迁移为低优先级 attention request，不再直接与当前说话者注视抢电机。
- 时间检测（morning_greet）不引入额外依赖，直接在 idle loop 中用 `datetime.now()` 判断。
- 信号来源的 camera frame 分析（person detection / wave detection）已通过 Perceiver PresenceDetector + WaveDetector 实现，事件经 Event Queue → WakenState.drain_events() → _send_signal() 桥接到 MOSS Signal。旧版 `_has_stranger` 逻辑已被 PresenceDetector 状态机替代。

## Implementation: Vision Signals (2026-06-02) ✅

### 架构概览

```
Perceiver._loop (同步线程, ~8fps)
  │
  ├─ InsightFace 检测 + FaceRecognizer 识别
  │     │
  │     ├─ FaceTracker ──▶ 空间追踪分配稳定 ID（已知→真名, 未知→visitor_N）
  │     │
  │     └─ PresenceDetector ──▶ person_appeared / person_left / person_not_found
  │         (跟踪所有人, is_known 标记认识/不认识, 3s 消失阈值 + 2s 连续确认 + 15s 寻找超时)
  │         │
  │         └─ motion gate: update_silent() 运动时只更新时间戳不产生事件
  │
  └─ WaveDetector (每帧, MediaPipe HandLandmarker)
        │
        └─ user_waving (挥手检测: 多手跟踪 + 四层管线, 3次方向变化 + 3s冷却)
             │
             ▼
        Event Queue (deque + threading.Lock)
             │
             │  WakenState lifecycle:
             │  ┌─ on_idle() 入口  → exit_motion()  [开启事件流]
             │  └─ CancelledError  → enter_motion() [命令中抑制]
             │  之后每 1s drain_events()
             │
    drain_events() → WakenState._send_signal()
             │
        CommandUtil.send_signal() ──▶ MOSS Brain
```

### 新增文件

| 文件 | 职责 |
|------|------|
| `src/framework/vision/presence_detector.py` | 人物出现/消失状态机，线程安全。根据每帧识别结果追踪 seen/appeared，3s 消失阈值 + 2s 连续出现确认，同一人只触发一次 |
| `src/framework/vision/wave_detector.py` | MediaPipe HandLandmarker 多手混合挥手检测。懒加载 + 自动下载模型。四层检测管线（空间位移 + 质心漂移 + 方向变化 + FFT 频谱确认），3次方向变化 + 3s 冷却 |

### 修改文件

| 文件 | 改动 |
|------|------|
| `src/framework/vision/perceiver.py` | 集成 PresenceDetector + WaveDetector；添加 thread-safe event queue (`push_event`/`drain_events`)；`_loop` 中每帧调 presence 和 wave；`reset_presence_state()` 提供运动门控入口 |
| `src/framework/vision/presence_detector.py` | `reset()` 方法 + `threading.Lock` 支持跨线程状态 seed |
| `src/moss_in_reachy_mini/state/waken.py` | `on_idle` 入口调 `reset_presence_state()` 清除运动期脏数据；每 1s 轮询 `drain_events()` → `_send_signal()` → `CommandUtil.send_signal()` |
| `pyproject.toml` | 添加 `mediapipe>=0.10.0` |

### 已实现的 Signal（4/4，支持已知/未知人区分）

| Signal | 触发条件 | 认识的人 | 不认识的人 | 状态 |
|--------|---------|---------|-----------|------|
| `vision:person_appeared` | 连续 2s 检测到人脸 | "你看到了 {name}，可以主动打招呼" | "有一个不认识的人出现在你面前" | ✅ |
| `vision:person_left` | 人脸消失 3s+ | 当前实现包含“可以转头寻找”的行动提示；后续由 `person-reacquisition` 改为纯事实 | "那个不认识的人离开了你的视野" | ✅ / 待迁移 |
| `vision:user_waving` | 任意人手部挥手动作 | "有人在向你挥手打招呼" | (同左) | ✅ |
| `vision:person_not_found` | person_left 后 15s 仍未出现 | 当前并未证明实际执行过搜索；后续废弃，由 `reacquisition_failed` 取代 | 同左 | Deprecated |

> **2026-06-05**：新增陌生人感知。Perceiver 中引入 `FaceTracker`（空间临近度跨帧匹配），给未识别的人脸分配 `visitor_N` 临时 ID。`PresenceEvent` 新增 `is_known` 字段，`_send_signal()` 按认识/不认识生成不同描述。陌生人仅被 PresenceDetector 感知（产生 appeared/left 事件），HeadTracker 不会主动追踪陌生人。

### 关键决策

1. **MediaPipe Tasks API (0.10.x)** 替代旧 Solutions API。HandLandmarker 懒加载，模型首次运行时从 Google CDN 自动下载到 `~/.cache/moss_in_reachy_mini/`。3 帧确认 + 30s 冷却，方向变化>=2 + 振幅>=0.05（死区 0.008）。振幅门槛过滤打字等小范围动作，死区过滤微小抖动。

2. **PresenceDetector 消抖参数**：`disappear_threshold=3.0s`（消失容忍），`appear_threshold=2.0s`（连续出现确认）。**2026-06-05 更新**：现跟踪所有人（认识+不认识），通过 `FaceTracker` 为陌生人分配 `visitor_N` 临时 ID，`PresenceEvent.is_known` 区分。出现确认要求连续检测到同一个人，中间任何一帧丢失即重置计时器。

3. **WaveDetector 多手混合检测（2026-06-03 重写）**：从 FFT 主导的单手检测重写为**多手独立跟踪 + 混合检测管线**。

   **多手跟踪**：每帧检测到的所有手按 (handedness + 空间邻近度) 匹配到已跟踪的 hand state。`max_match_distance=0.20`（归一化坐标），超过此距离的同侧手视为不同人的手，各自独立采样。丢失超过 `hand_lost_timeout=0.5s` 的 state 自动清理。支持画面中任意数量手独立跟踪。

   **四层检测管线**（每只手独立运行）：
   - Layer 1 — 空间位移：`min_displacement(0.03) < 位移 < max_displacement(0.45)`，过滤静止抖动和走路横穿
   - Layer 2 — 质心漂移：前后半窗质心偏移 `< max_centroid_drift(0.15)`，过滤手随身体平移（走路摆臂）
   - Layer 3 — 方向变化（主检测）：迟滞比较器（死区 0.01）计数方向翻转 >= `min_direction_changes(3)`，确认往复运动
   - Layer 4 — FFT 频谱确认（可选，`use_fft=True`）：1.5-5Hz 频段谱峰比 >= `min_spectral_ratio(3.0)`

   **关键参数**：`window_s=2.5`（采样窗口），`cooldown_s=3.0`（触发冷却），`min_direction_changes=3`，`direction_dead_zone=0.01`

   **场景覆盖**：
   | 场景 | 行为 |
   |------|------|
   | 单人单手挥手 | 1 个 state，正常检测 |
   | 单人双手交替 | 2 个 state（Left + Right），各自采样，挥手那只触发 |
   | 会展：远处 N 个路人 + 近处 1 人挥手 | 每人各占独立的 handedness+proximity state，近处人挥手触发 |
   | 会展：两人都用右手在相近位置 | 空间距离 > 0.20 → 各自独立 state，挥手那只触发 |
   | 走路摆臂 | 质心漂移超标 → Layer 2 拦截 |
   | 手静止 | 位移太小 → Layer 1 拦截 |

   **Debug 工具**：`src/framework/vision/tmp.py` 支持多手可视化，每只手独立颜色 + 轨迹 + 状态面板。按 `t` 切换 FFT，按 `r` 重置。|

4. **线程通信**用 `deque + threading.Lock`，不用 `queue.Queue`。因为消费者是一次性 drain 全量事件（不需要阻塞等待），deque 更轻量。

5. **Signal 发送不在 FacePerceiver 线程内**（避免线程安全问题），而是由 WakenState.on_idle 在主 async loop 中轮询消费后发送。

6. **运动门控（2026-06-04 重构）**：摄像头在机器人头部，执行命令（dance/head_move/emotion）时头部运动会导致 Perceiver 线程产生假 person_left / person_appeared 事件。初版用 `reset_presence_state()` 事后清队列 + 硬重置状态，但存在状态丢失问题。重构为 **motion gate**：命令执行前 `enter_motion()` 让 PresenceDetector 进入 silent 模式（只更新时间戳不产生事件），命令结束后 `exit_motion()` 恢复事件流。状态在运动期间持续追踪，运动结束后基于真实累计自然产生事件，该来的不会少，不该来的不会来。

### 测试

单元测试位于 `tests/vision/`，43 个用例全部通过：

| 模块 | 测试数 | 覆盖点 |
|------|--------|--------|
| PresenceDetector | 10 | appeared/left 触发、去重、多人、消失阈值、连续出现确认、再次出现 |
| WaveDetector | 33 | 方向变化计数（8）、空间约束（5）、混合管线（4）、多手跟踪（8）、冷却（2）、配置（4）、FFT（2） |

WaveDetector 测试不依赖真实 HandLandmarker 模型（懒加载设计），直接测试纯算法逻辑。多手跟踪测试覆盖：detection 提取、同侧邻近度匹配、距离过远无匹配、异侧不匹配、多手独立跟踪、丢失清理。

## Implementation: Perceiver Lifecycle (2026-06-03) ✅

将 Perceiver（InsightFace + PresenceDetector + WaveDetector）的生命周期与状态机绑定，仅在需要感知的状态下运行，减少不必要的系统开销。

### 生命周期

```
App init → Perceiver.start()
  └─ bootstrap → switch_state("waken")
       └─ WakenState.on_startup  → Perceiver.start() [幂等]
            └─ 300s idle → switch_state("boring")
                 └─ BoringState.on_startup → Perceiver.start() [幂等]
                      │   on_idle: 每秒 drain_events() 防队列堆积
                      └─ 30s idle → switch_state("asleep")
                           └─ AsleepState.on_startup → Perceiver.stop() ← 释放资源
```

如果将来增加 Asleep → Waken 的唤醒路径，`WakenState.on_startup()` 会自动重启感知器。

### 修改文件

| 文件 | 改动 |
|------|------|
| `src/moss_in_reachy_mini/state/waken.py` | `on_startup()` 添加 `self._perceiver.start()` 确保进入 Waken 时感知器运行中 |
| `src/moss_in_reachy_mini/state/boring.py` | 注入 `Perceiver` 依赖；`on_startup()` 调用 `start()`；`on_idle()` 中每秒 `drain_events()` 防止事件队列堆积 |
| `src/moss_in_reachy_mini/state/asleep.py` | 注入 `Perceiver` 依赖；`on_startup()` 调用 `stop()` 释放 InsightFace + MediaPipe 线程及 GPU 资源 |
| `.moss_ws/apps/body/reachy_mini/main.py` | `BoringState` 和 `AsleepState` 构造时传入 `face_perceiver` |

### 关键决策

- `Perceiver.start()` 本身幂等（检查 `self._thread is not None`），重复调用安全。
- BoringState 的 `drain_events()` 仅做队列清理，不发 Signal——Boring 是等待状态，主动搭话的 Signal 发送仍在 WakenState 中处理。
- `Perceiver.stop()` 会关闭 WaveDetector（释放 MediaPipe 资源）、关闭 FrameSource、join 后台线程。模型无需重新加载（下次 `start()` 时 `WaveDetector.ensure_loaded_async()` 会重新初始化）。

## Implementation: Motion Gate + Search Timeout (2026-06-04) ✅

用 motion gate 替代 `reset_presence_state()` 的硬重置方案，并新增 `person_not_found` 超时信号。

### 架构

```
Perceiver._loop (~8fps)
  │
  ├─ idle (exit_motion):  PresenceDetector.update()  → 正常产生事件
  └─ motion (enter_motion): PresenceDetector.update_silent() → 只更新时间戳

WakenState lifecycle:
  on_idle() 入口  → exit_motion()  [开启事件流]
  CancelledError  → enter_motion() [命令执行中，抑制事件]
```

与旧方案 `reset_presence_state()` 的关键区别：

| | reset_presence_state | motion gate |
|---|---|---|
| 事件 | 事后清队列 | 源头不产生 |
| 状态 | 硬重置为当前帧 | 运动期间持续追踪 |
| 运动结束后 | 从零开始，丢失历史 | 状态自然积累，该来的事件会来 |

### person_not_found 超时

`PresenceDetector` 在 `person_left` 触发后开始计时，`lost_timeout=15s` 后仍未重新出现则生成 `person_not_found` 事件。

链路：`person_left` (3s) → LLM 决定 `head_move` 转头找 → (命令中 enter_motion 抑制假事件) → 空闲后 exit_motion → 如果人没回来，15s 超时 → `person_not_found` signal → LLM 知道没找到。

> **2026-06-19 设计修正**：上述链路把时间超时误当作搜索结果，也未考虑当前任务和交互意图。后续由 `person-reacquisition` feature 替换：`person_left` 只保留事实语义，只有实际执行过有预算的搜索计划后才能产生 `reacquisition_failed`。

### 修改文件

| 文件 | 改动 |
|------|------|
| `src/framework/vision/presence_detector.py` | 新增 `update_silent()` 运动门控方法；新增 `_gone_since`/`_lost_reported`/`person_not_found` 超时追踪；`reset()` 不清除超时状态 |
| `src/framework/vision/perceiver.py` | 新增 `enter_motion()`/`exit_motion()` + `_motion` 门控；`_loop` 中用门控选择 `update()` vs `update_silent()`；移除 `reset_presence_state()` |
| `src/moss_in_reachy_mini/state/waken.py` | `on_idle()` 入口 `exit_motion()` 替代 `reset_presence_state()`；`CancelledError` 中 `enter_motion()`；新增 `person_not_found` signal 映射 |
| `src/moss_in_reachy_mini/state/boring.py` | `on_startup()` 添加 `exit_motion()` 确保门控打开 |

## Implementation: SafetyStopNucleus (2026-06-05) ✅

自定义感知核，在 MOSS Nucleus 层检测用户输入中的"停止"语义，将匹配到的 input signal 优先级提升为 CRITICAL，产生高优打断冲动，让机器人能响应"停下""别动"等紧急指令。

### 覆盖机制

系统默认在 `new_default_mindflow()` 中硬编码注册 `InputSignalNucleus(name="input_signal_nucleus")`。如果 `SafetyStopNucleus` 使用不同的 name，两个核会同时监听 `"input"` 信号，导致同一个 Signal 被两个核各自产生 Impulse，存在二次消费风险。

**解决**：`SafetyStopNucleusMeta.name()` 返回 `"input_signal_nucleus"`，与默认核同名。通过两层覆盖替换默认核：

1. **Manifest 层** — `MergedManifests` 合并全局和 mode manifest 时 `self._nuclei.update(manifest.nuclei())`，mode 的同名 NucleusMeta 覆盖全局的
2. **Mindflow 层** — `_wire_mindflow` 遍历 manifest nuclei 时 `mindflow.with_nucleus(nucleus, override=True)`，覆盖 `new_default_mindflow()` 中已注册的默认 `InputSignalNucleus`

同时 `SafetyStopNucleus` 继承 `InputSignalNucleus`，仅覆写 `_process_signal()` 添加停止检测后委托 `super()._process_signal()`，自动继承父类的线程安全锁、优先级过滤、impulse 重建等全部逻辑。

### 停止语义匹配

```
_STOP_PATTERNS = [
    r"停[下止]?",      # 停/停下/停止
    r"停.*来",          # 停下来
    r"站住",
    r"别动",
    r"stop|halt|freeze",
    r"紧急.*停",        # 紧急停/紧急停止
]
```

在 signal 的 messages 文本内容和 description 中匹配，命中后：
- `signal.priority` 从原优先级提升为 `Priority.CRITICAL`
- `signal.description` 添加 `[SAFETY_STOP]` 前缀，方便下游链路识别

### 修改文件

| 文件 | 改动 |
|------|------|
| `.moss_ws/src/MOSS/manifests/nuclei.py` | 新增 `SafetyStopNucleus(InputSignalNucleus)` + `SafetyStopNucleusMeta`；`name()` 返回 `"input_signal_nucleus"` 覆盖默认核；注册模块级 `safety_stop_nucleus_factory` 供 Matrix 扫描发现 |


## Implementation: Known/Unknown Person Tracking (2026-06-05) ✅

区分认识的人和陌生人的视觉感知，所有人（认识+不认识）都进入 PresenceDetector 产生事件，但 HeadTracker 仍只追踪认识的人。

### 数据流

```
Perceiver._loop
  │
  ├─ InsightFace 检测所有人脸
  ├─ Recognizer.match() → name or None
  │
  ├─ FaceTracker.update(detections) → {display_name: is_known}, [display_names], merges
  │   - 认识的: 名字精确匹配 → 用真名
  │   - 不认识的: 空间临近度匹配 → visitor_0, visitor_1, ...
  │   - 跨帧跟踪: max_match_distance=0.15, lost_timeout=1.0s
  │   - 合并: visitor 被识别 → merge 事件 → replace_id()
  │
  └─ PresenceDetector.update(all_ids, known_names)
       │
       └─ PresenceEvent(type, name, is_known=True/False)
            │
            └─ WakenState._send_signal() → 区分描述
```

### 修改文件

| 文件 | 改动 |
|------|------|
| `src/framework/vision/presence_detector.py` | `PresenceEvent` 加 `is_known: bool`；`update()`/`update_silent()` 加 `known_names` 参数；新增 `_is_known` dict + `_record_known()`/`_is_person_known()` + `replace_id()` |
| `src/framework/vision/perceiver.py` | 新增 `FaceTracker` 类（空间追踪）；`_loop` 中所有人脸经 FaceTracker → PresenceDetector，不再过滤陌生人；合并事件自动调 `replace_id()` |
| `src/moss_in_reachy_mini/state/waken.py` | `_send_signal()` 按 `is_known` 生成不同描述 |

### 关键决策

- **陌生人用空间追踪而非 embedding 聚类**：空间匹配简单可靠，不依赖 embedding 质量。丢失 1s 后自动清理。
- **`is_known` 存储在 PresenceDetector 而非 Perceiver**：Detector 是人物状态的唯一真相源，加一个 bool 维度很自然，且 `replace_id` 合并操作需要在 Detector 层做。
- **陌生人离开描述不加行动提示**：不认识的人离开不需要"转头找"，描述仅告知状态变化。
- **HeadTracker 不受影响**：仍只对 `start_tracking_face(name)` 传入的已注册名字生效，陌生人仅被感知不被追踪。

## ⚠️ 实机测试问题追踪

### 2026-06-02: 首次实机测试

使用 `moss apps test body/reachy_mini` 进行测试。

**现象：**
- Perceiver 线程正常启动 + 运行（`[Perceiver] loop started, fps=8.0`、`[Perceiver] first frame: ...`、每 50 帧 heartbeat 正常输出）
- PresenceDetector 正常（`[Perceiver] event: person_appeared ...` 有输出）
- **WaveDetector 完全无输出** —— 无 model downloading、无 HandLandmarker loaded、无 detect 心跳、无 waving 检测

**已排除的原因：**
1. ~~Perceiver.start() 未调用~~ — 已修复（`main.py` 添加 `face_perceiver.start()`）
2. ~~WaveDetector.detect() 是否需要单独启动~~ — 不需要。detect() 内部懒加载 `_ensure_loaded()`，首次调用自动下载模型 + 初始化 HandLandmarker

**待排查：**
1. `_version % 2 == 0` 分支是否被进入 → 已添加 `print("[Perceiver] calling wave_detector.detect()")` 诊断
2. `WaveDetector.detect()` 内部是否抛出异常 → 已添加 try/except + print 包裹
3. 如果分支进入了但 detect() 无输出，可能是 `_ensure_loaded()` 中 MediaPipe 模型下载或初始化失败，异常被旧的外层 `except Exception` 吞掉（当时只有 logger.exception，logger 在 moss apps test 中无输出）

**Logger 问题：**
- `moss apps test body/reachy_mini` 中所有 `logger.*` 输出均不可见，根因未定位（委托其他分身排查）
- 临时方案：关键路径添加 `print()` 诊断

### 2026-06-02: 参数调优后第二轮实机测试

**现象：**
- WaveDetector 模型加载 + 检测心跳正常（`[WaveDetector] detect #30, hand_found=...` 有输出）
- 手部检测本身正常（`hand_found=True` 有输出）
- **挥手检测率极低** —— 大部分挥手动作未被识别为 waving，`waving_counter` 很难积累到 `confirm_frames`

**根因与解决（2026-06-03）：**
- 旧版 FFT 主导方案对非正弦挥手信号不敏感，且单手锁定的 tracking 策略在多人场景下无效
- 重写为**多手独立跟踪 + 四层混合检测管线**（方向变化为主 + 空间约束 + 可选 FFT），彻底解决上述问题
- 通过 `tmp.py` debug 工具实机验证，单人和多人场景检测率显著提升

~~**已尝试的调整：**~~
~~- `confirm_frames`: 5 → 3~~
~~- `direction_changes_min`: 3 → 2~~
~~- `_wrist_history` maxlen: 15 → 20~~
~~- 死区: 0.004 → 0.008~~
~~- 新增振幅门槛: `max - min >= 0.05`~~
~~- `hand_roi_bottom`: 0.7 → 1.0~~

~~**待进一步排查：**~~
~~1-4 项已被新算法解决。

### 待实机测试（长期）

1. **MediaPipe HandLandmarker 模型下载**：首次运行时能否正常从 Google CDN 下载模型文件。网络受限环境需手动放置 `hand_landmarker.task` 到 `~/.cache/moss_in_reachy_mini/`。
2. **挥手检测灵敏度**：`direction_changes_min=2`、`confirm_frames=3`、振幅门槛 0.05、死区 0.008 是否合适。挥手速度、距离对检测率的影响，以及打字等小动作是否还会误触发。
3. **Signal 发送链路**：`CommandUtil.send_signal()` 在 WakenState.on_idle 上下文中是否能正常工作，大脑是否能正确接收并响应 `vision:user_waving` / `vision:person_appeared` / `vision:person_left` / `vision:person_not_found`。
4. **Motion Gate 门控**：`enter_motion()`/`exit_motion()` 是否正确覆盖所有命令执行路径；命令执行期间 silent 模式是否有效抑制假事件；命令结束后事件流是否正常恢复。
5. **Presence 消抖参数**：`disappear_threshold=3.0s` + `appear_threshold=2.0s` + `lost_timeout=15.0s` 是否合适，头部运动导致的短暂丢失是否还会误触发。
6. **CPU/GPU 负载**：Perceiver 线程增加 PresenceDetector（极轻量）和 WaveDetector（MediaPipe 隔帧推理）后的整体 CPU 占用。

## Infrastructure: Audio Mixer Fixes (2026-06-04)

实机测试发现的音频静音/杂音问题，根因在 `AudioMixer` 的多进程架构和 GStreamer pipeline 配置。

### 问题链

1. **多进程双 mixer 实例**：MOSS host 进程和 app 进程各自加载 mode providers，`AudioMixerProvider` 在每个进程创建独立实例。main cell mixer 连着 GStreamer 硬件但无音源，app cell mixer 有音源但通过 SDK proxy 跨进程推硬件，两条 loop 线程互相干扰。

2. **TOCTOU 竞态**：`start()` 的无锁 `is_alive()` 检查可被并发 `push()` 绕过，创建多条 `_loop` 线程。

3. **SDK `set_max_output_buffers` 设 `leaky-type=2`**：GStreamer appsrc 队列满时丢弃旧 buffer，player 快速推 TTS 音频时未播放的数据被丢弃，导致断断续续杂音。

### 修改文件

| 文件 | 改动 |
|------|------|
| `src/moss_in_reachy_mini/audio/player.py` | 解耦 mixer 依赖：`_audio_stream_write` 改为 `self.mini.media.push_audio_sample(data)` 直推硬件，`_audio_stream_start` 调 `start_playing()` 初始化 pipeline；provider 不再 `force_fetch(AudioMixer)` |
| `src/moss_in_reachy_mini/audio/mixer.py` | `start()` 加 double-check locking 防多线程竞态；`_ensure_output_open()` 移除 `set_max_output_buffers` 调用（SDK 方法硬编码 `leaky-type=2` 导致丢 buffer） |

### 架构

```
app cell                                    main cell
────────                                    ────────
TTS → player.add() → worker                body app: mixer (music/file only)
         │                                      │
         ▼                                      ▼
  self.mini.media.push_audio_sample() ──(SDK proxy)──▶ GStreamer pipeline
```

Player 在 app cell 通过 SDK proxy 直推硬件，mixer 仅在 main cell 处理音乐播放，两者不冲突。GStreamer appsrc 恢复默认配置（无 leaky-type，队列满时阻塞而非丢弃）。

### 关键决策

- **Player 直推硬件而非走 mixer**：app cell 中 `self.mini` 是 SDK 代理，`push_audio_sample()` 自动跨进程到达 main cell 的 GStreamer。绕开 mixer 避免了跨进程双 loop 竞态。
- **保留 mixer 用于音乐/音效**：body app (main cell) 中 mixer 仍处理 `ReachyMiniAudioFilePlayer` 的音乐播放，TTS 和音乐不会同时活跃，不冲突。
- **移除 `leaky-type=2` 而非增加 buffer**：增加 buffer 只是延缓问题，低延迟场景（实时对话）中丢音频不可接受。阻塞模式（默认）让生产者等待消费者，保证完整性。

## Rejected Alternatives

- **直接移植旧版概率系统** — 与 MOSS Signal 架构不匹配，且设计本身有缺陷
- **完全由 LLM 决定何时主动说话** — 延迟不可控、token 消耗大、可能在静默时发起不必要的完整对话
- **全部用非语言表达，不主动说话** — 失去了主动语言交互的价值（问候、关心提醒等）
- **Audio mixer 的 `leaky-type=2` 仅增大 `max_output_buffers`** — 只是延缓队列满的时间，无法根除丢音频问题。语音交互要求完整性优于低延迟
