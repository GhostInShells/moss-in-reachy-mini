---
created: 2026-05-24
depends: []
description: 用 MOSS ghost runtime + TUI 替换 AgentHub，躯体/直播源拆为 app，memory 用 scope 隔离
milestone: null
priority: P1
status: in-progress
status_note: '2026-05-31: 合并 face-recognition-track 修复记录（人脸识别持久化/平滑滤波/死代码/ImageCache/锁一致性），删除该 feature。2026-05-28: 硬件 RGB 灯带实测 + 硬件端到端验证完成；删除 body/reachy_mini app 依赖独立管理 TODO。2026-05-27: ReachyMiniStreamPlayer 恢复并集成到 TTS 链路——从 8a44432^ 恢复 player.py，迁移 import 到 moss contracts，修复 resample 顺序 bug（int16→resample→float32 而非 int16→float32→resample.astype(int16) 导致静音），写 ReachyMiniStreamPlayerProvider 替换 providers.py 中 PyAudioPlayerProvider，TTS 音频通过 AudioMixer→mini.media.push_audio_sample() 输出到 Reachy Mini 硬件扬声器；沿途修复 mic_hub.py（删 MicHubProvider 死代码）和 recorder_worker.py（FileStorage→Storage，补 Provider import）。2026-05-28: play_music 编排 prompt 重构——CommandTaskResult(observe=True, messages=[...]) → CommandUtil.observe(str)；choreography prompt 去掉冗余 dance/emoji 动作表（LLM 从 MOSS 工具定义获取），去掉 CTML 时代指令；移除 AVAILABLE_MOVES import。2026-05-27: Music 从 main 迁移完成（components/music.py 去 EventBus/IoC/CtmlRepo，命令注册在 WakenState，保留 rich/auto/loop 三种模式，auto/loop 通过 background task 直接调 body.dance()，主动通知暂不做留 TODO）。2026-05-26: WakenState.own_commands() 缓存到 self._own_commands 避免每次调用重建 PyCommand 对象；确认其余状态无此问题。2026-05-26: VolcWebsearchChannel/AgentTaskChannel 重构为 memory_chan 标准模式（new_channel + 装饰器 + Provider，不再继承 PyChannel）；channels.py 改为直接 import 模块级 channel 对象（零构造函数调用）；providers.py 注册 VolcWebsearchProvider/AgentTaskProvider；命令 docstring 补全。2026-05-26: Sound/Vision 组件 Storage 从 ghoshell_common 迁移到 ghoshell_moss（移除 dir() 调用，替换为 Path.iterdir()；Storage/LoggerItf/Workspace 全部从 ghoshell_moss.contracts 导入，不再依赖 ghoshell_common）；Sound logger 改为外部注入。2026-05-26: bootstrap() 中 execute_command("switch_state") → 直接 runtime.switch_state()（execute_command 走命令解析链路要求 runtime running，bootstrap 在 on_startup 内执行，runtime 尚未标记 running）；移除 TeachingState；Sound/Vision 改为必选参数。2026-05-26: Python 3.10 降级 + 依赖清理，Sound/Vision 子 channel 集成到 body app，状态系统重构（日志/超时模式/直接依赖），ListenerConfig → ConfigType。2026-05-25: 命令返回值阻塞已修复（新版 MOSS wheel 集成）。channels.py 重构为 new_main_channel() + import_channels() 模式。2026-05-24: AgentHook → MOSS ChannelState 完成。'
title: Moss Upgrade
updated: '2026-05-31'
---

## 2026-05-27 新增任务

1. **Vision 打通到新架构**：Vision 组件已去 EventBus/IoC，需作为子 channel 集成到 body app，参照 Sound 模式。
2. **找回 ReachyMiniStreamPlayer 并集成** ✅（2026-05-27 完成）：`audio/player.py` 从 `8a44432^` 恢复，import 迁移到 moss contracts，修复 resample 静音 bug，写 `ReachyMiniStreamPlayerProvider` 替换 `PyAudioPlayerProvider`，TTS 音频直接输出到 Reachy Mini 硬件扬声器。
3. **Music 从 main 迁移** ✅：`components/music.py` 从 main 分支迁移到新架构。去 EventBus/IoC/CtmlRepo/CTML，命令注册在 WakenState（`play_music`/`search_music`/`pause_music`/`resume_music`/`stop_music`），编排 prompt 通过 `CommandUtil.observe(str)` 返回给 LLM（2026-05-28 从 `CommandTaskResult(observe=True, messages=[...])` 重构）。保留 rich/auto/loop 三种模式，auto/loop 通过 background task 直接调 `body.dance()` 触发跳舞。`context_messages` 被动提供播放状态。choreography prompt 已精简，去掉冗余动作表，LLM 从 MOSS 工具定义获取可用动作。2026-05-28: choreography prompt 增强——补充动作语义说明（dance/emotion/head_move+antennas_move 三类动作的身体语言意图和用法）、段落策略（按比例估算前奏/主歌/副歌/bridge/尾奏边界，各段推荐动作组合）、RGB 灯光模式指南（按段落推荐 bpm_flash mode）、6 条编排原则（自由组合、情绪对比、不重复等）。去掉原 prompt 中的 CTML 标签语法、jetarm/xgo（未实现）、sleep（无对应命令）。

**TODO - 打断机制**：歌曲结束、切歌等异步事件目前无法主动通知 LLM（context_messages 是被动的）。需调研 MOSS Signal/Mindflow 体系，实现歌曲结束 → Signal → ghost → LLM 评价/续播的打断链路。当前做法：歌曲结束后状态更新到 context_messages，LLM 在下一轮对话时被动感知。

---

# Moss Upgrade

## 背景

项目从旧版 ghoshell_moss 升级到 v0.1.0-beta。新版提供 ghost runtime（自描述 Agent 运行时，内置 session/TUI）、mode（运行时场景切换）、app（独立进程外设）三层体系。

当前入口：
- `framework/main.py`：新版极简验证，`Host()` 启动但依赖手动注册，未入 mode
- `moss_in_reachy_mini/main.py`：老版完整机器人，旧胶水代码

## 三层架构

```
env manifests（共享基础设施，MOSS.manifests.*）
├── zenoh, session, logger, tts, audio_player   ← infrastructure
├── StorageMemory（文件存储，session_scope 隔离） ← 所有 mode 共享
├── websearch_chan (VolcWebsearchService + Provider) ← 可复用
├── agent_task_chan (AgentTaskService + Provider)    ← 可复用
└── AppStoreChannel

apps（独立进程外设，apps/）
├── body/reachy-mini     ← 躯体 channel 树（states/components/sound/music）
├── live/douyin          ← 抖音直播
└── framework/memory      ← 现有

mode（运行场景，MOSS.modes.*）
├── experiment: framework/*                       纯软件，无躯体
├── default:    framework/*, body/reachy-mini     桌面陪伴
└── live_douyin:    framework/*, body/reachy-mini, live/douyin
```

## 目标

### 1. Ghost Runtime 替换 AgentHub 体系 🟢

用 MOSS ghost runtime 替换当前 `MainAgent`/`DecisionAgent`/`AgentHub`/`EventBus` 整套自建体系。

**替换对照：**

| 旧 | → 新 |
|----|------|
| `MainAgent.new()` / `DecisionAgent.new()` | ghost 定义 + `host.run_ghost()` |
| `AgentHub` / `EventBus` | ghost runtime 内置事件 |
| `StorageSession`（会话记录） | MOSS Conversation（Moment/Reaction/ModelContext）+ 轮次裁剪 |
| `shell.main_channel.import_channels(...)` | ghost 声明依赖，自动注入 |
| `common_dependencies()` 手动注册 | mode providers 自动发现 |

**思路：** 不改核心业务逻辑（state、component 内部实现），只替换外层胶水代码。先 framework/experiment 模式跑通，再 extend 到 reachy mini。

**进度（2026-05-24）：**
- [x] Lynn ghost 定义（`ghosts/lynn.py` AtomMeta, name="lynn"）
- [x] Soul 人格文件（`souls/lynn.md`，基于 persona_最终）
- [x] TUI 启动验证（`moss-run-ghost lynn --mode experiment` 成功启动）
- [x] Memory channel（`new_channel("memory")` + `SimpleMemory` + `SimpleMemoryProvider`，装饰器注册 `refresh`/`instruction`，`session_scope` 隔离存储路径）
- [x] Websearch channel（`new_channel("websearch")` + `VolcWebsearchService` + `VolcWebsearchProvider`，API key 从 env 注入，命令通过装饰器注册）
- [x] Agent task channel（`new_channel("agent_task")` + `AgentTaskService` + `AgentTaskProvider`，去 EventBus/PyChannel 继承，命令/生命周期通过装饰器注册）
- [x] `Inject` descriptor（`framework/inject.py`，统一两阶段注入，消除 `= None`）
- [x] experiment mode instructions / SystemPrompter 规则（`.moss_ws/MOSS.md` 正文作为 project prompt 注入；memory rules 已接入）
- [x] MOSS Conversation 验证（Moment/Reaction/ModelContext + compact）
- [x] 删除 `framework/main.py`
- [x] 删除 `DecisionAgent` / `AgentHub` / `EventBus` / IoC Provider 体系
- [x] `framework/listener/` 清理：只保留新异步代码（async_concepts, async_listener_service, async_states, async_pyaudio_input, async_volcengine_bm），删除 chat/ states/ callbacks/ lisenter_impl/ volcengine_bm/ concepts/trace.py
- [x] `moss_in_reachy_mini/main.py`（旧入口）、scripts/、.workspace/ 删除
- [x] `moss_in_reachy_mini/components/vision.py, music.py`、`state/chess.py, live.py`、`utils.py`、`audio/mic_hub.py`（Provider 已清理）删除
- [x] `moss_in_reachy_mini/camera/` Provider 清理（CameraWorkerProvider, FrameHubProvider），face_recognizer 去 IoC 容器
- [x] `moss_in_reachy_mini/components/sound.py`、`audio/mixer.py, player.py, file_player.py` 删除（未被新 MOSS 引用）
- [x] `moss_in_reachy_mini/video/` Provider 清理（VideoRecorderWorkerProvider），导入切换到 MOSS
- [x] 旧测试（tests/framework/）、旧示例（examples/）、旧文档（main_prompt.md, music_and_dance.md）删除
- [x] **AgentHook → MOSS ChannelState**（`state/abcd.py` → `BaseReachyState(ChannelState)`；各状态实现 `own_commands()` 分组命令；`MossInReachyMini` 集中 idle 分发 + 自动切换；删除 `framework/agent/`、`framework/abcd/`；上行事件走 `set_signal_callback` → `matrix.session.add_input_signal`）
- [x] ~~`moss_in_reachy_mini/components/music.py`~~（2026-05-27 已迁移，去 EventBus/IoC/CtmlRepo，命令入 WakenState）
- [ ] `moss_in_reachy_mini/components/vision.py`、`state/chess.py, live.py` 后续处理（仍引用 EventBus，未被新 body app 导入）

**决策变更：** Websearch / Agent task 不拆 app，直接放 manifest channels。原因：纯工具无硬件依赖，不需要独立进程生命周期。拆 app 的收益在硬件外设（躯体、直播源）上更大。

**架构变更（2026-05-26）：** Websearch / Agent task 从 `PyChannel` 子类重构为 `memory_chan` 标准模式——`new_channel()` + 装饰器注册命令/生命周期钩子 + `Provider` 注入依赖 + `CommandUtil.get_contract()` 获取服务实例。channel 对象为模块级变量，`channels.py` 直接 import 无需构造函数调用。`AgentTaskService` 不再内部创建 `VolcWebsearchChannel`，改为通过容器注入 `VolcWebsearchService`。

### 2. Memory 放 env manifest，session_scope 隔离 🟢

`StorageMemory` 注册在 env manifests，所有 mode 共享同一个 Provider 声明。但路径动态绑定 `session_scope`，运行时切换。

```
.moss_ws/runtime/memory/
├── default/     --scope default
├── test/        --scope test
└── live/        --scope live
```

```bash
moss-run-ghost <ghost> --mode default --scope test   # 同一 mode，不同记忆
```

**为什么放 env 不放 mode：** 所有 mode 都需要 memory，只是数据不同。Provider 共享，数据通过 scope 隔离。保留了旧项目中切换 memory 文件夹的能力。

### 3. 躯体/外设拆为 App 🟡

`MossInReachyMini` 整个类 → `body/reachy-mini` app；RGB 灯带 → `body/rgb` app。通过 `matrix.provide_channel()` 挂上 Matrix。ghost 不 import 硬件代码，只消费 channel。

- 没有躯体 app 的 mode（experiment），ghost 照样跑
- `REACHY_MINI_MODE` env var 的 if/else 全部消失，变成 mode 选择
- 加新躯体平台/外设 = 加一个 app 目录 + 一个 mode，ghost 零改动

**RGB 灯带（body/rgb）🟢：**
- [x] `moss apps init body/rgb` 创建 app
- [x] `main.py`：`new_channel` + `matrix.provide_channel`，7 个命令（set_led/set_all/fill_color/clear/rainbow/breath/bpm_flash），14 种 BPM 模式
- [x] 无串口不注册命令，仅 context_message 告知 LLM"RGB 不可用"
- [x] **TODO: 硬件 RGB 灯带实测**（需人工接 USB 串口灯带验证）

**Reachy Mini 躯体（body/reachy-mini）🟡：** 代码就位，待硬件验证。
- [x] `moss apps init body/reachy_mini` 创建 app
- [x] **去 IoC/EventBus**：`MossInReachyMini` 直接构造，`register_states()` 延迟注册打破循环依赖（states 需要 moss.switch_state 回调）
- [x] **状态重构**：WakenState/BoringState/TeachingState/EnrollingState 全部移除 EventBus，替换为直接回调（`switch_state`/`emotion`/`head_reset`/`stop_tracking`/`start_tracking`）
- [x] **组件清理**：Body（直接接收 emotions dict）、Head、Antennas、HeadTracker 均移除 IoC Provider
- [x] **Channel 契约**：`reachy_mini` channel 提供 dance/emotion/head_move/head_reset/start_tracking_face/stop_tracking_face/antennas_move/antennas_reset/switch_state + context_messages + idle + lifecycle
- [x] `moss apps list` 发现 app
- [x] **Sound + Vision 子 channel**（2026-05-26）：AudioMixer + ReachyMiniAudioFilePlayer 音频管线，Sound/Vision 作为独立子 channel（import_channels），不与动作轨冲突
    - **Storage 迁移**（2026-05-26）：Sound/Vision 的 `Storage`/`LoggerItf`/`Workspace` 全部从 `ghoshell_moss.contracts` 导入，移除对 `ghoshell_common.contracts` 的直接依赖。关键差异：moss `Storage` 无 `dir()` 方法，替换为 `Path(storage.abspath()).iterdir()`。Sound logger 改为构造函数注入（`logger: LoggerItf = None`），与 Vision 对齐。Vision 移除未使用的 `Workspace`/`FileStorage` import 和 `io` import。
- [x] **状态系统改进**（2026-05-26）：WakenState 超时轮询改为 1s 间隔检查 + `execute_command("switch_state")` 模式；BoringState 增加全链路日志；TeachingState 直接接收 Head 对象替代回调闭包；AsleepState/EnrollingState 增加 logger 注入；Head breathing 模式改为持续循环
- [x] **依赖清理**（2026-05-26）：Python 3.12 → 3.10，移除未使用依赖（newsapi-python/trafilatura/reflex/pydantic-settings），onnxruntime 降级 1.26.0 → 1.15.0，添加 gstreamer
- [x] **ListenerConfig → ConfigType**（2026-05-26）：从 YamlConfig 迁移到 MOSS ConfigType + conf_name() 模式
- [x] **Scripts 工具集**：assess_live_users / ctml_sound_player_demo / ctml_video_recorder_demo / extract_choreography / play_sound_cli / train_face / video_record / pydantic_deep
- [x] **人脸识别修复（2026-05-26，commit 7792612）**：MOSS 升级导致的人脸识别模块退化修复——恢复 `known_faces_storage` 注入（重启后人脸库不再丢失）、SmoothFilter 从每帧重建改为 `__init__` 实例属性（修复追踪抖动）、删除 `_recognize_with_img` 中死代码、主检测循环加入 ImageCache 清理（防内存增长）、`target_track_name` 锁读取一致化。后续视觉架构重构由 `vision-optimization` feature 承接。
- [x] **start_enrolling 修复 + 语音引导（2026-05-27，commits bd2e564, 0a248fe）**：MOSS 升级时遗漏的 `start_enrolling` 命令已恢复；`execute_command("switch_state")` 死锁已修复（改为直接调用 `runtime.switch_state()`）；EnrollingState 接入 VolcengineTTS → ReachyMiniStreamPlayer → AudioMixer 完整语音引导链路。
- [ ] **暂留**：主动交互 prompt、陌生人检测通知 → 后续走 Signal 推 ghost。music 歌曲结束通知同上（TODO: 打断机制）
- [x] **TODO: 硬件端到端验证**（需 Reachy Mini 实机）
- [ ] **TODO: Vision 打通到新架构**（`Vision` 类已去 EventBus/IoC，import 已切到 `ghoshell_moss.contracts`。需作为子 channel 集成到 body app，参照 Sound 子 channel 模式：`new_channel("vision")` + `VisionProvider` + 装饰器注册命令（take_photo/list_photos/recognize_face 等），Storage 从 moss contracts 注入，`CameraWorker` + `face_recognizer` 通过 Provider 注入）
- [x] **TODO: 从 main 分支找回 ReachyMiniStreamPlayer 并集成**（`src/moss_in_reachy_mini/audio/player.py` 在 commit `8a44432` 被删除。从 `8a44432^` 恢复，迁移 `ghoshell_common.contracts.LoggerItf` → `ghoshell_moss.contracts.LoggerItf`，写 `ReachyMiniStreamPlayerProvider` 替换 `providers.py` 中的 `PyAudioPlayerProvider`，TTS 音频通过 `AudioMixer("tts")` → `mini.media.push_audio_sample()` 直接输出到 Reachy Mini 硬件扬声器。修复 resample 顺序 bug：原 int16→float32→resample().astype(int16) 导致 float32 值被截断为 0 静音，改为 int16→resample()→float32。沿途修复 mic_hub.py（删 MicHubProvider 死代码）和 recorder_worker.py（FileStorage→Storage，补 Provider import）。）

**⚠️ 设计讨论：状态体系冲突**

`body/reachy-mini` 的状态机（`WakenState`/`BoringState`/`AsleepState` 等）已从 `BaseAgentHook` 迁移到 MOSS `ChannelState`，管理**硬件层**行为（电机启停、idle move、人脸追踪）。MOSS ghost runtime 自带 attention/nuclei/impulse 状态体系，管理**认知层**注意力和思维流转。

两者的关系：
- LLM 驱动状态切换（用户说"睡觉" → `switch_state("asleep")`）走 MOSS `with_state()` 自动命令
- 时间驱动自动切换（Waken →5min→ Boring →30s→ Asleep）走各 `ChannelState.on_idle()` + `ChannelCtx.runtime().switch_state()`，初始状态由 `bootstrap()` 自动切 waken
- 上行事件（状态切换通知等）通过 `set_signal_callback` → `matrix.session.add_input_signal` 推 ghost
- MOSS nuclei 的 `impulse → challenge attention` 链路可能是更自然的认知驱动切换替代方案

**后续方向：** 考虑将躯体状态接入 MOSS nuclei 体系，用 impulse 驱动状态切换。

**🔧 已解决：三个 hack 点（2026-05-24）**

初始实现用 monkey-patch `channel.bootstrap` 捕获 runtime、读私有属性 `_runtime._current_state_name`、集中式 idle handler 手动分发。已全部替换为 MOSS 标准 `ChannelCtx.runtime()` 模式。

**最终架构：**

每个 state 在自己的 `on_idle()` 里直接调用 `ChannelCtx.runtime().switch_state()` 做超时自动切换。`MossInReachyMini` 是纯 channel 组装器（创建 PyChannel → with_state() → bootstrap() 自动切 waken → 返回）。`ChannelCtx.runtime()` 是 MOSS 官方 API，`AppStoreChannelState.start()` 中已有示范用法。

**关键实现点：**
1. Monkey-patch `channel.bootstrap`、`_runtime` 捕获、集中式 `_handle_idle` → 全部删除
2. `_idle_waken`/`_idle_boring` 等逻辑 → 移回各自 `ChannelState.on_idle()` 中，直接使用 `ChannelCtx.runtime().switch_state()`
3. `MossInReachyMini` → 恢复为简单组装器，无私有状态
4. `_ReachySubstate` ABC → 删除，`BaseReachyState` 直接继承 `ChannelState`
5. **初始状态**：`bootstrap()` 内调用 `ChannelCtx.runtime().switch_state("waken")` 自动初始化，ChannelCtx 在 `_start_and_close_ctx` 中已设置，可安全使用

**🔧 2026-05-26 修复：bootstrap() 中 execute_command("switch_state") → 直接 runtime.switch_state()**

`execute_command` 走的是命令解析链路（`ChannelTree.get_command()`），要求 runtime 和 tree 都处于 running 状态。但 `bootstrap()` 作为 `startup` 回调运行在 `StateChannelRuntime.on_startup()` 内部，此时 `_started` 未 set、tree 未 start。框架自身在 `on_startup()` 末尾切换默认状态时也是直接调 `self.switch_state('')`。

**解决方法**：`isinstance(runtime, StateChannelRuntime)` + `await runtime.switch_state("waken")`，绕过命令系统，与框架内部做法一致。

`on_idle` 中的 `switch_state` 调用不受影响——`on_idle` 在 runtime fully started 之后触发，`execute_command` 正常工作。

### 4. 直播源拆为 App，统一 Channel 契约 🟡

每个直播平台一个 app（`live/douyin`、`live/bilibili`），提供相同契约的 channel（弹幕、礼物、直播间状态）。ghost 不感知底层平台。

**Douyin（live/douyin）🟡：**
- [x] `DouyinLive` 去 EventBus：`__init__` 接收 `on_event` async callback，`_run_realtime_processing()` 通过回调推送
- [x] 删除 `DouyinLiveChannel`、`DouyinLiveProvider`、`as_channel()`（旧 IoC/EventBus 胶水）
- [x] `DouyinLiveConfig` 迁移到 `ConfigType` + `conf_name()`（替代 `YamlConfig.relative_path`）
- [x] 创建 `.moss_ws/apps/live/douyin/`（`APP.md` + `main.py`）
- [x] MOSS app 事件通路：`on_event` 回调 → `matrix.session.add_input_signal(priority=99 for gifts)` → ghost
- [x] Channel context_messages 提供直播间状态快照
- [x] `live_id` 为空时优雅降级（channel 正常提供但不连接 WebSocket）
- [ ] **人工端到端验证**：在抖音开播环境下，启动 `moss-run-ghost lynn --mode experiment`，确认：
  - douyin_live channel 被发现并注入 ghost
  - WebSocket 连接成功，收到弹幕/礼物/进入/关注事件
  - 事件以 input signal 形式推给 ghost，ghost 能正常响应（感谢礼物、回应弹幕等）
  - 礼物事件 priority=99，弹幕事件正常优先级
  - 用户历史正确持久化到 `runtime/douyin_live/`
  - `moss apps test live/douyin` 能独立启动和停止

**切换方式：**

```bash
moss-run-ghost lynn --mode live_douyin    # 抖音
```

新增直播平台 = 一个 app 目录 + 一个 mode 声明，ghost 零改动。

### 5. 可复用 Provider 放 env，专属放 mode 🟢

- **env manifests**：`SimpleMemoryProvider`、`VolcWebsearchProvider`、`AgentTaskProvider` 等 framework 和 reachy mini 都用的模块
- **mode manifests**：ghost 定义（chat 由 TUI 内置提供，ConsoleChat/ConsolePTTChat 已抛弃）
- **apps**：独立生命周期的外设（躯体、直播源）

### 6. moss-run-ghost TUI 跑通最小实现 🟢

将 `framework/main.py` 的极简验证完整迁移到 MOSS 体系，`moss-run-ghost <ghost> --mode experiment` 启动 TUI 正常对话。experiment mode = 无躯体无直播，纯 framework 层。

**进度（2026-05-24）：**
- [x] 6.4 定义 Lynn ghost
- [x] 6.5 TUI 验证
- [x] 6.2 Memory 入 env manifest（`SimpleMemoryChannel` + `Inject` + `session_scope`）
- [x] 6.3 Experiment mode channels（websearch、agent_task 入 `channels.py`）
- [x] 6.1 Conversation 实装

### 7. Voice Input App（ConsolePTTChat → 独立 app）🟢

将 `ConsolePTTChat` 的语音输入链路拆为独立 app `input/voice`，通过 **InputSignal 推送**给 ghost 的 mindflow。文字显示部分由 TUI 接管。

**进度（2026-05-24）：**
- [x] ThreadedListenerService 提取（独立线程音频循环，与主 event loop 解耦）
- [x] VoiceStatusDisplay 最小状态 TUI（idle/recording/sending 三态，流式覆盖打印 partial，_r\033[K 清行后打印 final）
- [x] VoiceCallback（on_recognition is_last=True → add_input_signal + 1.5s dedup；is_last=False → show_partial）
- [x] pynput PTT 触发（`VOICE_PTT_KEY` env var，默认 `media_play_pause`）
- [x] `moss apps init input/voice` 创建 app，`moss apps test` 验证
- [x] 通过 `matrix.session.add_input_signal(text)` 推送 InputSignal → Zenoh → Mindflow → ghost

**Signal 通路：**

```
pynput → MicHub → VAD → ASR → add_input_signal() → Zenoh → Mindflow.add_signal()
  → Input Nucleus (匹配 'input') → Impulse → challenge attention → ghost 思考
```

- 使用 MOSS 内置 `InputSignal`（`signal_name='input'`，`priority=NOTICE`）
- 不定义新 signal 类型，voice input 和 TUI 文字 input 收敛到同一个 `InputSignal`
- Ghost 不感知输入来源（TUI 还是语音）

**App 结构：**
```
.moss_ws/apps/input/voice/
├── APP.md          # app 元信息
└── main.py         # 入口：Matrix.discover().run(main)
```

**启动方式：**
```bash
moss-run-ghost lynn --mode experiment     # 启动 TUI + ghost
moss apps test input/voice                # 测试语音输入 app
```

语音 app 可独立启停，不影响 ghost/TUI 运行。语音识别文本通过 `matrix.session.add_input_signal()` 推入 mindflow，与 TUI 文字输入走相同的 signal→impulse→attention 链路。

**与 ConsolePTTChat 的关键差异：**
- 旧：`handle_voice_input()` → `on_input_callback()` → EventBus → AgentHub → MainAgent
- 新：ASR 文本 → `matrix.session.add_input_signal(text)` → Zenoh → Mindflow → ghost
- 旧：`ChatBroadcaster` → `update_ai_response()` → Rich console 流式显示
- 新：ghost 输出由 TUI 渲染，voice app 不参与显示

**拆解原则：**

| 保留（移入 app） | 丢弃（TUI 替代） |
|---|---|
| ThreadedListenerService（独立线程音频循环） | Rich console 流式显示 |
| MicHub / PyAudio 音频采集 | conversation_history 管理 |
| VAD 语音活动检测 | start/update/finalize_ai_response |
| Volcengine BigModel ASR | add_user_message 显示 |
| pynput PTT 触发（media_play_pause / Enter） | on_input_callback → EventBus |

### 8. Conversation 本地存储 + 轮次裁剪 🟢

基于 `ghoshell_moss` 的 `Conversation`/`ConversationStore` ABC 实现本地文件持久化。`LynnGhost` 继承 `Atom`，覆写 `model_history()` 和 `save_model_request()` 接入 ConversationStore。

**存储路径：**

```
runtime/conversations/{scope}/
├── .convo_index.yml         # current_id 指针，重启续聊
├── conversations.jsonl       # 全量索引（ConversationMeta 列表）
└── {uuid}.convo.json         # 对话内容（_FileData: meta + turns）
```

启动时 `store.get_current()` 读 `.convo_index.yml` → 加载对应对话文件，同 scope 重启自动续聊。`create()` 生成新 UUID，更新 index + jsonl。`switch(id)` 切换活跃对话。

**配置：** `.moss_ws/configs/conversation/conversation.yml`

```yaml
max_turns: 20  # 保留的最大轮次，超过截断
```

**关键文件：**
- `src/framework/apps/conversation/local_store.py` — `LocalConversation` + `LocalConversationStore`（index/jsonl 读写、get_current/create/switch/list_all）
- `.moss_ws/src/MOSS/ghosts/lynn.py` — `LynnGhost(Atom)` + `LynnMeta(AtomMeta)`，`_get_conversation()` 调用 `store.get_current()`
- `.moss_ws/configs/conversation/conversation.yml` — 轮次配置

**数据流：**
```
articulate()
  → model_history(): Conversation.turns → record.user_input → ModelRequest (clean user text)
                                          + record.logos → ModelResponse
  → [model call]
  → save_model_request(moment, response): append_with_logos(moment, logos) → flush()
    其中 _extract_user_input(moment) 从 percepts 提取纯用户输入 → record.user_input
```

**设计决策：**
- `LynnGhost` 覆写两个方法，不改 `Atom` 源码（`Atom` 在 ghoshell_moss wheel 中）
- 每轮存储 `(user_input, moment_json, logos_text)` 三元组，`user_input` 用于干净的历史重建，`moment_json` 保留完整 Moment 用于其他场景
- `.convo_index.yml` 做当前指针，符合 MOSS `ConversationStore` ABC 的 key-value 理念，指针属于应用层补充
- `conversations.jsonl` 做全量索引（MOSS 原生约定），支持 list/limit/order
- 配置放 `configs/conversation/` 而非 runtime storage，`max_turns` 是项目级设置
- Storage 路径统一为 `runtime/{module}/{scope}/`（memory、agent_tasks、conversations），`sessions/` 留给 MOSS 框架自身

### 用户/AI 消息区分（2026-05-24 已修复）

**修复方案：** 存储层分离用户输入和系统上下文。

- `_TurnRecord` 新增 `user_input` 字段，存储从 `moment.percepts` 中提取的纯用户输入文本（跳过 `tag='system'` 的消息）
- `model_history()` 优先使用 `record.user_input` 构造 `ModelRequest`，仅含用户真正输入的文字
- `moment_json` 完整保留，用于 `LocalConversation.history()` 和 `get_effective_messages()`
- 老的对话文件 `user_input` 为空时自动回退到 `to_model_request(moment)`，向前兼容

**效果：** 历史重建时模型只看到 `user_input`（纯用户文字），不再被 outcomes/perspectives/reaction_instruction 等系统注入内容干扰。outcomes 仍然通过当前 Moment 的 `previous_reaction_messages()` 传入本轮请求，不影响历史。

---

## 关键决策

1. **Ghost 名 = Lynn（小灵）**，Reachy Mini 只是可插拔外设，不是 ghost 的核心
2. **DecisionAgent 丢弃**，不迁移
3. **Ghost runtime 全量替换**，不做兼容并存
5. **Conversation 已实装**：`LocalConversationStore` + `LynnGhost` 覆写 `model_history()`/`save_model_request()`，轮次通过 `configs/conversation/conversation.yml` 配置，数据存 `.moss_ws/runtime/conversations/`。替换旧 `StorageSession`（JSON blob + TurnAddition）。
6. **Memory 放 env**，session_scope 隔离数据，保留切换记忆的能力
7. **躯体 = app**，mode 决定是否接躯体
8. **直播源 = app**，统一 channel 契约，mode 决定接哪个平台
9. **文字输入用 TUI**（moss-run-ghost 内置），**语音输入做成 app + nuclei**（独立 ASR 进程，signal 推给 ghost）
10. **experiment mode → framework 先跑，default mode → reachy mini 后续**
11. **渐进式**：先纯软件后硬件，核心业务逻辑不变
12. **AgentHook → ChannelState（2026-05-24）**：`BaseAgentHook`/`AgentHook` 体系替换为 MOSS 原生 `ChannelState` + `StatefulChannel`。LLM 驱动走 `with_state()` + 自动 `switch_state` 命令；时间驱动自动切换（Waken→5min→Boring→30s→Asleep）走各 `ChannelState.on_idle()` + `ChannelCtx.runtime().switch_state()`。初始状态由 `MossInReachyMini.bootstrap()` 自动切 waken。命令按状态分组（`WakenState.own_commands()` 含 body/head/antennas，其余为空）。删除 `framework/agent/`、`framework/abcd/`。

## 小提示

- **import 规范**：`Storage`、`Workspace`、`LoggerItf`、`ConfigType`、`YamlConfigStore` 从 `ghoshell_moss.contracts` 引入，不要直接依赖 `ghoshell_common.contracts`。
- **Channel 模式（两种）**：
  1. **标准工具 Channel**（推荐）：`new_channel()` + 装饰器注册命令/钩子 + `Provider` 注入依赖 + `CommandUtil.get_contract()` 获取服务。参考 `memory_chan`（`storage_memory.py`）、`websearch_chan`、`agent_task_chan`。
  2. **有状态 Channel**（需要生命周期/状态管理时）：继承 `PyChannel` / `ChannelState`，使用 `Inject` descriptor + `inject_from(self, container)` 在 `bootstrap()` 中 resolve。参考 body app 的 `BaseReachyState`。

## 输入渠道

| 输入 | 形式 | 原因 |
|------|------|------|
| 文字 | TUI（moss-run-ghost 内置） | 一对一对话，天然匹配 |
| 语音 | app（如 `input/voice`） | 独立进程采集+ASR，nuclei signal 推送；可启停、可切换 |

## Ghost + Mode + Apps 关系

```
moss-run-ghost <ghost> --mode <mode>

ghost = 大脑（谁在思考）
mode  = 外设组合（接躯体？接哪个直播？）
```

| Mode | Apps 组合 | 场景 |
|------|----------|------|
| `experiment` | framework/* | 纯聊验证，无躯体无直播 |
| `default` | framework/*, body/reachy-mini | 桌面陪伴，有躯体 |
| `live_douyin` | framework/*, body/reachy-mini, live/douyin | 抖音开播 |

## 已知阻塞：命令返回值未进入 Reaction outcomes 🟢 已修复（2026-05-25）

### 现象

命令执行后模型在后续轮次看不到返回值，可能反复调用同一命令形成循环。

### 根因

`ghoshell_moss` wheel 中 `GhostRuntimeImpl._stream_execute` 返回 `interpretation.status_messages()`（仅 shell 元信息），而实际命令结果在 `interpretation.executed_messages()` 中，只发到了 `session.output()` 显示流，未进入 `Reaction.outcomes` → 模型上下文。

### 修复

上游 MOSS wheel 修复：`_stream_execute` 改为返回 `interpretation.as_messages()`（= status_messages + executed_messages）。2026-05-25 已集成新版 wheel，ghost 可正常观察命令返回值。
