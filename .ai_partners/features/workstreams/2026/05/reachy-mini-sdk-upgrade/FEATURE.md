---
created: 2026-05-30
depends:
- moss-upgrade
description: 将 reachy_mini SDK 从 1.3.1 升级到 1.7.3，适配 GStreamer 媒体后端、 原生 play_sound、connection_mode
  等 API 变更，覆盖音频/视觉/运控三个模块。
milestone: null
priority: P0
status: completed
status_note: Phase 1+2 done, Phase 3 assessed as out of scope
title: Reachy Mini Sdk Upgrade
updated: '2026-06-01'
---

# Reachy Mini SDK Upgrade

> `moss features set-status reachy-mini-sdk-upgrade <status> -m "note"` 更新状态。

## Motivation

`reachy_mini` 从 1.3.1 → 1.7.3 跨越 6 个 minor 版本（1.4.0 ~ 1.7.3），核心变更是 **v1.4.0 将默认媒体后端从 SoundDevice 替换为 GStreamer**。当前 audio 模块大量依赖 1.3.1 的 SoundDevice 私有内部属性（`_output_stream`、`_output_callback`、`_output_buffer`、`_output_lock`），在 1.7.3 中全部失效。

同时 1.6.0 新增原生 `play_sound`、1.5.0+ 修复了大量音频相关的 bug（stop_playing 失效、音量控制、音频卡检测），1.7.x 新增 `release_media()`/`acquire_media()` 媒体所有权 API。升级后可以利用官方能力，删除项目中的 workaround 代码。

## Scope

三个模块均受 API 变更影响：

1. **音频** — 影响最大：GStreamer 替换 SoundDevice，`play_sound` 原生支持，音频后端私有属性消失
2. **视觉** — 中等影响：`MediaBackend` 枚举变更，camera 基类重构但 API 稳定
3. **运控** — 轻微影响：`connection_mode` 替换 `localhost_only`，`spawn_daemon` 默认值变更

## Implementation Phases

### Phase 1（已完成，2026-05-31 sim 模式测试通过）：跑通项目

目标：项目能启动，核心功能不崩。只做"让代码在新 SDK 下能跑"的最小变更。

- 音频：删除对 SoundDevice 私有属性的访问，改用 `AudioBase` 公开 API
- 音频：补全 3 个缺失 Provider（`AudioMixerProvider`、`MicHubProvider`、`SoundProvider`）
- 视觉/运控：`connection_mode` 参数适配
- **不做**：新功能集成、代码优化、重复消除

#### 实际改动记录

| 文件 | 变更 | 原因 |
|------|------|------|
| `audio/mixer.py` | 删除 `_output_buffer_len()`、`_get_output_stream_samplerate()`、`_open_sounddevice_output_stream()`、`_audio_backend()`；重写 `_ensure_output_open()` 为纯公开 API 调用；`_loop()` 移除私有 buffer 长度检查；移除 `REACHY_MINI_AUDIO_OUTPUT_SR` env var hack；新增 `AudioMixerProvider` | 私有属性消失 |
| `audio/file_player.py` | 删除重复的四方法；`_ensure_output_open()` 简化为 `start_playing()`；移除 `_force_output_sr` env var hack | 消除重复 + 私有属性消失 |
| `audio/player.py` | 删除 `_sync_output_format()`（访问 `audio._output_stream`）；`ReachyMiniStreamPlayerProvider.factory()` 改为从容器获取 singleton `AudioMixer` | AudioBase 统一 + singleton 共享 |
| `audio/mic_hub.py` | 新增 `MicHubProvider`，从 `ListenerConfig` 读取 PyAudio 参数 | Provider 补全 |
| `components/sound.py` | 新增 `SoundProvider`，从容器获取所有依赖 | Provider 补全 |
| `.moss_ws/src/MOSS/modes/default/providers.py` | 注册 `AudioMixerProvider` | Provider 注册 |
| `body/reachy_mini/main.py` | 无需改动：`connection_mode='auto'`、`spawn_daemon=False` 均为默认值 | 默认值已正确 |

### Phase 2：细节优化（2026-06-01）

目标：消除技术债，代码更干净。

- ~~消除 mixer/file_player 重复代码（~60 行）~~ → Phase 1 已删除
- ~~`_sync_output_format()` 删除~~ → Phase 1 已删除
- 强制 mixer 为唯一输出路径（移除 file_player 直接 push 分支）✅
- `set_max_output_buffers()` 替换 env var hack ✅
- AudioMixer singleton 共享 → Provider 已声明 singleton，但 main.py 仍手动构造绕过容器

#### 实际改动记录

| 文件 | 变更 | 原因 |
|------|------|------|
| `audio/file_player.py` | `mixer` 参数从可选改为必选；删除 `_ensure_output_open()` 方法；`pause()`/`resume()`/`stop()`/`play()` 删除无 mixer 分支；`_stream_with_pyav()` 和 `_push_in_chunks()` 删除 `push_audio_sample` fallback 及所有 `_ensure_output_open()` 调用 | mixer 强制为唯一输出路径 |
| `audio/mixer.py` | `AudioMixerProvider.factory()` 删除 `REACHY_MINI_MIXER_MAX_OUTPUT_BUFFERS` env var 读取；删除 `import os` | SDK 的 `set_max_output_buffers()` 已在 `_ensure_output_open()` 中调用 |
| `body/reachy_mini/main.py` | `ReachyMiniAudioFilePlayer(mini, mixer=mixer)` 替代 `player._mixer = mixer` monkey-patch | mixer 必选后支持显式构造

### Phase 3：新功能引入（不做，2026-06-01 评估）

结论：SDK 升级的目标是适配 1.7.3 API 变更，不是引入新功能。以下五项评估后均不纳入本次升级范围。

| 功能 | 不做原因 |
|------|----------|
| `cancel_move()` → `cancel_performance` 命令 | MOSS 框架原生支持动作取消，无需额外暴露 |
| `goto_target()` 插值风格 | 四种插值用户感知差异极小，当前 `HeadMove` 已满足需求；属于 API 存在就忍不住用的诱惑，非真实需求 |
| `release_media()`/`acquire_media()` | MicHub PyAudio 和 daemon GStreamer 未出现实际设备冲突，等遇到再修 |
| `get_DoA()` 声源定位 | 依赖 ReSpeaker 硬件，多数配置无此硬件，写了也是优雅降级 |
| IMU 姿态感知 | 多数配置无 IMU 硬件；即便有，改动量小但价值有限 |

原则：不在这次升级中引入新能力。新功能应有独立 feature workstream，有明确的用户场景驱动，而非对着 SDK changelog 脑补需求。

## Key Decisions

### 1. 音频：通过 AudioBase 公开 API 替代私有属性访问

**决策**：消除所有对 `self._mini.media.audio._output_stream`、`_output_callback`、`_output_buffer`、`_output_lock`、`_output_device_id` 的私有属性访问，改用 `AudioBase` 的公开方法。

1.3.1 时代 mixer/file_player 直接操作 SoundDevice 内部对象：

```
mini.media.audio._output_stream      → 不存在于 GStreamerAudio
mini.media.audio._output_callback    → 不存在
mini.media.audio._output_buffer      → 不存在
mini.media.audio._output_lock        → 不存在
mini.media.audio._output_device_id   → 不存在
```

1.7.3 `AudioBase` 公开 API：

| 方法 | 用途 |
|---|---|
| `start_playing()` / `stop_playing()` | 控制输出流启停 |
| `push_audio_sample(data: np.ndarray)` | 写入 float32 PCM |
| `get_output_audio_samplerate()` → 16000 | 输出采样率 |
| `get_output_channels()` → 2 | 输出声道数 |
| `clear_output_buffer()` | 清空播放队列 |
| `set_max_output_buffers(n)` | 控制缓冲深度 |
| `play_sound(sound_file: str)` | **原生文件播放（1.6.0+）** |

**影响**：
- `mixer.py:177-266` 整个 `_audio_backend()`/`_ensure_output_open()`/`_open_sounddevice_output_stream()`/`_get_output_stream_samplerate()`/`_output_buffer_len()` 全部重写
- `file_player.py:178-266` 同上的重复代码段删除
- `player.py:33-49` `_sync_output_format()` 不再需要（samplerate/channels 由 AudioBase 统一返回）

### 2. 音频：评估原生 play_sound 替代 ReachyMiniAudioFilePlayer

**决策**：1.6.0 新增 `mini.media.play_sound(sound_file)`，PR #980 为无线版添加，本地版通过 `GStreamerAudio.play_sound()` 实现。

需要评估原生 `play_sound` 是否满足：
- 本地文件播放（含 WAV/FLAC/MP3/M4A 等格式，GStreamer 原生支持）
- URL 流播放（file_player 当前通过 PyAV 支持）
- pause/resume/stop 控制（原生 `stop_playing()` 可停，`start_playing()` 可恢复？）
- 音量控制（`AudioBase` 无音量接口，mixer 的 gain 是自己的）

**结论**：暂不删除 `ReachyMiniAudioFilePlayer`，但优先走 mixer 路径（mixer 做唯一输出出口），移除无 mixer 时的直接 `push_audio_sample` 分支。

### 3. 视觉：CameraBase 重构但公开 API 稳定

**决策**：`get_frame()`、`look_at_image()`、`set_resolution()` 等公开 API 无变化。`FrameHub`、`CameraWorker`、`HeadTracker` 无需改动。唯一需关注：

- `MediaBackend` 枚举值变更：旧值 `GSTREAMER`/`SOUNDDEVICE_OPENCV` deprecated，新代码使用 `DEFAULT`/`LOCAL`/`WEBRTC`/`NO_MEDIA`
- `ReachyMini.__init__` 新增 `media_backend` 参数，app 中需显式传递

### 4. 运控：Move API 稳定，仅构造函数参数变更

**决策**：`async_play_move()`、`set_target()`、`goto_target()`、`get_current_head_pose()` 等核心 API 不变。变更点：

- **`connection_mode` 替换 `localhost_only`**：body app 中 `ReachyMini(connection_mode=...)` 直接改参数名
- **`spawn_daemon` 默认值 `True` → `False`**：app 中显式设置即可
- **新增 `cancel_move()`**：可用来中断正在播放的动作
- **新增 `goto_target()`**：比 `set_target()` 多了 duration/interpolation 参数

### 5. 消除 mixer.py 和 file_player.py 的代码重复

**决策**：`_audio_backend()`、`_get_output_stream_samplerate()`、`_open_sounddevice_output_stream()`、`_ensure_output_open()` 四个方法在两处逐字重复（~60 行）。1.7.3 的 `AudioBase` 统一了公开 API 后，这些方法可以删除，直接通过 `mini.media` 调用。

不需要额外抽象层——`AudioBase` 本身就是这个抽象层。Mixer 和 FilePlayer 直接调用 `self._mini.media.start_playing()`/`push_audio_sample()` 等即可。

### 6. 禁止 AudioMixer 被多次创建

**决策**：`AudioMixerProvider`（当前缺失）声明为 singleton。`ReachyMiniStreamPlayerProvider.factory()` 中不再自己 `new AudioMixer()`，改为通过容器 `con.force_fetch(AudioMixer)` 获取。保证 TTS stream player 和 Sound 组件共享同一个 mixer 实例。

### 7. MicHub 保持独立，不纳入 Mixer 管理

**决策**：MicHub（麦克风输入）和 AudioMixer（音频输出）是正交的两个方向。维持现状——MicHub 独立管理自己的 `AsyncAudioInput` 适配，不与 mixer 耦合。

## New SDK Features Worth Integrating

1.7.3 新增的公开 API 中，以下 5 个对项目有质变价值（按优先级排序）：

### P0: `cancel_move()` — 动作中断

```python
mini.cancel_move()  # 立即停止当前 async_play_move，同时停止音频
```

**场景**：用户说话时 LLM 想打断当前舞蹈/emotion。现状只能等 `async_play_move` 自然结束，`cancel_move()` 让打断成为可能。

**集成方式**：`WakenState` 注册独立的 `cancel_performance` 命令（blocking），LLM 判断需要打断当前动作时主动调用。不在 `dance()`/`emotion()` 内部自动 cancel——由 LLM 自主决策何时打断，更灵活。

### P1: `goto_target()` — 带插值风格的目标位姿

```python
mini.goto_target(
    head=pose,                    # 4x4 矩阵
    antennas=[r_rad, l_rad],      # rad
    body_yaw=angle,               # rad, None = 保持当前
    duration=1.0,
    method=InterpolationTechnique.CARTOON  # linear | minjerk | ease_in_out | cartoon
)
```

**场景**：LLM 描述头部动作时可以附带风格——"活泼地转过去"（cartoon）、"平滑地转向说话的人"（ease_in_out）。当前 `HeadMove` 只支持一种插值，`goto_target` 提供了 4 种，且 head + antennas + body_yaw 统一在一次调用中。

**集成方式**：`Head.move()` 增加一个 `method` 参数（默认 `minjerk` 保持兼容），底层从 `async_play_move(HeadMove(...))` 改为 `goto_target(...)`。

### P1: `release_media()` / `acquire_media()` — 硬件所有权切换

```python
mini.release_media()   # daemon 释放摄像头+麦克风，SDK media_manager → NO_MEDIA
mini.acquire_media()   # daemon 重新接管，media_manager 重建
```

**场景**：`MicHub` 用 PyAudio 直连麦克风，和 daemon 的 GStreamer 音频后端互斥（不能两个进程同时打开同一音频设备）。有了这个 API，MicHub 启动前释放，用完后重新获取。同时释放摄像头让 OpenCV 人脸识别不争帧。

**集成方式**：`MicHub.start()` 前调 `release_media()`（如需直接音频访问），`MicHub.stop()` 后调 `acquire_media()`。在 body app 的生命周期中，`bootstrap()` 时 release，`aclose()` 时 acquire。需要测试确认 release 后 `media.get_frame()` 是否仍可用（如不可用，FrameHub 需切换为 OpenCV 直接读取）。

### P2: `get_DoA()` — 声源方向感知

```python
result = mini.media.get_DoA()  # (angle_rad: float, speech_detected: bool) | None
```

**场景**：ReSpeaker 麦克风阵列检测谁在哪个方向说话。当前人脸追踪是纯视觉的（InsightFace → look_at），只在人正对摄像头时有效。`get_DoA()` 让机器人可以先转向声源再用人脸追踪锁定——多模态注意力。

**集成方式**：在 `HeadTracker` 或新增一个 `SoundLocator` 组件中，定期轮询 `get_DoA()`。当 `speech_detected=True` 且没有人脸追踪目标时，优先转向声源方向。注意 ReSpeaker 只在某些硬件版本可用，返回 `None` 时优雅降级。

### P3: IMU 姿态数据

```python
imu = mini.imu  # {'accelerometer': [x,y,z], 'gyroscope': [x,y,z], 'quaternion': [w,x,y,z], 'temperature': float}
# None 表示 Lite 版本无 IMU 或未收到数据
```

**场景**：状态机（waken→boring→asleep）当前只用时间驱动。IMU 可以感知：
- 静止放置 → 加速进 asleep
- 被拿起 → 自动唤醒
- 被推倒 → 安全关电机

**集成方式**：`WakenState.on_idle()` 中检查 IMU 静止态作为进 boring 的辅助条件（现有 300s 超时仍保留为主条件）。`AsleepState` 中检查 IMU 晃动作为唤醒触发。IMU 查询是同步属性读取（50Hz 缓存），无需额外开销。

### 顺带删除的 hack

| 旧代码 | 1.7.3 原生 | 效果 |
|---|---|---|
| `safe_int(os.getenv("REACHY_MINI_MIXER_MAX_OUTPUT_BUFFERS", "3"))` | `set_max_output_buffers(n)` | 删 env var hack |
| `_output_buffer_len()` 读 `audio._output_buffer` + `_output_lock` | 框架自管 | 删整个方法 |
| `_open_sounddevice_output_stream()` 整段 | GStreamer 后端无 samplerate 问题 | 删 ~40 行 |

## Implementation Notes

### Audio 改动清单

| 文件 | 变更 | 原因 |
|---|---|---|
| `audio/mixer.py` | 删除 `_audio_backend()`、`_ensure_output_open()`、`_open_sounddevice_output_stream()`、`_get_output_stream_samplerate()`、`_output_buffer_len()`；`_ensure_output_open()` → 直接调用 `self._mini.media.start_playing()`；`_loop` 中缓冲检查 → `set_max_output_buffers()` | 私有属性消失 |
| `audio/mixer.py` | 新增 `AudioMixerProvider` | 目前缺失 |
| `audio/file_player.py` | 删除和 mixer 重复的四方法；`_ensure_output_open()` → `self._mini.media.start_playing()`；无 mixer 时的直接 push 分支 → 移除（强制走 mixer） | 消除重复 + 单一输出路径 |
| `audio/player.py` | `_sync_output_format()` → 删除，samplerate/channels 从 `AudioBase` 读取 | AudioBase 统一 |
| `audio/player.py` | `ReachyMiniStreamPlayerProvider.factory()` 中 `mixer = con.force_fetch(AudioMixer)` | 共享 singleton |
| `audio/mic_hub.py` | 新增 `MicHubProvider`；`start()` 前调 `mini.release_media()`，`stop()` 后调 `mini.acquire_media()` | Provider 补全 + 硬件所有权 |
| `components/sound.py` | 新增 `SoundProvider` | Provider 补全 |

### Vision 改动清单

| 文件 | 变更 | 原因 |
|---|---|---|
| `camera/frame_hub.py` | 无需改动 | `get_frame()` API 不变 |
| `camera/camera_worker.py` | 无需改动 | `look_at_image()` API 不变 |
| `components/vision.py` | 检查 `Storage`/`LoggerItf` import 路径（需从 `ghoshell_moss.contracts` 导入） | 迁移规范 |

### 运控改动清单

| 文件 | 变更 | 原因 |
|---|---|---|
| `components/body.py` | `connection_mode` 替换 `localhost_only`；`spawn_daemon` 显式传 `False` | 构造函数参数变更 |
| `components/body.py` | 新增 `cancel_performance()` 命令，内部调 `mini.cancel_move()` | 暴露给 LLM，按需打断 |
| `components/head.py` | `move()` 加 `method: InterpolationTechnique` 参数，底层用 `goto_target()` | 4 种插值风格 |
| `.moss_ws/apps/body/reachy_mini/main.py` | `connection_mode`/`spawn_daemon` 适配 | 构造函数变更 |
| 其余运控代码 | 无需改动 | `async_play_move`/`set_target` API 不变 |

### 新功能集成清单

| 文件 | 变更 | 原因 |
|---|---|---|
| `state/waken.py` | `own_commands()` 注册 `cancel_performance`（blocking） | cancel_move 暴露给 LLM |
| `audio/mic_hub.py` | `start()` 中调 `release_media()`，`stop()` 中调 `acquire_media()` | 硬件所有权安全 |
| `components/head_tracker.py` | 定期轮询 `get_DoA()`，无视觉目标时转向声源 | 多模态注意力（可选，P2） |
| `state/waken.py` / `state/boring.py` | `on_idle()` 中读 `mini.imu` 辅助状态决策 | IMU 姿态感知（可选，P3） |

### 不做的事

- **不引入新的抽象层**：`AudioBase` 本身就是抽象，不需要再包一层 `ReachyMiniAudioBackend`
- **不删除 `ReachyMiniAudioFilePlayer`**：原生 `play_sound` 能力待评估，当前 PyAV 解码（支持 URL/多格式）仍有价值
- **不改 `pcm_utils.py`**：纯函数，质量最高，无 SDK 依赖
- **不改 state 模块**：状态机不感知 SDK 版本