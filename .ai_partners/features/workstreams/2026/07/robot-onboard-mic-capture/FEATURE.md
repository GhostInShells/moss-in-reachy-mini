---
created: 2026-07-21
depends:
- hearing-architecture
- hearing-app-migration
description: ghost 进程(host cell)装配机体麦克风采集:ReachyMini WebRTC mic → pack_chunk_v2 →
  audio/pcm/reachy_mini 流,供 listener 消费。 BodyMicCapture 组件挂在 MossInReachyMini.bootstrap/aclose
  生命周期。 当前 robot_audio_capture.py 是孤儿代码(零生产引用),待删除。
milestone: null
priority: P1
status: in-progress
status_note: 忙循环饿死事件循环 bug 已修复。body_mic 启动已取消注释。待真机验证。
title: Robot Onboard Mic Capture
updated: '2026-07-21'
---

# Robot Onboard Mic Capture

> Use `moss features set-status robot-onboard-mic-capture <status> -m "note"` to update state.

> **!! 架构上下文 —— 实施前必读 !!**
>
> 本文档撰写时的架构背景是 `channel="primary"/"ambient"` 的 role 设计。
> **该设计正在被 `deliberate-speech-model` feature（P1 draft）替代。**
> 实施本 feature 时，必须按新模型施工，核心变化：
>
> | 本文档旧写法 | 新模型写法 |
> |---|---|
> | `RoleAudioTransport(role=AudioRole.AMBIENT)` | `RoleAudioTransport(source_name="body")` |
> | 流 key `audio/pcm/ambient` | 流 key `audio/pcm/body` |
> | listener 按 `channel=="ambient"` 分支处理 | listener 按 `deliberate==false` 统一处理 |
> | role 语义 = "板载麦 + 旁人 + 只感知" | source="body" 是纯物理源标签，意图由 deliberate 字段决定 |
>
> **上下文还原路径**：读本 feature 前先读 `deliberate-speech-model/FEATURE.md` 的 Key Decisions 和目标架构拓扑图。
> 如需理解为什么 role 设计要被替代，读该文档的 Motivation 节（三个独立概念被压缩成一个枚举的问题）。

## Motivation

hearing-architecture 议题2 定稿"ambient(瑞奇板载麦)发布权移交 host cell"——这是个**设计意图不是已落地事实**。hearing-app-migration 把 audio_capture app 纯化为"恒只采 primary,不 import reachy_mini",退环境一侧做完,接手一侧(host cell)从没排进任何 feature。结果:

1. **`src/moss_in_reachy_mini/audio/robot_audio_capture.py` 是孤儿代码**——`ReachyMiniAudioCaptureSource` 类零生产引用,grep 全仓只有类定义和它自己的日志字符串。
2. **ghost 进程的 `channel.py:187-193` audio pipeline 只装播放侧**(AudioMixer + ReachyMiniAudioFilePlayer + Sound + Music),机体麦采集侧零接线。
3. **`audio/pcm/ambient` 流没人发**——listener 的 `AmbientSink`(`sinks.py`)是死代码运行时,`listener.yml` 的 `ambient_channel: true` 配置打开后,ambient pipeline 起来但永远等不到 PCM。
4. **Mac 部署(VPIO 默认)不暴露**——日常纯电脑形态机体本来不在,缺陷被掩盖。

**目标判断标准**:机器人本体部署时,机体板载麦经 ghost 进程采集 → 发 `audio/pcm/ambient` 流 → listener `AmbientSink` 收到现场观众语音 → ghost 侧 HearingNucleus 收到对应 HearingSignal。

## Design Index

本次迁移直接在本文档记录设计与实施,未单独开 design/ 文档——决策表与接线图见下文。

## Key Decisions

### 已定(承袭 hearing-architecture 议题2/5)

- **接线位置 = ghost 进程 `src/moss_in_reachy_mini/moss.py` 的 `MossInReachyMini.bootstrap/aclose`**——机体麦采集挂在 channel 启动生命周期,与 `VideoRecorder` 同列、同 mode 启停模式。不开新 app——host cell 不是 app,就是 ghost 进程本身。
- **格式 = `pack_chunk_v2` 自描述 PCM**(meta 三键 rate/channels/dtype,与 primary 流同协议)。机体麦原生 16k 发出,listener 端重采样一次(议题2 定稿:"各源发原生采样率,消费端重采样一次")。
- **stream key = `audio/pcm/reachy_mini`**——直接通过 `matrix.session.pub_stream_delta()` 发布,不使用 `RoleAudioTransport`(ghost 进程是机体连接唯一持有者,无多进程抢锁语义;stream key 定制也不经过 AudioRole 枚举)。

### 已裁决(本 feature 实施中确定)

- **采集器改造路径 → (B)**:ghost 进程内直接调 `mini.media.audio.get_audio_sample()` + `pack_chunk_v2`(内联) + `matrix.session.pub_stream_delta()`,不经过 `AudioSource` ABC。ghost 进程是机体连接的唯一持有者,不存在切换源的语义,ABC 在此是过度抽象。
- **`RoleAudioTransport` → 不依赖**:ghost 进程已持有 `matrix`,直接调 `pub_stream_delta` 发布。`RoleAudioTransport` 的 value add(role-suffixed key + 进程锁)在 ghost 进程侧无意义。
- **启停时机 → 常开,挂在 `MossInReachyMini` 生命周期**:`bootstrap()` 调用 `body_mic.start()`,`aclose()` 调用 `body_mic.stop()`。不做独立 channel——它是 reachy_mini channel 生命周期内的一个组件。
- **采集循环 → async,不用 threading**:`get_audio_sample()` 是 GStreamer appsink 非阻塞 poll,async loop + `asyncio.sleep(0.002)` 更自然,ghost 进程本身就是 async 的。
- **`ReachyMiniAudioCaptureSource` 处置 → 待删除**:`robot_audio_capture.py` 整体被 `BodyMicCapture` 替代,本 feature 收尾时删。
- **`mic_hub.py` 处置 → 已删除**(hearing-architecture 阶段5 已执行,566 行)。

## 接线目标

```
ghost 进程(host cell)
├── moss.py: MossInReachyMini
│   ├── bootstrap() → body_mic.start()    (channel startup 时启动采集)
│   └── aclose()    → body_mic.stop()     (channel close 时停止采集)
│
├── body_mic_capture.py: BodyMicCapture
│   ├── start() → asyncio.create_task(_capture_loop())
│   ├── _capture_loop():
│   │   ├── mini.media.audio.start_recording()
│   │   ├── 循环: mini.media.audio.get_audio_sample()
│   │   │   → float32 (N,2) stereo → int16 mono
│   │   │   → pack_chunk_v2(meta={rate:16000,channels:1,dtype:'int16'})
│   │   │   → matrix.session.pub_stream_delta("audio/pcm/reachy_mini", ...)
│   │   └── finally: stop_recording()
│   └── stop() → task.cancel() + await
│
└── 经 Zenoh 发 audio/pcm/reachy_mini 流
                ↓
listener 进程 (待接)
└── 订阅 audio/pcm/reachy_mini → ASR → HearingSignal
```

## 风险与回退

**风险**:
- 机体 AEC 是否存在未经真机验证 → ambient/reachy_mini 流可能收 TTS 回声 → ASR 自激。**必须在真机验证后才能定完整方案**。若机体无 AEC,回声问题在路由侧解(非采集层)。
- `BodyMicCapture` 初始化失败会拖垮 ghost 进程(无 try/except 降级)——机体麦是必需硬件,不存在时 ghost 不应启动。
- `ReachyMiniAudioCaptureSource` 现有实现 16k→44.1k 升采样 hack 已在 `BodyMicCapture` 中撤回——原生 16k 直发,listener 端 `_resample` 已就绪处理非 44.1k 输入。

**回退**:
- `body_mic_capture.py` 新增 + `moss.py`/`channel.py` 修改 git revert
- `robot_audio_capture.py` 删除单独 commit,可独立回退
- listener 端不受影响(当前不订阅 `audio/pcm/reachy_mini`)

## Implementation Notes

### 2026-07-21: ghost 进程采集侧落成

**新文件**:
- `src/moss_in_reachy_mini/audio/body_mic_capture.py` — `BodyMicCapture` 类,纯组件(非 channel)。`start()`/`stop()` 管理异步采集 task。采集循环:非阻塞 poll `get_audio_sample()` → float32 (N,2)→int16 mono → pack_chunk_v2 → `matrix.session.pub_stream_delta("audio/pcm/reachy_mini", ...)`。

**修改**:
- `src/moss_in_reachy_mini/moss.py` — `MossInReachyMini.__init__` 加 `body_mic` 参数;`bootstrap()` 里 `await self._body_mic.start()`;`aclose()` 里 `await self._body_mic.stop()`(在 `face_perceiver.stop()` 和 `mini.__exit__` 之前)。
- `src/moss_in_reachy_mini/channel.py` — 文件头 import `BodyMicCapture`;`_bootstrap_reachy_mini` 里构造 `BodyMicCapture(mini=mini, matrix=matrix, logger=log)` 传给 `MossInReachyMini`。无 try/except(机体麦是必需硬件,初始化失败直接炸)。

**测试**:
- `tests/audio/test_body_mic_capture.py` — 10 用例(3 pack 格式 + 2 立体声→单声道 + 5 生命周期),用 fake mini/media/session 绕过硬件依赖。1.07s 全绿。

**不依赖**:
- `RoleAudioTransport`:直接调 `matrix.session.pub_stream_delta()`,不经过 AudioRole 枚举。
- `AudioSource` ABC:`BodyMicCapture` 不是 audio_capture app 的 source,不需要 ABC 抽象。
- threading:采集循环是 async task,`get_audio_sample()` 非阻塞,`asyncio.sleep(0.002)` 替代 `time.sleep(0.002)`。

### 2026-07-21: 忙循环饿死事件循环修复

**现象**：`moss.py` 中 `body_mic.start()` 两行取消注释后，ghost 启动直接卡死。

**根因**：`BodyMicCapture._capture_loop()` 是 asyncio 忙循环。`get_audio_sample()` 底层为 `try_pull_sample(timeout=20ms)`，音频流持续有数据时几乎立刻返回，循环体（numpy/json/struct 处理 + 同步 `pub_stream_delta`）从不执行 `await`，饿死事件循环，所有协程得不到调度。

**修复**：
- `body_mic_capture.py:81` — 每次处理音频 chunk 后加 `await asyncio.sleep(0)` 让出事件循环。
- `moss.py:114-115` — 取消 `body_mic.start()` 的注释。

**教训**：async 协程中任何含同步 I/O/CPU 密集操作的 while True 循环必须在每个迭代末尾显式 `await asyncio.sleep(0)`，即使底层 poll 有 timeout。只有 `await` 才是调度点，同步调用不构成调度边界。

### 待做

- **listener 侧订阅**:由 `deliberate-speech-model` step2 统一处理——`ListenerConfig.roles()` → `sources: list[str]`,PCM key `audio/pcm/reachy_mini` → `audio/pcm/body`。本 feature 不再单独改 listener。
- **机体 AEC 真机验证**:FEATURE.md §风险。

### 2026-07-21: 孤儿代码删除

- `src/moss_in_reachy_mini/audio/robot_audio_capture.py` 已删除。`ReachyMiniAudioCaptureSource` 零代码引用,整文件被 `BodyMicCapture` 替代。