---
title: Robot Onboard Mic Capture
status: draft
priority: P1
created: 2026-07-21
updated: 2026-07-21
depends:
  - hearing-architecture
  - hearing-app-migration
milestone:
description: >-
  ghost 进程(host cell)装配机体麦克风采集:ReachyMini WebRTC mic →
  RoleAudioTransport(role=AMBIENT) → audio/pcm/ambient 流,接通 listener 的
  AmbientSink。当前 robot_audio_capture.py 是孤儿代码(零生产引用),
  ambient 流没人发,双麦部署切到机器人本体时 AmbientSink 是死代码运行时。
---

# Robot Onboard Mic Capture

> Use `moss features set-status robot-onboard-mic-capture <status> -m "note"` to update state.

## Motivation

hearing-architecture 议题2 定稿"ambient(瑞奇板载麦)发布权移交 host cell"——这是个**设计意图不是已落地事实**。hearing-app-migration 把 audio_capture app 纯化为"恒只采 primary,不 import reachy_mini",退环境一侧做完,接手一侧(host cell)从没排进任何 feature。结果:

1. **`src/moss_in_reachy_mini/audio/robot_audio_capture.py` 是孤儿代码**——`ReachyMiniAudioCaptureSource` 类零生产引用,grep 全仓只有类定义和它自己的日志字符串。
2. **ghost 进程的 `channel.py:187-193` audio pipeline 只装播放侧**(AudioMixer + ReachyMiniAudioFilePlayer + Sound + Music),机体麦采集侧零接线。
3. **`audio/pcm/ambient` 流没人发**——listener 的 `AmbientSink`(`sinks.py`)是死代码运行时,`listener.yml` 的 `ambient_channel: true` 配置打开后,ambient pipeline 起来但永远等不到 PCM。
4. **Mac 部署(VPIO 默认)不暴露**——日常纯电脑形态机体本来不在,缺陷被掩盖。

**目标判断标准**:机器人本体部署时,机体板载麦经 ghost 进程采集 → 发 `audio/pcm/ambient` 流 → listener `AmbientSink` 收到现场观众语音 → ghost 侧 HearingNucleus 收到对应 UtteranceSignal。

## Design Index

本次迁移直接在本文档记录设计与实施,未单独开 design/ 文档——决策表与接线图见下文。

## Key Decisions

### 已定(承袭 hearing-architecture 议题2/5)

- **接线位置 = ghost 进程 `src/moss_in_reachy_mini/channel.py` 的 `_bootstrap_reachy_mini`**——`mini = container.force_fetch(ReachyMini)`(`channel.py:93`)是机体连接的唯一持有者,机体麦采集线程挂在 channel 装配里,跟 `video_recorder` 同列、同 mode 启停模式。不开新 app——host cell 不是 app,就是 ghost 进程本身。
- **role = `AudioRole.AMBIENT`**——`RoleAudioTransport(matrix=matrix, role=AMBIENT)` 发 `audio/pcm/ambient` 流,与 audio_capture app 的 primary 流隔离。listener 双 pipeline 已就绪(`listener.yml` `ambient_channel: true`)。
- **格式 = `pack_chunk_v2` 自描述 PCM**(meta 三键 rate/channels/dtype,与 primary 流同协议)。机体麦原生 16k 发出,listener 端重采样一次(议题2 定稿:"各源发原生采样率,消费端重采样一次",撤回旧 `robot_audio_capture.py` 的 16k→44.1k 升采样 hack)。

### 待裁决(本 feature 范围内需明确)

- **采集器改造路径**:`ReachyMiniAudioCaptureSource` 实现的是 wheel `AudioCaptureSource`(拉模式 + `pub_topic` 发布),hearing 新架子是 `.moss_ws/apps/sensors/audio_capture/contracts/source.py` 的 `AudioSource` ABC(推模式 + `start(transport)` + `pack_chunk_v2`)。两条路:
  - (A) 改 `ReachyMiniAudioCaptureSource` 实现 `AudioSource` ABC,与 vpio/miniaudio 同接口
  - (B) 在 ghost 进程内写薄装配层直接调 `mini.media.audio.get_audio_sample()` + `pack_chunk_v2` + `RoleAudioTransport.pub_chunk`,不经过 `AudioSource` 抽象
  - 倾向 (B):ghost 进程是机体连接的唯一持有者,不存在切换源的语义(audio_capture app 才需要 ABC 选 vpio/miniaudio),ABC 在这里是过度抽象。`AudioSource` ABC 留给 audio_capture app。
- **机体 AEC 是否存在**:hearing-architecture 议题5 提到"reachymini 机体自带 AEC"作为 listener 删 TTS gate 的依据之一,但未验证。机体麦收到 TTS 扬声器回声会经 ambient 流喂给 ASR 造成自激(双麦同收不去重 + ambient 无声纹预筛)。需真机测:ghost 播 TTS 时 ambient 流是否带 TTS 内容。若机体无 AEC,需评估:(a) 接受双麦自激(ghost 侧 UtteranceSignal 路由过滤)、(b) 软件 AEC、(c) ambient 流在 ghost TTS 播放期间静音闸门。
- **启停时机**:常开(随 ghost 进程)还是按 mode?现有 `video_recorder` 按 mode 排除 live_stream。机体麦常开更贴"现场感知"语义,但若机体 AEC 不存在需在 TTS 播放时静音,按 mode 控制更灵活。倾向常开 + 采集层不动,回声问题在路由侧解。
- **`mic_hub.py` 处置**:`src/moss_in_reachy_mini/audio/mic_hub.py` 是更老的机体麦采集实现(hearing-architecture feature 待删清单里"mic_hub 566 行,PR#40 后删"),与 `robot_audio_capture.py` 同样用 `mini.media.audio.get_audio_sample()`。本 feature 接机体麦时一并删除,避免双套采集。
- **`ReachyMiniAudioCaptureSource` 处置**:若走路径 (B),此类整体重写或删除;若走路径 (A),此类改造实现 `AudioSource`。决定后回写本节。

## 接线目标

```
ghost 进程(host cell)
├── channel.py: _bootstrap_reachy_mini()
│   ├── mini = container.force_fetch(ReachyMini)
│   ├── [现有] AudioMixer + FilePlayer + Sound + Music    (播放侧)
│   ├── [现有] VideoRecorderWorker                         (可选,按 mode)
│   └── [新增] 机体麦采集线程                              (本 feature)
│       ├── mini.media.audio.start_recording()
│       ├── 循环: mini.media.audio.get_audio_sample()
│       │          → pack_chunk_v2(meta={rate:16000,channels:1,dtype:'int16'})
│       │          → RoleAudioTransport(role=AMBIENT).pub_chunk(...)
│       └── stop: mini.media.audio.stop_recording()
│
└── 经 Zenoh 发 audio/pcm/ambient 流
                ↓
listener 进程
└── AmbientSink 收到 PCM → UtterancePipeline → UtteranceSignal → ghost HearingNucleus
```

## 风险与回退

**风险**:
- 机体 AEC 不存在 → ambient 流收 TTS 回声 → ASR 自激。**必须在真机验证后才能定接线方案**。
- ghost 进程加采集线程会增加 circus bringup 复杂度(机体连接随机延迟 + 采集线程启动竞态,见 memory `project_circus_bringup_race.md`)。采集线程启动失败不能拖垮 ghost 进程,要 try/except 降级。
- `ReachyMiniAudioCaptureSource` 现有实现 16k→44.1k 升采样是议题2 定稿前的 hack,迁过来时要拆掉,listener 端重采样逻辑要确认能处理 16k 输入(应已就绪,primary 的 VPIO/miniaudio 输入采样率也未必都是 16k)。

**回退**:
- ghost 进程装配新增代码 git revert
- `robot_audio_capture.py` / `mic_hub.py` 删除动作(若本 feature 一并做了)单独 commit,可独立回退
- listener 端 `ambient_channel` 配置默认保持 false(单 primary 部署不受影响)

## Implementation Notes

<!-- 实施期裁决与非显然行为,落地后回写 -->
