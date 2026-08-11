---
title: Bumi Streaming Audio
status: draft
priority: P1
created: 2026-08-10
updated: 2026-08-10
depends:
  - bumi-app-development
milestone: Bumi 流式语音与 reachy 效果对齐(说话/打断/麦克风gate)
description: >-
  Bumi 流式音频:复用 MOSS 现成 TTS 管线(host 合成→Zenoh PCM→app播放),
  移植 reachy 的 mixer/player,把最后一段硬件输出从 reachy SDK 换成算力板
  sounddevice 后端。目标效果与 reachy 一致:流式首字延迟低、可打断、不自听回环。
---

# Bumi Streaming Audio

> Use `moss features set-status bumi-streaming-audio <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

Bumi 需要和 reachy_mini 一样的流式语音:自然语言 → CTML `say` → 机器人喇叭流式播放。

**核心事实**: Bumi 的 DDS SDK **没有音频接口**(厂商文档与 GitHub 仓库均确认),只有 High/LowController。
扬声器/麦克风是"标配"硬件,但 SDK 给不了播放 API。因此语音必须走**算力板 Linux 音频设备**。

**关键好消息**: MOSS 的 TTS 管线(host 侧合成、Zenoh PCM 传输、AudioRuntimeTopic 麦克风 gate)全部是框架级、躯体无关的,**一个字节不用动**。Bumi 只需要实现最后一段"把 PCM 写进 Bumi 喇叭"。

### 流式音频 6 段链路(reachy 现状 = 目标)

```
① Ghost CTML say(text)
② host TTS 流式合成(边合成边吐 chunk)      ← PatchedTTSSpeech / TTSManager(复用)
③ StreamAudioPlayer.add(chunk) 逐块入队     ← BaseAudioStreamPlayer(框架,复用)
④ host 经 Zenoh "audio/pcm" 推 PCM 流       ← [4B rate][1B ch][int16...],rate=0=清空/打断(复用)
⑤ app 侧 mixer 混音+重采样 → 硬件喇叭       ← AudioMixer(移植,只换最后一段输出)
⑥ 播放中发 AudioRuntimeTopic("speaker")     ← 麦克风 TTS gate,防自听回环(复用逻辑)
```

第⑤段的最后一跳:reachy 是 `mixer → mini.media.push_audio_sample()`(厂商 SDK);Bumi 换成 **sounddevice → 算力板声卡**。reachy 的 mixer 里已有一段原生 sounddevice 代码(`_open_sounddevice_output_stream` 强制采样率用),扶正成主路即可。

### 真机优先项(与 parent feature 的"调试模式"呼应)

音频管线**不需要使能电机**,可以在失能模式(workmode 30)下开发,机器人放吊架或稳定摆放即可。

## 开发阶段与验收节点

- **阶段 A — 设备确认(排雷节点,最先)**: `aplay -l` / `arecord -l` 确认喇叭/麦克风是否接算力板。
  - A1: `speaker-test` 播测试音,Bumi 喇叭出声
  - A2: `arecord` 录 3s 麦克风回放可听(麦克风阵列可用)
  - A3: 记录设备名/采样率/声道,定 device 识别方式
- **阶段 B — 最小后端(纯 Python,不碰 MOSS)**: sounddevice 打开声卡播 wav。
  - B1: 播放无爆音/杂音  ·  B2: 16k 与 48k 重采样路径通  ·  B3: stop() 立即静音无残留
- **阶段 C — 移植 mixer/player(不依赖真机,可用 Mac 声卡替身)**: `bodies/bumi` 内复制 reachy 的 AudioMixer/pcm_utils/BaseAudioStreamPlayer 子类,把 `_audio_backend()` 换成 `BumiAudioOutput`(薄 sounddevice 封装)。
  - C1: 按 chunk 灌音频连续出声  ·  C2: 播放中 clear() 300ms 内静音(打断)  ·  C3: 60s 无丢帧无线程告警  ·  C4: TTS+音效双音源混音 + set_volume
- **阶段 D — 接入 MOSS,CTML say 端到端(真机)**: 照抄 reachy `main.py` 的 PCM 订阅(`sub_pcm_callback`→mixer;`rate=0`→`mixer.clear("tts")`);`container.set(Speech, PatchedTTSSpeech(...))`。
  - D1: `<say text="你好">` 端到端出声  ·  **D2(流式硬指标): 30s 长文本首字出声 < 1.5s**  ·  D3: 新一轮 say 立即切断上一句  ·  D4: 完成/打断状态正确
- **阶段 E — 麦克风 gate(和 reachy"一样"的灵魂)**: 照抄 reachy player 的 `_wire_speaker_topic`(播放起止发 AudioRuntimeTopic device_name="speaker")。
  - E1: 说话时私有麦不转写机器人自己(自听回环消除)  ·  E2: 打断后 gate 状态机正确复位(reachy 踩过的"假 running 卡 6s"不复现)  ·  E3: 断连/异常后 gate/mixer 状态可复位
- **阶段 F — 效果对齐收尾**: say 参数语义与 reachy 一致(text/voice/tone) · 语音+动作(VOICE_MOTION_CTML)并行不抖 · 30min 压力无泄漏 · 设备掉线容错。

## Design Index

- 权威开发指南: `.moss_ws/apps/bodies/bumi/docs/Bumi 综合使用文档.md`
- Ghost CTML 可靠性: `.moss_ws/apps/bodies/bumi/docs/ghost_ctml_precheck_required.md`
- 主工作流(共享 `bodies/bumi` app): `.ai_partners/features/workstreams/2026/08/bumi-app-development/`
- 参照实现: `.moss_ws/apps/bodies/reachy_mini/src/audio/`(mixer.py / player.py / pcm_utils.py)
- 框架播放抽象: `ghoshell_moss/core/speech/base_player.py`

## Key Decisions

- **K1(无 SDK 音频)**: Bumi 音频不走 DDS SDK,走算力板 Linux 音频设备。前提是阶段 A 确认喇叭接算力板;若不在(标准版),改外挂 USB 喇叭方案。
- **K2(复制不抽包)**: 先在 `bodies/bumi` 内复制 reachy 的 mixer/player 再换后端,不动已稳定的 reachy app;将来第三个躯体时再评估抽共享包。
- **K3(输出后端抽象)**: mixer 的 `_audio_backend()`/`_output_to_hardware()` 抽成 `BumiAudioOutput`(实现 push_audio_sample/start/stop/clear 的薄 sounddevice 封装),使 mixer 主体几乎不动。
- **K4(mic gate 是灵魂)**: 没有 AudioRuntimeTopic gate,Bumi 会自听回环(自己听见自己说话并自我打断)。E 阶段必须真机验证,不可跳过。

## Implementation Notes

- **`say` 文本 CDATA 包裹**: text__/chunks__ 内容里的尖括号会触发 INTERPRET_ERROR(Echo 7 连败根源)。语音文本一律 CDATA,动作指令只走 channel 调用。
- **采样率**: mixer 有 `REACHY_MINI_AUDIO_OUTPUT_SR` 强制采样率机制,Bumi 保留同机制(env 改名 `BUMI_AUDIO_OUTPUT_SR`),TTS 16k vs 声卡原生采样率由 mixer 重采样。
- **设备识别**: `BUMI_AUDIO_DEVICE` env 指定 device id/名字,兜底 `sounddevice.query_devices()` 自动匹配。
- **git 提交纪律**: 含代码变更的提交必须同步更新本 FEATURE.md。
