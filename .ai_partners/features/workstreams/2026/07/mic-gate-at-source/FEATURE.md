---
created: 2026-07-17
depends: []
description: 契约② 逻辑静音闸门从 listener 前移到 audio_capture 源头, mic_key app 并入 采集进程, 删除静音心跳与
  listener 侧闸门, 竞态按类别消灭。
milestone: m1-voice-track
priority: P1
status: completed
status_note: '双进程集成实测通过: 三态切换正常(常开/PTT/静音), mute flush 正确 EOF, interaction state 正确翻转,
  旧 mic_key 删除确认, 无报错。验收日期 2026-07-19。'
title: 麦克风闸门前移 — mic_key 并入 audio_capture, 静音即断流
updated: '2026-07-19'
---

# 麦克风闸门前移 — mic_key 并入 audio_capture, 静音即断流

> Use `moss features set-status mic-gate-at-source <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

show_moshi(无机体 mode)实测暴露问题: mic_key 的 open/mute 不生效, 进 mode 即
恒开一直收音。排查后发现症状根源不是单个 bug, 而是现有架构的结构性缺陷:

**现状(2026-07-17)**: 麦克风"静音"是分布式实现的 —— audio_capture 无条件发布
`audio/pcm/primary`, listener 侧 `_mic_muted()`(apps/sensors/listener/main.py)
订阅 MicKeyTopic 窗口, 按"最新一条事件"决定丢不丢 PCM。控制信号(按键事件)与
数据(PCM 流)走两条独立通道, 各自有生命周期, 竞态是结构性的:

1. **启动竞态**: TopicWindow 是活订阅无回放。listener 加载 ECAPA 启动慢,
   mic_key 启动时单发一条 mic_mute 会被永久错过 → 空窗口。
2. **空窗口歧义**: `_mic_muted()` 把空窗口解释为"恒开", 本意是兼容没部署按键
   的场景 —— 但它分不清"部署无按键"和"有按键但事件没到"。PTT 部署撞上启动
   竞态 = 麦裸奔, 首句在用户不知情时被收音。
3. **心跳补丁**: 为堵启动竞态, mic_key 在静音态每 2s 重发 mic_mute
   (apps/sensors/mic_key/main.py `_mute_heartbeat`)。这是手搓的 retained
   message —— 用事件流模拟状态同步, 补丁掩盖歧义而非消灭歧义。

本 workstream 目标: 把竞态按类别消灭, 而不是继续打补丁。

## Design Index

- Key design documents: `design/`
- Key discussion records: `discuss/`
- 上游 workstream: `m1-voice-track`(契约② MicKeyTopic 定义、PTT 交互落地)
- 契约② topic: `src/framework/audio/mic_key.py`(字段冻结, 只增不改)

## Key Decisions

### 1. 概念模型: 麦克风开关是"状态", 交互层共三态

用户口径的三态模型(已对齐): **静音 / 常开 / 按住说话(PTT)**。

- 静音: ctrl+p / page_down / PTT 松开 → 闸门闭
- 常开: ctrl+o / page_up → 闸门开, 保持到下一次 mute
- 按住说话: 按住右 Option, 按下开 / 松开闭; PTT 松开会打穿常开态
  (松开就是静音, 不管麦是谁打开的 —— 有意设计, 顺带当快速关麦)

三态只存在于状态机 owner 进程内; 总线契约②仍只有 mic_open/mic_mute 两种
事件, 下游不感知三态。**状态语义(最新值)与事件语义(边沿)不能混用** ——
现有一切补丁都源于用无回放的事件流承载状态。

### 2. 选定方案: 闸门前移到 audio_capture, mic_key 并入采集进程

```
audio_capture (primary pipeline)
├── 内置热键监听(pynput, 从 sensors/mic_key 迁入) → 进程内三态状态机
├── 初始态由 voice_setup.yml 声明(见决策 3)
├── 静音 = 不发 audio/pcm/primary —— 闸门与状态同进程, 零竞态
└── 照常发 MicKeyTopic(发布者换人, 下游只认 event 不认 source, 契约不变)

listener
├── 删 _mic_muted 闸门(收到 PCM 就是该听的)
└── MicKeyTopic 订阅保留, 仅用于 turn_id / mute flush / 内部状态机边沿

sensors/mic_key app → 删除; 静音心跳 → 删除; 各 mode bringup_apps 相应调整
```

干净的原因:

- **竞态在结构上不存在**: 按键与丢 PCM 同进程一个内存变量, 无跨进程消息依赖。
  listener 何时启动/重启无所谓 —— 没到就收不到 PCM, 到了就收。
- **降级路径全部良性**: listener 错过 mic_mute 最坏是 flush 晚一点(VAD 兜底);
  错过 mic_open 最坏是 turn_id 短暂为空。隐私关键路径(丢音频)零跨进程依赖,
  "静音态无音频进系统"从下游君子协定变成物理事实(总线上也无无效流量)。
- **净删代码**: 少一个 app、一个心跳、一个闸门函数。

### 3. 部署形态走配置声明, 不做运行时推断

"这个部署有没有按键"由 `voice_setup.yml` 显式声明(如 `mic_mode:
ptt | always_open`), capture 启动直接进对应初始态。**用消息的缺席编码语义**
(空窗口=恒开)是反模式, 一并废除。符合既有约定: 部署级开关集中
`configs/voice_setup.yml`(ConfigStore), env 只作临时覆盖。

### 4. 被否/搁置的备选方案

- **只改默认值**(listener 空窗口按配置解释为静音, 删心跳, 改动最小):
  能消启动竞态, 但闸门仍在 listener、控制/数据仍走两条通道, "listener 错过
  mic_open 卡在静音"等次生竞态还在, 且隐私路径仍依赖跨进程消息。作为渐进
  第一步可行, 但既然要动就直接到位。
- **事件驱动单次重发**(mic_key 监听 listener ready/liveliness, 新 listener
  加入时重发当前态): 消灭周期流量但引入反向依赖 + 需要 ready 广播, 复杂度
  高于收益, 否。
- **总线层加 retained/last-value 语义**(TopicWindow 订阅即得最新值): 语义上
  最正确, 但要动 framework 层, 影响面大, 不值得为单场景做。若未来多处需要
  状态语义 topic 再立项。

## Implementation Notes

- **契约②不变**: MicKeyTopic 字段冻结。发布者从 stub app 换成 capture 进程,
  source 字段延续现状报 "stub" 即可(下游只认 event)。
- **macOS 输入监控权限**随 pynput 迁移, 从 mic_key 进程转到 audio_capture
  进程, 需重新授权一次(系统设置→隐私与安全性→输入监控); 无权限时热键静默
  失效, 注意留日志提示。
- **PCM 断流的下游影响**: 静音期间 `audio/pcm/primary` 无帧。实现前需排查
  下游是否有"有没有流"的健康检查/超时逻辑会误判。
- **mic_open 的 ts 是 T2-5 onset 锚点**, 迁移后仍只在状态变化时发一条,
  不得重发(原心跳方案不敢在 open 态心跳正是此因)。
- **遗留问题, 与本改造正交**:
  - show_moshi 里"按键不生效"的送达根因未定位(事件是否到达 listener 未验证)。
    本方案实施后闸门不再依赖事件送达, 症状会被顺带治愈, 但 turn_id/flush
    仍走事件, 若送达真有问题仍需查。
  - show_moshi 里 TTS 不出声是独立问题, 不在本 workstream 范围。
- 验证口径: 双进程集成实测(capture + listener 起真进程, 按键实操验证三态
  切换 + listener 晚启动/中途重启两个竞态场景), 不做 mock 单测。