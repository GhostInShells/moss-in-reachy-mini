---
created: 2026-07-21
depends: []
description: 将 src/moss_in_reachy_mini/ 的 host cell 代码迁移为 bodies/reachy_mini app，
  解决跨进程音频抢占问题，引入 RemotePlayer(Zenoh PCM 流) 架构；解耦 Vision-Identity 依赖，使 app 完全自闭合。
milestone: null
priority: P0
status: in-progress
status_note: Steps 1-7/9/10 完成；Step 8(E2E) RemoteSpeech → RemotePlayer 架构；Step 10 后置：face_ids→face_id 简化、merge_faces 移除、PersonBinderClient refresh 每帧同步、head_tracker 坐标修复、AnonymousFaceMatcher 多采样池+质量门控、track_id/embedding 移除
title: Reachy Mini App Migration
updated: '2026-07-23'
---

# Reachy Mini App Migration

## Motivation

当前 ReachyMini 控制代码（`src/moss_in_reachy_mini/`）跑在 host cell 进程中。这带来两个问题：

1. **无法迁移到 app 架构**：MOSS 的 app 体系允许能力独立进程运行、独立生命周期管理，但 ReachyMini 代码与 host cell 耦合在一起。
2. **跨进程音频抢占**：如果 speech/TTS 在 host 进程和 node 进程同时存在，两个进程的音频输出会抢占 ReachyMini 的同一个硬件扬声器，导致杂音或无声。

**目标**：将 ReachyMini 所有硬件控制代码移入独立的 `bodies/reachy_mini` app，host cell 侧 TTS 本地合成后通过 `RemotePlayer` 将 PCM 音频经 Zenoh 流发布到 app 进程播放，实现「一个硬件，一个进程」的架构。

## Architecture Overview

```
Host Process                                  App Process (bodies/reachy_mini)
═══════════════                               ═══════════════════════════════

PatchedTTSSpeech (global provider)            AudioMixer → hardware speaker
  │                                                 ▲
  ├─ tts() → real TTS synthesis                     │ push("tts", float32 arr)
  ├─ player() → RemotePlayer                        │
  │               │                                 │
  │               ▼                    Zenoh       │
  │         pub_pcm(chunk) ────────── "audio/pcm" ─→ _on_host_pcm(data)
  │               │                                 │
  │         [rate|ch|PCM int16 LE]          ReachyMiniStreamPlayer
  │                                               │
  └─ new_stream() → TTSSpeechStream         (local hardware playback)
       └─ _play_loop → player.add(chunk)

SpeechChannelModule (host)
  ├── say(chunks__)
  └── __content__
```

**核心思路**：Host 侧 TTS 本地合成音频，RemotePlayer（替代 MiniAudioStreamPlayer）将 PCM 字节发布到 Zenoh `"audio/pcm"` 流；App 侧 AudioMixer 订阅该流，收到后直接 push 到硬件扬声器。全程无 proxy RPC，无 event-loop 调度竞争。

数据流：
1. 文本输入 → PatchedTTSSpeech.new_stream() → TTSSpeechStream
2. Stream 流式收文本 → commit → TTS 合成 → `_play_loop` 取音频 chunk
3. `player.add(chunk)` → RemotePlayer.add() → `transport.pub_pcm(header + pcm_bytes)`
4. Zenoh 传输 → App 侧 `_on_host_pcm(data)` 回调
5. 解包 header → `np.frombuffer` → float32 → `mixer.push("tts", arr)` → 硬件播放
6. `rate=0` 信号 → `mixer.clear("tts")` 清空 TTS buffer

模型输出的三条语音路径不受影响——Speech 契约不变，只是 player 实现从本地播放换成 Zenoh 发布。

## Key Decisions

### 1. App 粒度：单个 `bodies/reachy_mini`

整个 `src/moss_in_reachy_mini/` 做成一个 app。不拆成多个 app，因为 ReachyMini 硬件是单例——拆开反而增加进程间协调复杂度。

### 2. RemotePlayer 放 `src/framework/audio/`

RemotePlayer 是 host cell 侧的 StreamAudioPlayer 实现，不依赖 ReachyMini 硬件，只依赖 MatrixAudioTransport（通过 Zenoh `pub_pcm` 发送 PCM 字节）。和 `PatchedTTSSpeech` 同级，任何 mode 都能通过覆盖 `player_service_provider` 切换。

### 3. RemotePlayer 实现 `StreamAudioPlayer`

- `add(chunk)` 将 TTS 合成的 PCM 音频（float32 → int16 LE）通过 Zenoh `"audio/pcm"` 流发布到 app 进程
- Wire format: `[4 bytes rate (uint32 BE)] [1 byte channels (uint8)] [PCM int16 LE bytes...]`
- `clear()` 发送 `rate=0` 信号通知 app 清空 TTS buffer
- `PatchedTTSSpeechProvider` 从容器取 `StreamAudioPlayer`，只需覆盖 `player_service_provider` 即可切换——Speech 契约完全不动

### 4. `src/framework/` 不动

已验证 framework 层（vision, identity, mindflow, hearing, audio 等）与 ReachyMini 硬件解耦，只依赖 ghoshell_moss 契约。保留为共享库。

### 5. StreamAudioPlayer 实现的四层体系

| 实现 | 位置 | 场景 |
|------|------|------|
| `RemotePlayer` | `src/framework/audio/` | host cell，ReachyMini 在线时——PCM 通过 Zenoh 发布到 app |
| `MiniAudioStreamPlayer` | ghoshell_moss（已存在） | host cell 本地播放，无 ReachyMini 时 |
| `ReachyMiniStreamPlayer` | `bodies/reachy_mini` app | app 侧硬件播放，AudioMixer 输出 |
| `NullPlayer` | ghoshell_moss（已存在） | 无音频能力时 |

Mode 的 `providers.py` 通过 `player_service_provider` 决定 host cell 注入哪个 StreamAudioPlayer 实现。

## Implementation Steps

### Step 1: 创建 `bodies/reachy_mini` app 骨架 ✅

通过 `moss apps create bodies/reachy_mini` 创建 app，`main.py` 包含迁移自 `_bootstrap_reachy_mini` 的全部硬件初始化逻辑。App 通过 `Matrix.discover().run(main)` 启动。

**完成项**：
- `main.py`：`SpeechChannel`(PatchedTTSSpeech + ReachyMiniStreamPlayer) + `reachy_mini` channel(MossInReachyMini.as_channel())
- `pyproject.toml`：`reachy-mini==1.8.0`、`reachy-mini-dances-library==0.2.1`、`scipy==1.17.1`
- 当前 `main.py` 通过 `moss-in-reachy-mini` (editable) import `moss_in_reachy_mini.*`，Step 1b 搬迁后改为本地 import
	- `.env.example`：app 运行时环境变量清单（视觉 3 + 音频 5 + 外部服务 1），覆盖 `MOSS_VISION_*`、`REACHY_MINI_*`、`BILIBILI_SESSDATA`

**产出**：`bodies/reachy_mini` app 可独立启动，MOSS 发现地址 `app/bodies/reachy_mini`。

### Step 1b: 搬迁硬件代码到 app 目录 ✅（可与 Step 2 并行）

将 `src/moss_in_reachy_mini/` 下与 ReachyMini 硬件绑定的代码物理搬迁到 app 根目录，模块平铺（不嵌套 `src/`），使 app 自包含。

**搬迁清单**：所有包平铺在 app 根目录 — `audio/`、`camera/`、`components/`、`moves/`、`state/`、`debug/`、`video/`、`moss.py`、`scripts/`

**保留在 `src/moss_in_reachy_mini/` 的**：
- `channel.py` — host cell 入口（Step 6 清理）
- `video/settings.py` — VideoRecordSettings 配置类型（host configs.py 引用）
- `scripts/enroll_voice.py` — 声纹录入工具（identity console app 引用）

**关键改动**：
- App 内所有模块：`from moss_in_reachy_mini.xxx` → `from xxx`（本地平铺 import）
- App `pyproject.toml`：保留 `moss-in-reachy-mini` 依赖（需要 `framework.*` 共享库）
- 外部引用：`src/framework/vision/.../mediapipe_gesture_backend.py` 的缓存路径字符串 `moss_in_reachy_mini` 无害，不改

**产出**：app 目录自包含所有 ReachyMini 硬件代码，不再 import `moss_in_reachy_mini` 包。

### Step 2: 实现 `RemotePlayer` + `RemotePlayerProvider` **[COMPLETED 2026-07-23]**

> **架构变更（2026-07-23）**：原 `RemoteSpeech`（proxy RPC 转发文本）方案因 `_play_loop` 子任务在 proxy RPC handler 的 event-loop 调度上下文下饥饿而废弃。改为 `RemotePlayer`（Zenoh PCM 流）方案——host 侧 TTS 本地合成，PCM 字节通过 Zenoh 发布，app 侧 AudioMixer 直接订阅播放。

在 `src/framework/audio/remote_player.py` 中实现：

- **`RemotePlayer(StreamAudioPlayer)`**：将 TTS 音频发布到 Zenoh PCM 流
  - `audio_type = AudioFormat.PCM_S16LE`, `channels = 1`, `sample_rate = 16000`
  - `add(chunk, *, audio_type, rate, channels)` → float32→int16 LE 转换 → `transport.pub_pcm(header + pcm_bytes)`
  - `clear()` → 发送 `rate=0` 信号通知 app 清空 TTS buffer
  - `wait_play_done(timeout)` → 根据累计时长估算剩余播放时间
  - `is_playing()` / `is_closed()` / `on_play()` / `on_play_done()`
  - `start()` / `close()` — no-op（Zenoh 连接由 Matrix 管理）
- **`RemotePlayerProvider(Provider[StreamAudioPlayer])`**：从 IoC 拿 Matrix + LoggerItf，创建 MatrixAudioTransport，构造 RemotePlayer
  - `singleton() = True`
  - `factory(con)` → `RemotePlayer(transport=MatrixAudioTransport(matrix=con.force_fetch(Matrix)), logger=con.force_fetch(LoggerItf))`

**Wire format**（Zenoh `"audio/pcm"` key）：
```
[4 bytes rate (uint32 BE)] [1 byte channels (uint8)] [PCM int16 LE bytes...]
rate=0 → clear tts buffer signal
```

**关键设计**：
- `PatchedTTSSpeechProvider.factory()` 从容器取 `StreamAudioPlayer`——只需覆盖 `player_service_provider` 即可切换，Speech 契约零改动
- `RemotePlayer` 不涉及任何 proxy/RPC/event-loop 调度——纯同步 `add()` 发布 Zenoh，无子任务饥饿风险
- App 侧 `_on_host_pcm` 是 Zenoh subscriber 回调（Zenoh 线程），AudioMixer 有 `threading.Lock` 保护，线程安全

**产出**：
- `src/framework/audio/remote_player.py`（~80 行）：RemotePlayer + RemotePlayerProvider
- `src/framework/audio/remote_speech.py` — 已删除（340 行 RemoteSpeech + NullTTS + NullPlayer）
- `src/framework/audio/__init__.py` — 导出 RemotePlayer, RemotePlayerProvider（替换 RemoteSpeech）

### Step 3: 调整 mode 的 providers 和 channels **[COMPLETED 2026-07-23]**

**3a. `providers.py`**（home / show_moshi）：
- 覆盖 `player_service_provider = RemotePlayerProvider()` —— `PatchedTTSSpeechProvider` 从容器取 `StreamAudioPlayer` 时拿到 `RemotePlayer`
- 无需覆盖 `speech_service_provider`，Speech 契约和 PatchedTTSSpeech 完全不变
- show / live_stream：无需覆盖（无机体的 mode 不需要 RemotePlayer）

**3b. `channels.py`**（home / show_moshi / show / live_stream）：
- 移除 `from moss_in_reachy_mini.channel import reachy_mini_chan`
- 移除 `main.import_channels(reachy_mini_chan)`

**3c. App `main.py`（`bodies/reachy_mini`）**：
- 删除 `SpeechChannelModule` ——不再需要 proxy/say/__content__ 命令
- 新增 PCM subscriber：`transport.sub_pcm_callback(_on_host_pcm)` ——解包 wire format，`mixer.push("tts", arr)`
- `_on_host_pcm` 处理 `rate=0` → `mixer.clear("tts")`，正常数据 → `np.frombuffer` → float32 → push

### Step 4: Cache 心跳动态控制 `enable_reachy_mini` **[COMPLETED 2026-07-22]**

删除 `HearingNucleusMeta(enable_reachy_mini=False)` 的硬编码参数，改为运行时读 Matrix Cache 心跳。

**问题**：`show_moshi` mode 无机体，原先通过 `enable_reachy_mini=False` 硬编码关闭 Head CTML + emotion 标签。其他 mode 默认 `True`。这个 bool 是启动时写死的，不灵活。

**方案**：reachy_mini app 写心跳到 Matrix Cache → host cell 的 `HearingNucleus` 组件每调用 `_head_enter/exit()` 和 `_render_bucket()` 时实时读 cache → 动态决定是否发 Head CTML + emotion 标签。

**改动清单**：

| 文件 | 改动 |
|------|------|
| `src/framework/mindflow/hearing_nucleus/arbitration_adapter.py` | `enable_reachy_mini: bool` → `cache: Cache`(必传)；`_head_enter/exit()` 每调 `cache.get("apps/bodies/reachy_mini/online")` |
| `src/framework/mindflow/hearing_nucleus/nucleus.py` | `HearingNucleusMeta.__init__` 删除 `enable_reachy_mini` 参数；`factory()` 内 `Matrix.discover().session.cache` 取 Cache，传给 `BucketReactionPolicy` 和 `HearingNucleus`；`HearingNucleus.__init__` 接受 `cache: Cache` |
| `src/framework/mindflow/hearing_nucleus/policy/reaction/policy.py` | `emotion_chan: str` → `cache: Cache`(必传)；`_render_bucket()` 每调 `cache.get(...)` |
| `.moss_ws/src/MOSS/modes/show_moshi/nuclei.py` | `HearingNucleusMeta(enable_reachy_mini=False)` → `HearingNucleusMeta()` |
| `.moss_ws/apps/bodies/reachy_mini/main.py` | 启动后心跳循环：每 15s `cache.set("apps/bodies/reachy_mini/online", "1", exp=30)`；关闭时 `cache.remove(key)` |
| `tests/hearing/helpers.py`(新增) | `FakeCache`——基于 dict 的 Cache stub |
| 3 个测试文件 | 注入 `FakeCache({"apps/bodies/reachy_mini/online": "1"})` 替代旧参数 |

**关键设计决策**：
- Cache 必传不为 None——host cell 总有 Matrix，总有 Cache
- 运行时读而非启动时读——app 进程随时可能启停，心跳 TTL=30s、刷新间隔=15s 保证实时性
- 无心跳(mode 无机体 / app 未启动) → `cache.get()` 返回 None → Head CTML + emotion 标签均不发，等价旧 `enable_reachy_mini=False`

**运行时行为**：reachy_mini app 存活 → 心跳有效 → host cell 发 Head CTML + emotion 标签。app 退出 → 心跳过期(30s 内) → 自动降级为无机体模式。

**产出**：`enable_reachy_mini` bool 参数全量删除，Cache 心跳成为 reachy_mini 在线的唯一真相源。

### Step 5: 全局 CTML 路径替换 **[COMPLETED 2026-07-22]**

将所有硬编码的 `reachy_mini:` 前缀替换为 `apps.bodies_reachy_mini:`。按优先级：

**CRITICAL（Python 源码，运行时失败）**：
- `src/framework/mindflow/hearing_nucleus/arbitration_adapter.py` — `set_idle` 的 CTML 字符串
- `src/moss_in_reachy_mini/state/waken.py` — 视觉事件中的 CTML
- `src/moss_in_reachy_mini/components/music.py` — `_gen_rich_choreography_prompt` 中的 prompt 文本
- `src/moss_in_reachy_mini/scripts/extract_choreography.py` — 正则表达式

**HIGH（模型指令，输出中断）**：
- 7 个 MODE.md：`home`, `beloved`, `neg`, `aff`, `admirer`, `show`, `live_stream`
- 2 个 YAML prompt 模板：`douyin_live.yml`, `bilibili_live.yml`
- 1 个 Soul.md：`lynn/soul.md`

**MEDIUM（测试/宏文件）**：
- 4 个测试文件中的断言字符串
- 3 个 `.ctml` 宏文件中的舞蹈标签

**注意事项**：
- 其他 channel 如 `<apps.chatroom_chatroom:>`、`<apps.bodies_rgb:>` 已经是正确格式，不要动
- `<xgo:>`、`<jetarm:>` 是独立的硬件 channel，此次不迁移
- `<say>` 是内置命令，路径不变

**产出**：所有 CTML 引用指向正确的 app 路径。

### Step 6: 清理 host cell 残留代码 ✅

- 删除 `src/moss_in_reachy_mini/` 整个目录（`channel.py` + 已被 Step 1b 清空的子目录）
- **configs 搬迁**：`reachy_mini_emotions/`（164 个 json）和 `video_record.yml` 从 `.moss_ws/configs/` → `.moss_ws/apps/bodies/reachy_mini/configs/`，`main.py` 中 `_load_emotions()` 改用 `cell_ws.configs().sub_storage("reachy_mini_emotions")`
- **assets 搬迁**：`appearance.png` 从 `.moss_ws/assets/` → `.moss_ws/apps/bodies/reachy_mini/assets/`
- **app 源码重组**：所有硬件模块（`audio/`、`camera/`、`components/`、`moves/`、`state/`、`video/`、`moss.py`）从 app 根目录移入 `src/` 子目录，`main.py` 所有 import 从 `from audio.mixer` → `from src.audio.mixer`
- **双 workspace 模式**：`main.py` 引入 `ws`(host workspace，共享资源) + `cell_ws`(app workspace，app 专属资源)，所有 app 专属资源（sound、music_cache、appearance、video config/storage）通过 `cell_ws` 访问
- **依赖清理**：从 `pyproject.toml` 移除 `reachy_mini` extra（`reachy-mini` SDK、`opencv-python`、`av`、`librosa`、`scipy`、`pyserial-asyncio`），移除 `pygobject`/`pycairo` 的 `[tool.uv.dependency-metadata]`
- **字符串清理**：全局消除 `moss_in_reachy_mini` 引用（11 个测试文件 import、`enroll_voice.py` docstring、`mediapipe_gesture_backend.py` 缓存路径）

**产出**：`src/moss_in_reachy_mini/` 整个目录删除，host cell 不再持有任何 ReachyMini 硬件代码。App 目录结构规范化（`src/` + `configs/` + `assets/` + `tests/`）。顶层 pyproject.toml 不再声明 ReachyMini 专属依赖。

### Step 7: Live 平台代码迁移到对应 app **[SKIPPED]**

将 `src/framework/apps/live/` 下与平台绑定的代码（`douyin_live.py`、`bilibili_live.py`、`DouyinLiveWebFetcher/`）迁移到对应的 live app 目录，使各 app 自包含其平台依赖。共享的类型和工具（`live_types.py`、`danmu_filter.py`、`live_app_helper.py`、`barrage_classify/`）留在 framework 层。

**当前依赖关系**：

```
src/framework/apps/live/
├── live_types.py          # 共享类型（纯 pydantic，无第三方依赖）
├── danmu_filter.py        # 弹幕过滤器（依赖 live_types）
├── live_app_helper.py     # App 启动样板（依赖 danmu_filter + live_signal_nucleus）
├── barrage_classify/      # 弹幕分类（无外部依赖）
├── DouyinLiveWebFetcher/  # 抖音 WebSocket 抓取器（依赖 betterproto + requests）
├── douyin_live.py         # 抖音直播主类（依赖 DouyinLiveWebFetcher）
└── bilibili_live.py       # B站直播主类（依赖 blivedm）
```

**迁移后结构**：

```
src/framework/apps/live/           # 保留：共享层
├── live_types.py
├── danmu_filter.py
├── live_app_helper.py
├── barrage_classify/
└── live_signal_nucleus/

.moss_ws/apps/live/douyin/         # 抖音 app
├── main.py
├── pyproject.toml                  # betterproto, requests
└── src/
    ├── douyin_live.py
    └── DouyinLiveWebFetcher/

.moss_ws/apps/live/bilibili/       # B站 app
├── main.py
├── pyproject.toml                  # blivedm
└── src/
    └── bilibili_live.py
```

**子步骤**：

**7a. 类型解耦**（前置步骤，确保 bilibili 不依赖 douyin）：
- `live_types.py` 已提取 `DouyinLiveConfig`、`DouyinLiveEventType`、`DouyinLiveEvent`、`DouyinLiveUserHistory`、`DouyinLiveUserAssessment`、`EventBuffer`
- `douyin_live.py`：删除类型定义，改为 `from framework.apps.live.live_types import (...)`
- `bilibili_live.py`：`from framework.apps.live.douyin_live import (...)` → `from framework.apps.live.live_types import (...)`
- `danmu_filter.py`：`from framework.apps.live.douyin_live import (...)` → `from framework.apps.live.live_types import (...)`

**7b. 文件搬迁**：
- `douyin_live.py` + `DouyinLiveWebFetcher/` → `.moss_ws/apps/live/douyin/src/`
- `bilibili_live.py` → `.moss_ws/apps/live/bilibili/src/`
- 更新所有 app `main.py` 的 import 路径

**7c. 创建 live app pyproject.toml**：
- 各 app 添加 `pyproject.toml`，声明其第三方依赖（`betterproto`/`requests`、`blivedm`）
- 通过 `moss-in-reachy-mini` (editable install) 引用 framework 共享层

**7d. 主 pyproject.toml 清理**：
- 移除 `[project.optional-dependencies]` 中的 `douyin_live` 和 `bilibili_live` extra
- 移除 `[tool.uv.dependency-metadata]` 中对应的版本覆盖

**产出**：各 live app 自包含平台依赖，framework 层只保留无第三方依赖的共享代码。主 pyproject.toml 不再声明 live 平台专属依赖。

### Step 8: 端到端验证 **[IN PROGRESS — RemotePlayer 方案待测试]**

**架构变更（2026-07-23）**：原 RemoteSpeech（proxy RPC 转发文本）方案因以下三个相互纠缠的问题废弃：

| 问题 | 根因 | 在新方案中的状态 |
|------|------|-----------------|
| 8a: Proxy 命令解析失败 | DuplexChannelProxy 硬编码 `provider_chan_path=""`，`say` 在子 channel 上查找失败 | **不再适用** — RemotePlayer 不走 proxy RPC |
| 8b: `wait_connected()` 卡死 | 启动时序竞争 + Duplex Channel 握手协议脆弱 | **不再适用** — RemotePlayer 不创建 proxy |
| 8c: ChannelTree 污染崩溃 | RemoteSpeech.start() 传主容器给 proxy.bootstrap() | **不再适用** — RemotePlayer 不涉及 ChannelRuntime |
| 8d: RemoteSpeech 泄露到 App Cell | mode manifest 应用于所有 cell，app 进程也拿到 RemoteSpeech | **不再适用** — `player_service_provider` 覆盖不影响 app（app 不用 IoC 拿 StreamAudioPlayer） |

**RemotePlayer 方案为什么避免这些问题**：
- RemotePlayer 是纯 `StreamAudioPlayer` 实现——不涉及 DuplexChannel/Proxy/RPC/ChannelTree
- `add()` 方法是同步的：float32→int16 LE 转换 → `transport.pub_pcm()` → 立即返回
- Zenoh `pub_pcm` / `sub_pcm_callback` 使用已有的 `MatrixAudioTransport`，与 Duplex Channel 协议无关
- `player_service_provider` 是 host cell 专属的 IoC 绑定——app 进程不需要也不应该从 IoC 拿 StreamAudioPlayer

**待测项**：
- [ ] Host 进程启动 → RemotePlayer 初始化 → Zenoh pub ready
- [ ] App 进程启动 → PCM subscriber 就绪 → AudioMixer ready
- [ ] 端到端：文本输入 → TTS 合成 → PCM 通过 Zenoh 传输 → AudioMixer 播放
- [ ] `rate=0` clear 信号正确清空 app 侧 TTS buffer
- [ ] show_moshi（无机体 mode）无 RemotePlayer 时不报错
- [ ] 多段文本连续输入不卡顿、不丢音频

**数据流（RemotePlayer 架构）**：

```
用户输入 → _content_partial → speech.is_running() → new_stream()
→ TTSSpeechStream._feed(feed+commit) → TTS 合成
→ _play_loop → player.add(chunk) → RemotePlayer.add()
→ transport.pub_pcm(header + pcm_bytes) → Zenoh "audio/pcm"
→ App _on_host_pcm(data) → unpack header → np.frombuffer → float32
→ mixer.push("tts", arr) → ReachyMiniStreamPlayer → 硬件扬声器
```

### Step 9: 项目更名为 `lynn-project` ✅

Step 6 清理后，`src/moss_in_reachy_mini/` 已删除，项目本质上是 Lynn ghost 的 MOSS workspace。更名为 `lynn-project` 反映这个事实。

**完成项**：
- 根 `pyproject.toml`：`name = "lynn-project"`
- 所有 10 个 app `pyproject.toml`：依赖引用 `moss-in-reachy-mini` → `lynn-project`
- 脚本 docstring：7 个脚本的 `python -m moss_in_reachy_mini.scripts.X` → `python -m scripts.X`
- 源码注释：`recorder_worker.py` 路径注释更新
- CLAUDE.md：`ai_eye`/`gomoku` 依赖描述更新
- `.ai_partners/` 历史 feature 文档：不更新（历史记录，保持原样）

**不需要改的**：
- `src/framework/` — 共享库，包名不变
- `.moss_ws/apps/` — app 路径体系不变
- `.moss_ws/src/MOSS/` — MOSS manifests 路径不变

## Dependencies Between Steps

```
Step 1 (app 骨架) ✅
  ├── Step 1b (代码搬迁) ✅
  └── Step 2 (RemotePlayer) ✅
        └── Step 3 (providers/channels 调整) ✅
              ├── Step 4 (Cache 心跳) ✅ (依赖 Step 5 CTML 路径)
              └── Step 5 (CTML 全局替换) ✅
                    └── Step 6 (清理残留) ✅
                          ├── Step 7 (Live 平台代码迁移) [SKIPPED]
                          └── Step 8 (E2E 验证) [IN PROGRESS]
                                ├── Step 9 (项目改名) ✅
                                └── Step 10 (Vision-Identity 解耦) ✅
```

Step 1b 和 Step 2 可并行。Step 3 和 Step 5 可并行。Step 4(Cache 心跳)独立于 Step 3，但依赖 Step 5(CTML 路径与 Cache key 一致)。Step 6、7、8、9 必须串行在最后。

## Implementation Notes

- ZenohProxyChannel 的获取参考 `.moss_ws/apps/_system_tests/proxy_channel_case/main.py`
- RemotePlayer 的 Wire format：`[4B rate(BE)] [1B channels] [PCM int16 LE...]`，`rate=0` 表示 clear 信号
- `PatchedTTSSpeechProvider` 从 IoC 拿 `StreamAudioPlayer`——覆盖 `player_service_provider` 即可切换为 RemotePlayer，Speech 契约零改动
- App 侧 `_on_host_pcm` 是 Zenoh subscriber 回调，AudioMixer 有 `threading.Lock` 保护，线程安全
- ReachyMini 的 `__init__` 和 `__exit__` 有连接/断开 WiFi 的副作用，app 生命周期管理需注意

## Appendix A: Key File Index

分身无需 grep 探索代码库，以下路径直接定位到需要读/改的文件。

| 文件 | 用途 |
|------|------|
| `src/moss_in_reachy_mini/channel.py` | 当前 host cell 入口：`_bootstrap_reachy_mini` + `reachy_mini_chan`，Step 1 要搬走 |
| `src/moss_in_reachy_mini/moss.py` | `MossInReachyMini.as_channel()` 状态机组装，Step 1 复用 |
| `src/moss_in_reachy_mini/audio/player.py` | `ReachyMiniStreamPlayer`，Step 1 在 app 内使用 |
| `src/moss_in_reachy_mini/audio/mixer.py` | `AudioMixer`，单输出音频混音器 |
| `src/moss_in_reachy_mini/audio/file_player.py` | `ReachyMiniAudioFilePlayer`，音乐播放 |
| `src/moss_in_reachy_mini/state/waken.py` | WakenState：含硬编码 CTML 字符串（Step 4 要改） |
| `src/framework/audio/patched_tts_speech.py` | `PatchedTTSSpeech` + `PatchedTTSSpeechProvider`：当前 host cell 的 Speech IoC 实现 |
| `src/framework/audio/__init__.py` | framework audio 包的导出 |
| `.venv/lib/python3.12/site-packages/ghoshell_moss/contracts/speech.py` | **Speech 契约接口**：`Speech`、`TTSSpeech`、`SpeechStream`、`StreamAudioPlayer`、`TTS`、`TTSBatch` |
| `.venv/lib/python3.12/site-packages/ghoshell_moss/channels/speech_channel.py` | `SpeechChannel`：将 Speech 实例封装为 Channel |
| `.venv/lib/python3.12/site-packages/ghoshell_moss/core/speech/speech_module.py` | `SpeechChannelModule` + `build_content_command` + `build_say_command` |
| `.venv/lib/python3.12/site-packages/ghoshell_moss/core/speech/stream_tts_speech.py` | `BaseTTSSpeech` + `TTSSpeechStream`：当前 host cell 的 Speech 实现 |
| `.venv/lib/python3.12/site-packages/ghoshell_moss/core/ctml/shell/ctml_shell.py` | `CTMLShell._speech_context_manager()`：如何把 Speech 注入 IoC 容器 |
| `.venv/lib/python3.12/site-packages/ghoshell_moss/core/speech/null.py` | `NullSpeech`：零依赖 dummy |
| `.moss_ws/apps/_system_tests/proxy_channel_case/main.py` | **关键参考**：`matrix.channel_proxy()` + `proxy.bootstrap()` 用法 |
| `.moss_ws/apps/_system_tests/provide_channel_case/main.py` | **关键参考**：`matrix.provide_channel(channel)` 用法 |
| `.moss_ws/apps/tools/audio_player/main.py` | 简单 app 结构参考：`async def main(matrix: Matrix)` 入口 |
| `.moss_ws/src/MOSS/manifests/providers.py` | 全局 IoC Provider 声明 |
| `.moss_ws/src/MOSS/modes/home/channels.py` | home mode 的 channels（Step 3 已移除 reachy_mini_chan） |
| `.moss_ws/src/MOSS/modes/show_moshi/channels.py` | show_moshi mode 的 channels |
| `.moss_ws/src/MOSS/modes/home/providers.py` | home mode 的 providers（继承全局） |
| `.moss_ws/src/MOSS/modes/show_moshi/providers.py` | show_moshi mode 的 providers |
| `pyproject.toml` | 项目依赖，含 `[project.optional-dependencies]` 的 `reachy_mini` extra |

## Appendix B: Speech 契约接口速查

以下是从 `ghoshell_moss.contracts.speech` 摘录的关键抽象方法。供实现 Speech/StreamAudioPlayer 等组件时参考。

### Speech (ABC)
```python
class Speech(ABC):
    @abstractmethod
    def new_stream(self, *, batch_id: Optional[str] = None) -> SpeechStream: ...
    @abstractmethod
    def is_running(self) -> bool: ...
    @abstractmethod
    async def clear(self) -> list[str]: ...
    @abstractmethod
    async def start(self) -> None: ...
    @abstractmethod
    async def close(self) -> None: ...
    @abstractmethod
    async def wait_closed(self) -> None: ...
```

### TTSSpeech(Speech, ABC) — PatchedTTSSpeech 实现了这个
```python
class TTSSpeech(Speech, ABC):
    @abstractmethod
    def tts(self) -> TTS: ...
    @abstractmethod
    def player(self) -> StreamAudioPlayer: ...
    @abstractmethod
    def new_tts_stream(self, batch: TTSBatch) -> SpeechStream: ...
```

### SpeechStream(ABC) — TTSSpeechStream 实现了这个
```python
class SpeechStream(ABC):
    def __init__(self, id: str, cmd_task=None, committed=False): ...
    def feed(self, text: str, *, complete: bool = False) -> None: ...  # 非抽象，调用 _buffer
    def commit(self) -> None: ...  # 非抽象，调用 _commit
    @abstractmethod
    async def fail(self, err: Exception) -> None: ...
    @abstractmethod
    def _buffer(self, text: str) -> None: ...
    @abstractmethod
    def _commit(self) -> None: ...
    @abstractmethod
    def buffered(self) -> str: ...
    @abstractmethod
    async def wait_played(self) -> None: ...
    @abstractmethod
    async def start_synthesis(self) -> None: ...
    @abstractmethod
    async def start_play(self) -> Self: ...
    @abstractmethod
    async def close(self): ...
    @abstractmethod
    def is_closed(self) -> bool: ...
    @abstractmethod
    def close_sync(self) -> None: ...
    async def say(self) -> None: ...    # 非抽象：依次调 start_synthesis → start_play → wait_played
    async def speak(self, chunks__) -> None: ...  # 非抽象：完整生命周期
```

### TTS(ABC) — PatchedTTSSpeech.tts() 返回真实 TTS 实例
```python
class TTS(ABC):
    @abstractmethod
    def new_batch(self, batch_id="", *, callback=None, tone=None, voice=None) -> TTSBatch: ...
    @abstractmethod
    async def clear(self) -> None: ...
    @abstractmethod
    def get_info(self) -> TTSInfo: ...
    @abstractmethod
    def use_tone(self, config_key: str) -> None: ...
    @abstractmethod
    def current_tone(self) -> str: ...
    @abstractmethod
    def set_voice(self, config: dict) -> None: ...
    @abstractmethod
    def get_voice(self) -> dict: ...
    @abstractmethod
    async def start(self) -> None: ...
    @abstractmethod
    async def close(self) -> None: ...
```

### StreamAudioPlayer(ABC) — RemotePlayer / MiniAudioStreamPlayer 实现了这个
```python
class StreamAudioPlayer(ABC):
    audio_type: AudioFormat
    channels: int
    sample_rate: int
    @abstractmethod
    async def start(self) -> None: ...
    @abstractmethod
    async def close(self) -> None: ...
    @abstractmethod
    async def clear(self) -> None: ...
    @abstractmethod
    def add(self, chunk: np.ndarray, *, audio_type, rate, channels=1) -> float: ...
    @abstractmethod
    async def wait_play_done(self, timeout=None) -> None: ...
    @abstractmethod
    def is_playing(self) -> bool: ...
    @abstractmethod
    def is_closed(self) -> bool: ...
    @abstractmethod
    def on_play(self, callback) -> None: ...
    @abstractmethod
    def on_play_done(self, callback) -> None: ...
```

## Appendix C: 关键代码模式

### C1. App 入口范式

参考 `.moss_ws/apps/tools/audio_player/main.py`：
```python
from ghoshell_moss.core.blueprint.matrix import Matrix

async def main(matrix: Matrix) -> None:
    # 1. 初始化硬件/资源
    # 2. 构建 channel
    channel = new_channel(name="xxx", description="...")
    # 3. 注册命令
    @channel.build.command()
    async def my_command(...) -> ...: ...
    # 4. 暴露 channel 到 Matrix
    await matrix.provide_channel(channel)
    # 5. 保持存活
    await asyncio.Event().wait()

if __name__ == "__main__":
    Matrix.discover().run(main)
```

### C2. Channel Proxy 范式（host cell 调用 app 的 channel）

**已知陷阱**：`matrix.channel_proxy(address, name="xxx")` 的 `name` 参数只是 proxy 本地名字，不影响远端路由。`DuplexChannelProxy.materialize()` 硬编码 `provider_chan_path=""`（`proxy.py:970`），proxy **始终连接远端 ROOT channel**。如果目标命令在子 channel 上（如 `speech:say`），`get_own_command("say")` 会在 root meta 中查找失败。

两种解法：
- **方案 A**（推荐）：把命令直接注册到 root channel，不做子 channel 嵌套
- **方案 B**：用全限定名 `get_own_command("speech:say")` 指定子 channel 路径

```python
proxy = matrix.channel_proxy(
    "apps/bodies/reachy_mini",       # app 的 Matrix 地址
    name="speech",                    # proxy 本地名字（不影响远端路由！）
    only_allowed_in_host_cell=False   # app 不在 host cell 时必须 False
)
async with proxy.bootstrap(matrix.container) as runtime:
    await runtime.wait_connected()
    cmd = runtime.get_own_command("say")  # 只在 root channel 上查找！
    await cmd(chunks__="hello")
```

### C3. IoC Provider 范式

参考 `src/framework/audio/remote_player.py`：
```python
from ghoshell_container import INSTANCE, IoCContainer, Provider
from ghoshell_moss.contracts.speech import StreamAudioPlayer
from ghoshell_moss.host.speech.capture.matrix_audio_transport import MatrixAudioTransport

class RemotePlayerProvider(Provider[StreamAudioPlayer]):
    def singleton(self) -> bool:
        return True  # 单例

    def factory(self, con: IoCContainer) -> INSTANCE:
        matrix = con.force_fetch(Matrix)
        logger = con.force_fetch(LoggerItf)
        transport = MatrixAudioTransport(matrix=matrix)
        return RemotePlayer(transport=transport, logger=logger)
```

Mode 的 `providers.py` 中声明：
```python
from MOSS.manifests.providers import *
from framework.audio.remote_player import RemotePlayerProvider
player_service_provider = RemotePlayerProvider()  # 覆盖全局 AudioPlayerProvider
```

### C4. CTMLShell 如何拿到 Speech

`CTMLShell._speech_context_manager()` 的流程：
1. 如果 shell 构造时传入了 `speech` 参数 → `container.set(Speech, speech)`
2. 否则 → `container.get(Speech)` 尝试从 IoC 获取
3. 如果都没有 → `NullSpeech()`
4. 用拿到的 speech 构建 `__content__` 命令，注册到 main channel
5. `await speech.start()`

所以只要 IoC 容器里有 `Provider[Speech]`，CTMLShell 就能自动拿到 PatchedTTSSpeech（全局 provider）。Speech 契约不变，只是 player 实现不同。

### C5. SpeechChannelModule 如何决定注册哪些命令

`SpeechChannelModule.on_startup()` 的流程：
```python
self._speech = CommandUtil.get_contract(Speech)  # 从 IoC 拿
if self._register_content:
    cmd = factory.build_content_command()  # 注册 __content__
if isinstance(self._speech, TTSSpeech):
    cmd = factory.build_say_command()      # 注册 say（<say> 标签）
```

RemotePlayer 方案中，host cell 侧 PatchedTTSSpeech（TTSSpeech 实现）不变 → `<say>` 标签和 `__content__` 均保持可用。App 侧不再需要 SpeechChannelModule，改为 PCM subscriber。

## Appendix D: Speech 数据流（RemotePlayer 架构）

CTMLShell 启动时的 speech 装配链（不变）：

```
CTMLShell.__init__(speech=speech)          # speech 参数可选，None 则从 IoC 取
  └── _speech_context_manager() 启动时:
        1. if self._speech → container.set(Speech, self._speech)
           else → speech = container.get(Speech) or NullSpeech()
        2. content_cmd = build_content_command(self._speech)
           → 生成 __content__ 魔法命令（路径 A）
        3. self.main_channel.build.add_command(content_cmd)
        4. await self._speech.start()
        ...
        5. finally: await self._speech.close()

SpeechChannelModule.on_startup() 中:
        1. self._speech = CommandUtil.get_contract(Speech)
        2. if self._register_content: build_content_command(self._speech)
        3. if isinstance(self._speech, TTSSpeech): build_say_command()  # say 命令（路径 B）
```

**与旧方案的关键区别**：Speech 契约和 PatchedTTSSpeech 完全不动。唯一变化是 `PatchedTTSSpeechProvider.factory()` 从容器拿 `StreamAudioPlayer` 时——若 mode 覆盖了 `player_service_provider = RemotePlayerProvider()`，则拿到 RemotePlayer（PCM → Zenoh）；否则拿到 MiniAudioStreamPlayer（本地播放）。

App 侧不再走 SpeechChannelModule/Speech 契约。改为 Zenoh PCM subscriber → AudioMixer.push() → ReachyMiniStreamPlayer。

## Appendix E: 已知陷阱

1. **Wire format 字节序**：RemotePlayer 使用 `struct.pack(">IB", rate, channels)` 生成 header——rate 是 uint32 big-endian，channels 是 uint8。App 侧必须对称解析：`struct.unpack(">IB", data[:5])`。

2. **ReachyMini 构造函数有副作用**：`ReachyMini(log_level="WARNING")` 内部连接机器人 WiFi。App 启动时初始化，退出时必须 `mini.__exit__()` 断开。app 的 `main()` 用 try/finally 包裹。

3. **AudioMixer 线程安全**：`_on_host_pcm` 在 Zenoh subscriber 线程中调用，AudioMixer 使用 `threading.Lock` 保护 `push()` / `clear()`。确保不在 asyncio 事件循环中 block。

4. **RemotePlayer.is_playing() 用估算时长**：`add()` 通过累计音频时长估算 `_estimated_end_time`，不查询真实硬件状态。在多段连续播放时足够准确，但依赖 `add()` 被按时调用。

5. **PatchedTTSSpeechProvider 的透明性**：Provider 从容器取 `StreamAudioPlayer`——全局默认是 `AudioPlayerProvider` → `MiniAudioStreamPlayer`。Mode 只需覆盖 `player_service_provider`，PatchedTTSSpeech 本身零改动。不要覆盖 `speech_service_provider`（那会绕过全局 PatchedTTSSpeechProvider）。

6. **Mode manifest 作用域**：mode providers 应用于所有 cell（host + app）。`player_service_provider` 在 app cell 中无害（app 不从 IoC 拿 StreamAudioPlayer），但 `speech_service_provider` 覆盖会污染 app cell（导致 SpeechChannelModule 拿到错误实现）——这是旧 RemoteSpeech 方案的 8d 问题根因。

7. **App 侧不再需要 SpeechChannelModule**：App 进程没有 CTMLShell，不需要 `__content__` 和 `say` 命令。PCM subscriber 直接对接 AudioMixer，不经过 Speech 契约。

## Appendix F: Duplex Channel 协议深度分析（Step 8 调研笔记）

### F1. 核心结构

```
DuplexChannelProxy (proxy.py:922)
  └── materialize(container)  (proxy.py:956)
        ├── DuplexChannelContext(name, connection, container)  (proxy.py:63)
        │     ├── root_name = name        # proxy 本地名字
        │     ├── remote_root_name = ""   # 远端 root channel 名字（meta sync 后填充）
        │     ├── provider_meta_map = {}  # 远端上传的所有 channel metas
        │     ├── _connected_event        # wait_connected() 等待此事件
        │     └── connection_id           # 会话 ID，每次重连更换
        └── DuplexChannelRuntime(provider_chan_path="")  (proxy.py:968)
              # provider_chan_path 硬编码为 "" → 始终连接远端 ROOT channel
```

### F2. 握手协议完整时序

```
Proxy (_main_receiving_loop)              Provider (_consume_proxy_event_loop)
─────────────────────────────              ─────────────────────────────────────
                                           connection_id = None
                                           → _sync_connection(new=True)
                                           → 发 CreateSessionEvent(id=UUID1)

发 ReconnectSessionEvent(id="")  ──Zenoh──→ 收 ReconnectSessionEvent
  (在 provider 订阅就绪前发出，丢失)           "" != UUID1 → clear → _sync_connection
                                             → 发 CreateSessionEvent(id=UUID2)

收 CreateSessionEvent(UUID2)  ←──Zenoh───
  UUID2 != "" → clear → store UUID2
  → 发 SessionCreatedEvent(UUID2) ──Zenoh──→ 收 SessionCreatedEvent(UUID2)
                                             UUID2 == UUID2 → meta sync!
                                               → _handle_sync_channel_meta()
                                               → refresh_all() + metas()
                                               → 发 ChannelMetaUpdateEvent
                                                 (metas + root_chan name)

收 ChannelMetaUpdateEvent  ←──Zenoh───
  → _handle_update_channel_meta()
    → 填充 provider_meta_map
    → 重命名 root meta: meta.name = self.root_name
    → finally: _connected_event.set()  ← wait_connected() 解锁！
```

### F3. 关键代码位置

| 文件 | 行号 | 内容 |
|------|------|------|
| `proxy.py` | 63-98 | `DuplexChannelContext.__init__`: root_name, remote_root_name, _connected_event |
| `proxy.py` | 211-224 | `DuplexChannelContext.start()`: 启动 connection + _main task |
| `proxy.py` | 226-227 | `wait_connected()`: 等待 `_connected_event` |
| `proxy.py` | 276-310 | `_main()`: 创建 receiving_task，异常时 finally 调 `_clear_connection_status()` |
| `proxy.py` | 350-432 | `_main_receiving_loop()`: 连接检查 → 发 ReconnectSessionEvent → 收事件循环 |
| `proxy.py` | 401-411 | 处理 `CreateSessionEvent`: 存 connection_id → 发 SessionCreatedEvent |
| `proxy.py` | 412-414 | 处理 `ChannelMetaUpdateEvent`: 调 `_handle_update_channel_meta()` |
| `proxy.py` | 544-580 | `_handle_update_channel_meta()`: 填充 metas → finally: `_connected_event.set()` |
| `proxy.py` | 534-542 | `_send_sync_meta_event()`: 发送 SyncChannelMetasEvent（由 refresh_meta 触发） |
| `proxy.py` | 956-974 | `DuplexChannelProxy.materialize()`: 硬编码 `provider_chan_path=""` |
| `proxy.py` | 842-854 | `get_own_command()`: `split_unique_name → get_meta(path) → 查找 command` |
| `provider.py` | 418-489 | `_consume_proxy_event_loop()`: 主循环——无 connection_id 则主动创建 session |
| `provider.py` | 447-459 | 处理 `SessionCreatedEvent`: 匹配 connection_id → 主动触发 meta sync |
| `provider.py` | 620-635 | `_handle_sync_channel_meta()`: refresh_all → metas → 发 ChannelMetaUpdateEvent |
| `provider.py` | 369-390 | `_sync_connection()`: 生成 connection_id → 发 CreateSessionEvent |
| `_proxy.py` | 144-170 | `ZenohProxyConnection.start()`: publisher + liveness token + subscriber |
| `_provider.py` | 155-175 | `ZenohProviderConnection.start()`: publisher + liveness token + subscriber |
| `_utils.py` | 23-56 | `NodeChannelBridgeExpr`: 生成 Zenoh key expressions |

### F4. `_disconnected_event` 初始状态陷阱

```python
# proxy.py _proxy.py:50
self._disconnected_event = threading.Event()  # 初始 unset (False)

# proxy.py _proxy.py:138-139
def is_connected(self) -> bool:
    return not self.is_closed() and not self._disconnected_event.is_set()
    # 初始: True and not False → True  ← 即使 provider liveness 未到达也返回 True！
```

`_disconnected_event` 只在收到 provider liveness PUT 时 clear（已 unset），或 DELETE 时 set。provider 未启动时，proxy 误以为已连接，发送 `ReconnectSessionEvent`（丢失），然后进入 recv 循环。

### F5. 修复方向

**8a（命令解析）**：方案 A — 把 `say` 注册到 root channel（`moss.as_channel()`），删除 speech 子 channel 嵌套。这样 `provider_chan_path=""` 在 root meta 中就能找到 "say"。

**8b（连接卡死）**：诊断优先。建议在以下位置加日志：
- `proxy.py:379` — `send_event_model_to_provider(ReconnectSessionEvent())` 前后
- `proxy.py:401` — 收到 `CreateSessionEvent` 时
- `proxy.py:412` — 收到 `ChannelMetaUpdateEvent` 时
- `provider.py:449` — 收到 `SessionCreatedEvent` 并触发 meta sync 时
- `provider.py:620` — `_handle_sync_channel_meta` 进入和异常时

### Step 10: Vision-Identity 解耦 & Vision 独立 App [COMPLETED 2026-07-23]

> 详细方案见 [STEP_10_VISION_IDENTITY_DECOUPLING.md](STEP_10_VISION_IDENTITY_DECOUPLING.md)。

**一句话**：ONNX 视觉模型做成独立 `apps/utility/vision_infer/` App，通过 aiohttp HTTP（`GET /health` + `POST /detect?face=0|1&gesture=0|1`）对外提供人脸检测+手势识别服务；引入 `face_id` 匿名标识符解耦 vision 与 identity；ReachyMini app 通过 HTTP client 调 vision_infer，取帧与检测双频率解耦（`capture_fps`/`detect_fps`）。vision_infer 未部署时优雅降级。

**实施摘要**：

**vision_infer App（新建）**：
- `apps/utility/vision_infer/` — 独立 App，aiohttp HTTP server，加载 ONNX 模型（insightface + mediapipe）全局一次
- `main.py`：`GET /health` + `POST /detect?face=0|1&gesture=0|1` 按需开关检测项；logger 从 `matrix.container.force_fetch(LoggerItf)` 获取，非自定
- `src/engine.py`：VisionEngine 封装 insightface + mediapipe 推理；`detect()` 接受 `detect_face`/`detect_gesture` 参数按需跳过；`logger` 构造函数注入
- `src/gallery/anonymous_face_matcher.py`：embedding→face_id LRU 池；`logger` 注入；`RLock` 防死锁（`bind`→`_persist` 重入）；`match()` 全量持锁防读写竞态
- `src/settings.py`：`VisionInferSettings(ConfigType)` — port/host 配置（`vision_infer.yml`）
- `src/backends/`：face (insightface/yolo_mobileface) + gesture (yolo/mediapipe) 后端；`__init__.py` 去 eager import 避免轻量引用触发 ML 依赖链
- `scripts/`：`train_face.py`、`compare_face_backends.py`、`gesture_cli.py` 从 reachy_mini 迁移
- `pyproject.toml`：pdm build 配置 + `[project.optional-dependencies] dev`(pytest)；版本锁定 ML 依赖
- `.python-version`：3.12（与根目录一致）
- `tests/`：23 单测全绿（18 AnonymousFaceMatcher match/bind/unbind/LRU/持久化/并发 + 5 VisionInferSettings）
- **模型文件**：全部 9 个模型（3 ONNX + 5 insightface buffalo_m + gesture_recognizer.task）从 host workspace 和 `~/.cache` 迁入 `runtime/models/vision/`
- **零 framework 依赖** — HTTP API 是唯一契约

**ReachyMini App 改造**：
- `src/vision/perceiver.py`：完全重写为 HTTP 客户端模式。构造函数从 `(source, matcher, binder, face_backend, gesture_backend)` 简化为 `(source, binder, vision_endpoint, capture_fps, detect_fps)`。**双频解耦**：`capture_fps`（30Hz）只取帧更新 `_latest.image`，`detect_fps`（5Hz）才调 vision_infer HTTP，不检测时复用缓存的 positions/hands。FaceTracker 保持不变（纯逻辑，~340 行）
- `src/vision/settings.py`：`VisionSettings(ConfigType)` — endpoint 配置（`vision.yml`）
- `src/vision/base.py`：移除 `FaceMatcher` ABC 和 `extract_embedding` 方法
- `src/vision/models.py`：添加本地 `HandGesture` dataclass（原从 framework 导入）
- `src/vision/person_binder_client.py`：从 framework/identity 移回 app，纯 Cache reader，零 framework 依赖
- `src/vision/null.py`：NullPerceiver 适配新接口
- `src/components/vision.py`：import 路径更新
- `main.py`：vision 初始化完全重写——删除了 face_backend、gesture_backend、AnonymousFaceMatcher 的 framework import，改为 `Perceiver(source, binder, vision_endpoint)` + `PersonBinderClient(cache)`
- `pyproject.toml`：移除 `moss-in-reachy-mini[vision_dev]` → `moss-in-reachy-mini`（不再依赖 ONNX 重依赖）

**Framework 层清理**：
- `src/framework/identity/person_binder_client.py`：删除（已移入 app）
- `src/framework/identity/__init__.py`：移除 PersonBinderClient 导出
- `src/framework/vision/`：整个目录已在之前会话删除
- `src/framework/identity/attribution/voiceprint_store.py`：修正过时的 docstring（不再引用 framework.vision）

**测试适配**：
- 所有 `from framework.vision.` → `from vision.`（batch sed）
- `test_face_tracker_multi.py`：`import framework.vision.perceiver as pv` → `import vision.perceiver as pv`
- 不兼容的测试（mock_backends.py、test_perceiver.py）已删除
- 保留的测试（FaceTracker、PresenceDetector）与新架构兼容

**ConfigStore 规范化**：
- vision_infer：`YamlConfigStore.get_or_create(VisionInferSettings())` → 读 `vision_infer.yml`
- reachy_mini：`YamlConfigStore.get_or_create(VisionSettings())` → 读 `vision.yml`
- 两 App 均使用 ConfigType 体系，无 raw dict 访问

**后置清理（2026-07-23）**：

- **PersonBinderClient**：`cache` 参数加 `Cache` 类型标注；`logger` 改为构造函数注入（`logging.Logger | None`，默认 `None` 走 fallback），去掉模块级 `logger = logging.getLogger(__name__)`
- **main.py vision 初始化收敛**：三个散落的 None 检查（`face_perceiver is None` / `binder is None` / `binder is not None`）合并为 `_init_vision()` 单决策点，返回 `(perceiver, head_tracker, vision)`。消除了 `binder is None` fallback 总是创建空 PersonBinderClient、`binder is not None` 永远为 True 导致 Vision 在视觉关闭时仍被创建的 bug
- **`MOSS_VISION_MODELS_ENABLED` → `MOSS_VISION_ENABLED`**：去掉过时的 `_MODELS`（Perceiver 已是 HTTP client 不再加载模型）
- **视觉 env var → YAML config**：
  - `VisionSettings`(reachy_mini) 新增 `enabled`/`debug_ui`/`debug_port`；`main.py` 删除 `_vision_enabled()`/`_vision_debug_ui_enabled()`/`_vision_debug_port()` 三个 helper + `import os`
  - `VisionInferSettings`(vision_infer) 新增 `face_backend`/`gesture_backend`/`model_format`；`main.py` 从 YAML 读值后 `os.environ` 桥接到 factory/model_store 链路
  - `configs/vision.yml` 和 `configs/vision_infer.yml` 已补全所有字段及注释
- **`.env.example` 作用域清理**：
  - workspace `.moss_ws/.env` / `.env.example`：移除全部 6 个视觉 env var
  - `reachy_mini/.env.example`：移除视觉 section，注记指向 `configs/vision.yml`
  - `vision_infer/.env.example`：整个文件删除（无 env var，全部进 YAML）

**真机实测（2026-07-23）**：vision_infer 进程正常启动，debug UI（MJPEG 视频流 + 标注）展示正常。待测：人脸录入流程、人脸跟踪（FaceTracker）、vision_infer detect 接口端到端响应。

## Dependencies Between Steps (Updated)

```
Step 1 (app 骨架) ✅
  ├── Step 1b (代码搬迁) ✅
  └── Step 2 (RemotePlayer) ✅
        └── Step 3 (providers/channels 调整) ✅
              ├── Step 4 (Cache 心跳) ✅ (依赖 Step 5 CTML 路径)
              └── Step 5 (CTML 全局替换) ✅
                    └── Step 6 (清理残留) ✅
                          ├── Step 7 (Live 平台代码迁移) [SKIPPED]
                          └── Step 8 (E2E 验证) [IN PROGRESS]
                                ├── Step 9 (项目改名) ✅
                                └── Step 10 (Vision-Identity 解耦) ✅
```

## Appendix G: Vision-Identity 解耦关键设计决策

详见 [STEP_10_VISION_IDENTITY_DECOUPLING.md](STEP_10_VISION_IDENTITY_DECOUPLING.md) 第 1-3 节。

## Appendix H: RemoteSpeech ChannelTree 污染根因分析（2026-07-23）[历史参考]

> **注意**：RemoteSpeech 已于 2026-07-23 删除，替换为 RemotePlayer 方案。本章节保留作为 DuplexChannelProxy 与 IoC 容器交互陷阱的历史参考。

### H1. 症状

home mode 下，REPL 中输入任意文本（如 `hello world`）触发崩溃：

```
AttributeError: 'function' object has no attribute 'name'
```

调用栈：`CommandTask.caller_name()` → `self.meta.name`，其中 `self.meta` 不是 `CommandMeta` 而是 Python 函数对象。

注释掉 `home/providers.py` 中的 `speech_service_provider = RemoteSpeechProvider()` 后问题消失。

### H2. 根因

**CTMLShell 启动顺序**（`ctml_shell.py:219-222`）：

```python
def _bootstrap_stacks(self):
    yield self._ioc_context_manager          # Step 1: IoC 容器初始化
    yield self._speech_context_manager        # Step 2: speech.start() ← RemoteSpeech
    yield self._runtime_context_manager       # Step 3: main_runtime.start()
```

**Step 2** 调用 `CTMLShell._speech_context_manager()` → `RemoteSpeech.start()`：

```python
async def start(self) -> None:
    self._proxy_ctx = self._proxy.bootstrap(self._container)  # ← 传入了主容器！
    self._runtime = await self._proxy_ctx.__aenter__()
    ...
```

**关键链路**：`bootstrap(container)` → `materialize(container)` → `AbsChannelRuntime.__init__(container=container)` → `start()` → `_ensure_channel_tree_binding_ctx`（`_base_channel_runtime.py:602-614`）：

```python
async def _ensure_channel_tree_binding_ctx(self):
    if self._tree is None:
        _tree = self._container.get(ChannelTree)     # 主容器里还没有 tree → None
        if _tree is None:
            _tree = BaseChannelTree(self, self._container)  # ← 以 DuplexChannelRuntime 为 main!
            self.container.set(BaseChannelTree, _tree)
            self.container.set(ChannelTree, _tree)    # ← 注册到主容器！
        self._tree = _tree
```

此时 Step 2（`_speech_context_manager`）还没结束，Step 3（`_runtime_context_manager`）还没开始。主容器的 `ChannelTree` 被 **DuplexChannelRuntime**（proxy runtime）抢先创建并注册，`main` 指向错误的 runtime。

**Step 3** 启动主 channel runtime 时，`_ensure_channel_tree_binding_ctx` 从主容器拿到被污染的 tree（`main` 是 DuplexChannelRuntime，不是主 runtime）。channel tree 状态异常导致命令解析路径出错，最终触发 `set_command` bug（`self.meta = command.meta` 赋值方法而非调用 `command.meta()`）。

### H3. 修复

`remote_speech.py:297`：

```python
# Before（bug）:
self._proxy_ctx = self._proxy.bootstrap(self._container)

# After（fix）:
self._proxy_ctx = self._proxy.bootstrap()
```

`bootstrap()` 内部 `container is None` 时自动创建隔离容器（`Container(name="channel/...")`），proxy runtime 的 `_ensure_channel_tree_binding_ctx` 将 tree 注册到**隔离容器**，不污染主容器。

同时移除 `RemoteSpeech.__init__` 中不再需要的 `container` 参数，`RemoteSpeechProvider.factory()` 不再传递。

### H4. 为什么 `bootstrap(None)` 是安全的

- `_create_connection(container)` 忽略 container 参数，直接返回 `self._proxy_connection`（由 `matrix.channel_proxy()` 预配置的 Zenoh 连接）
- `DuplexChannelContext` 用 container 拿 logger，隔离容器没有 → fallback 到 `logging.getLogger(__name__)`
- `prepare_container()` 手动 `container.set(LoggerItf, ...)` 补充 logger
- Zenoh 连接配置不依赖 IoC 容器

### H5. 为什么之前没有发现

`PatchedTTSSpeech` 不需要 `bootstrap`——它是本地 TTS 合成，不涉及 Zenoh proxy。`RemoteSpeech` 是第一个需要 `bootstrap()` 的 Speech 实现，也是第一个在 `_runtime_context_manager` 之前启动的包含 `ChannelRuntime` 的组件。

### H6. 关键代码路径速查

| 文件 | 行号 | 内容 |
|------|------|------|
| `ctml_shell.py` | 219-222 | `_bootstrap_stacks` 启动顺序：IoC → speech → runtime |
| `ctml_shell.py` | 259 | `await self._speech.start()` — 在 runtime 之前 |
| `ctml_shell.py` | 272 | `await self._main_runtime.start()` — 在 speech 之后 |
| `_base_channel_runtime.py` | 602-614 | `_ensure_channel_tree_binding_ctx`：无 tree 则创建并注册到 container |
| `_base_channel_runtime.py` | 607 | `BaseChannelTree(self, ...)` — `self` 成为 tree 的 `main` |
| `remote_speech.py` | 295-301 | `RemoteSpeech.start()`：bootstrap proxy runtime |
| `proxy.py` | 956-974 | `DuplexChannelProxy.materialize()`：创建 DuplexChannelContext + DuplexChannelRuntime |
| `proxy.py` | 960-961 | `if container is None: container = Container(...)` — 隔离路径 |

## Appendix I: 视觉管线简化——移除 track_id + embedding + 多采样池（2026-07-23）

### I1. 动机

Step 10 完成后，视觉管线存在三层标识符（`track_id` → `face_id` → `person_id`）和 embedding 在 FaceTracker/Perceiver 中冗余传递的问题。核心洞察：

- **vision_infer 的 AnonymousFaceMatcher 已经保证了 face_id 跨帧稳定**（基于 embedding 匹配），FaceTracker 不需要再做一次 embedding 匹配
- **track_id 是多余的中间层**——FaceTracker 在 face_id 之上又包了一层 session-local 的自增 ID，本质是 vision_infer face_id 的代理
- **embedding 不应跨越进程边界进入 Perceiver**——边界划分：vision_infer 拥有 face matching，Perceiver 只做空间追踪

### I2. 改动摘要

#### I2a. 移除 track_id，face_id 作为唯一定位符

**影响文件（8 个）**：

| 文件 | 改动 |
|------|------|
| `src/vision/models.py` | `Position.track_id` → `Position.face_id`；`VisualTrack.track_id` → `VisualTrack.face_id`；`VisualTrackEvent.track_id` → `VisualTrackEvent.face_id`；事件类型 `track_*` → `face_*`；`get_position_by_track_id` → `get_position_by_face_id`；`associate_hand_to_track` → `associate_hand_to_face` |
| `src/vision/perceiver.py` | FaceTracker 以 face_id 为 `_entries` dict key（`dict[str, dict]`）；`_last_pos_by_track` → `_last_pos_by_face`；`_track_events` → `_face_events` |
| `src/vision/presence_detector.py` | `PresenceEvent.track_id` → `PresenceEvent.face_id`；内部 dict key 全部重命名 |
| `src/components/head_tracker.py` | `self._track_id` → `self._face_id`；`set_target_track_id` → `set_target_face_id` |
| `src/components/head.py` | 所有 `track_id` 引用 → `face_id` |
| `src/components/vision.py` | `pos.track_id` → `pos.face_id` |
| `src/state/waken.py` | 事件去重/冗余抑制改用 `evt.face_id` |
| `src/vision/__init__.py` | 导出名更新 |

**FaceTracker 简化**（~280 行 → ~150 行）：
- Phase 0: face_id 精确匹配（vision_infer 保证稳定性）
- Phase 1: 空间距离贪心匹配
- Phase 2: 新 entry 创建
- Phase 3: 超时清理 → `face_ended`
- Phase 4: `temporarily_lost`

移除的 Phase：
- Phase 1b appeal rescue（embedding 救援，不需要了——face_id 已在 Phase 0 精准匹配）
- Phase 2 gallery revival（离场画廊，不需要了——vision_infer 的 LRU strangers 池已覆盖）
- 所有 embedding 相关字段（`_appeal_distance`, `_gallery`, embedding 存储）

#### I2b. 移除 embedding 从 HTTP 响应和 FaceTracker

**vision_infer 侧**（`engine.py`）：
- `POST /detect` 返回格式从 `{"face": {...}, "gesture": [...], "ts": ...}` → `{"faces": [{...}, ...], "gesture": [...], "ts": ...}`
- 每个 face 对象移除 `embedding` 字段，只保留 `face_id`/`bound`/`bbox`

**Perceiver 侧**：
- 检测 tuple 格式从 `(cx, cy, name, embedding)` → `(cx, cy, face_id, is_known)`
- 构造函数移除 `w_space`, `swap_guard_margin`, `appeal_match_max`, `gallery_ttl` 参数
- 移除 `Optional`, `NDArray` import

**修复单帧多人脸 bug**：原代码 `detections[0]` 只取最大脸 → 改为遍历所有检测结果。

#### I2c. vision_infer 多采样 embedding 池 + 质量门控

**问题**：同一张脸因 embedding 抖动（侧脸/光照/表情）被分配多个 face_id。

**方案**：
- **多采样池**：每个 face_id 保留最近 K=5 个 embedding，匹配时取 max 余弦相似度
- **质量门控**：`match()` 接受 `face_w`/`frame_w` 参数，`min_face_frac=0.08`（默认 0 关闭）。首帧总是存储（锚点），后续低质量帧命中后不追加到池子，防止污染

**改动文件**：

| 文件 | 改动 |
|------|------|
| `vision_infer/src/gallery/anonymous_face_matcher.py` | `_bound`/`_strangers` 类型 `Dict[str, NDArray]` → `Dict[str, list[NDArray]]`；`_best_match()` 遍历所有 embedding 取 max；新增 `_add_to_pool()` helper；持久化 v1→v2（list of lists），兼容 v1 读取 |
| `vision_infer/src/engine.py` | `detect()` 调用 `match()` 时传入 `face_w`/`frame_w` |

**新增参数**：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `max_samples_per_face` | 5 | 每张脸保留的最大 embedding 数 |
| `min_face_frac` | 0.0 | 最小人脸宽度占比（0=关闭门控） |

### I3. 测试

- **vision_infer**: 30/30 通过（含 6 个新增：多采样抖动匹配、池上限、质量门控阻止追加/仍匹配/默认关闭/恢复、v1 兼容加载）
- **reachy_mini vision**: 43/43 通过（3 个文件重写 + 1 个文件删除 + 2 个文件字段重命名）
- **src/ 零残留**: `track_id` 引用 0 处，`embedding` 仅在 KnownFace（gallery 持久化）和 enroll_voice.py（声纹，不相关）中合法存在

## Appendix K: 身份绑定与人脸跟踪修复（2026-07-23）

### K1. face_ids → face_id 简化

**问题**：`ProfileMeta.face_ids: List[str]` 一个人能有多张脸，但实际业务中一人只有一张脸，列表结构多余。`merge_faces` 方法无任何调用者，死代码。

**改动**：

| 文件 | 改动 |
|------|------|
| `src/framework/identity/models.py` | `face_ids: List[str] = Field(default_factory=list)` → `face_id: Optional[str] = None` |
| `src/framework/identity/person_binder.py` | `bind()`: 列表 append → 直接赋值 `profile.meta.face_id = face_id`；`unbind()`: 列表 remove → `profile.meta.face_id = None`；`_load_from_registry()`: 遍历列表 → 读单值；删除 `merge_faces()` 方法（~25 行） |
| `src/framework/identity/channel.py` | 删除 `merge_faces` 命令注册 + docstring 条目 |
| `.moss_ws/runtime/identity/王世奇_a261/profiles/meta.md` | `face_ids:\n- face_a95ffc1f` → `face_id: face_a95ffc1f`（存量数据迁移） |

### K2. PersonBinderClient 绑定从不刷新

**问题**：Ghost 通过 `identity:bind_face` 绑定人脸后写 Cache，但 reachy_mini app 的 `PersonBinderClient` 只在启动时 `load_all()` 一次，之后不再从 Cache 刷新。`refresh()` 方法存在但从未被调用。导致：

- debug UI 始终显示 face_id 而非人名（`Position.display_label` = `strong_name or fid`，`strong_name` 永远为 None）
- `start_tracking_face name="王世奇"` 失败——`get_position_by_track_name` 按 `Position.name` 查找，但 `name` 始终是 face_id

**修复**：

| 文件 | 改动 |
|------|------|
| `reachy_mini/src/vision/person_binder_client.py` | `refresh()` 从 `async def` 改为 `def`（内部无 await，Cache.get() 是同步的） |
| `reachy_mini/src/vision/perceiver.py` | `_loop()` 每个 detect 周期调用 `self._binder.refresh()`，新绑定 ~200ms 内生效 |

### K3. HeadTracker 坐标变换错误

**问题**：`_compute_look_at_offsets()` 中 `eye_center_norm = (position.center + 1) / 2` 将 [0,1] 归一化坐标再次做 [-1,1]→[0,1] 变换，导致人脸在画面正中时机器人往右下看，跟踪完全错误。

**根因**：perceiver 输出的 `position.center` 已经是 `bbox 中心 / 画幅宽高`（[0,1] 范围），不需要再做 `(center + 1) / 2`。

**修复**：`reachy_mini/src/components/head_tracker.py:206` — `eye_center_norm = (position.center + 1) / 2` → 直接用 `position.center` 乘以画幅尺寸。

## Appendix J: RemotePlayer 实现细节（2026-07-23）

### J1. 核心代码

**`src/framework/audio/remote_player.py`**（~80 行）：

```python
class RemotePlayer(StreamAudioPlayer):
    audio_type = AudioFormat.PCM_S16LE
    channels = 1
    sample_rate = 16000

    def __init__(self, transport: AudioTransport, *, logger=None):
        self._transport = transport
        self._estimated_end_time = 0.0
        self._closed = False

    async def start(self) -> None: pass
    async def close(self) -> None: self._closed = True

    async def clear(self) -> None:
        self._transport.pub_pcm(struct.pack(">IB", 0, 0))
        self._estimated_end_time = time.time()

    def add(self, chunk, *, audio_type, rate, channels=1) -> float:
        if self._closed or chunk.size == 0:
            return time.time()
        # float32 → int16 LE
        if audio_type == AudioFormat.PCM_F32LE:
            audio_data = (np.clip(chunk, -1.0, 1.0) * 32767).astype(np.int16)
        else:
            audio_data = chunk.astype(np.int16)
        # publish to Zenoh
        header = struct.pack(">IB", int(rate), int(channels))
        self._transport.pub_pcm(header + audio_data.tobytes())
        # estimate playback completion
        duration = audio_data.shape[0] / rate
        now = time.time()
        if now > self._estimated_end_time:
            self._estimated_end_time = now + duration
        else:
            self._estimated_end_time += duration
        return self._estimated_end_time

    async def wait_play_done(self, timeout=None) -> None:
        remaining = self._estimated_end_time - time.time()
        if remaining > 0:
            await asyncio.sleep(remaining + 0.1)

    def is_playing(self) -> bool:
        return time.time() < self._estimated_end_time

class RemotePlayerProvider(Provider[StreamAudioPlayer]):
    def singleton(self) -> bool: return True
    def factory(self, con) -> StreamAudioPlayer:
        matrix = con.force_fetch(Matrix)
        logger = con.force_fetch(LoggerItf)
        transport = MatrixAudioTransport(matrix=matrix)
        return RemotePlayer(transport=transport, logger=logger)
```

### J2. App 侧 PCM Subscriber

**`.moss_ws/apps/bodies/reachy_mini/main.py`** 关键片段：

```python
def _on_host_pcm(data: bytes) -> None:
    if len(data) < 5:
        return
    rate, channels = struct.unpack(">IB", data[:5])
    pcm = data[5:]
    if rate == 0:
        mixer.clear("tts")
        return
    if len(pcm) == 0:
        return
    arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    samples_per_channel = len(arr) // channels if channels > 0 else len(arr)
    arr = arr.reshape(samples_per_channel, channels)
    mixer.push("tts", arr, rate=int(rate), channels=int(channels))

transport.sub_pcm_callback(_on_host_pcm)
```

### J3. Mode Provider 覆盖

**Host mode（home / show_moshi）`providers.py`**：

```python
from MOSS.manifests.providers import *
from framework.audio.remote_player import RemotePlayerProvider
player_service_provider = RemotePlayerProvider()
```

全局 `PatchedTTSSpeechProvider.factory()` 从容器取 `StreamAudioPlayer` 时，拿到 `RemotePlayer`（而非默认的 `MiniAudioStreamPlayer`）。

### J4. 与旧方案对比

| 维度 | RemoteSpeech (废弃) | RemotePlayer (当前) |
|------|---------------------|---------------------|
| 实现接口 | `TTSSpeech` | `StreamAudioPlayer` |
| 代码量 | ~340 行 (+ NullTTS/NullPlayer) | ~80 行 |
| 数据传输 | Proxy RPC 转发文本 | Zenoh pub_pcm 转发 PCM 字节 |
| 子任务饥饿风险 | 有（_play_loop 在 RPC handler context 下） | 无（纯同步 add + Zenoh pub） |
| IoC 覆盖 | speech_service_provider（影响所有 cell） | player_service_provider（仅 host cell 有效） |
| ChannelTree 污染 | 有（bootstrap 传主容器） | 无（不涉及 DuplexChannel） |
| App 侧复杂度 | SpeechChannelModule + say/__content__ | ~25 行 PCM subscriber |</parameter>

