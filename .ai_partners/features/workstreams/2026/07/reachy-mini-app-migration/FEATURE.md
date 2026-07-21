---
created: 2026-07-21
depends: []
description: 将 src/moss_in_reachy_mini/ 的 host cell 代码迁移为 bodies/reachy_mini app，
  解决跨进程音频抢占问题，引入 RemoteSpeech 代理模式。
milestone: null
priority: P0
status: in-progress
status_note: 方案讨论完成，拆分6个步骤，准备用分身逐个处理
title: Reachy Mini App Migration
updated: '2026-07-21'
---

# Reachy Mini App Migration

## Motivation

当前 ReachyMini 控制代码（`src/moss_in_reachy_mini/`）跑在 host cell 进程中。这带来两个问题：

1. **无法迁移到 app 架构**：MOSS 的 app 体系允许能力独立进程运行、独立生命周期管理，但 ReachyMini 代码与 host cell 耦合在一起。
2. **跨进程音频抢占**：如果 speech/TTS 在 host 进程和 node 进程同时存在，两个进程的音频输出会抢占 ReachyMini 的同一个硬件扬声器，导致杂音或无声。

**目标**：将 ReachyMini 所有硬件控制代码移入独立的 `bodies/reachy_mini` app，host cell 侧通过 `RemoteSpeech` 代理转发 TTS 语音，实现「一个硬件，一个进程」的架构。

## Architecture Overview

```
Host 进程                                     bodies/reachy_mini 进程
─────────                                     ──────────────────────
CTMLShell                                     ReachyMini 硬件 (单例)
  ├── _speech = RemoteSpeech                        │
  │     ├── tts() → NullTTS                  AudioMixer
  │     ├── new_stream() → RemoteSpeechStream       │
  │     │     └── say() ──Zenoh──→           ReachyMiniStreamPlayer
  │     └── player() → NullPlayer                    │
  │                                          PatchedTTSSpeech
  └── SpeechChannelModule                            │
        ├── register_content=True             SpeechChannel
        ├── build_say_command()                     ├── say(chunks__)
                                                    └── __content__
```

模型输出的三条语音路径全部不需要改：
- **路径 A**（纯文本 → `__content__`）：`self._speech.new_stream()` → `RemoteSpeechStream` → `proxy.execute("say")` ✅
- **路径 B**（`<say>` 标签）：`self._speech = RemoteSpeech` → `say(chunks__)` → 同上 ✅
- **路径 C**（显式 CTML `speech:say`）：不受影响，本身就走的 channel dispatch ✅

## Key Decisions

### 1. App 粒度：单个 `bodies/reachy_mini`

整个 `src/moss_in_reachy_mini/` 做成一个 app。不拆成多个 app，因为 ReachyMini 硬件是单例——拆开反而增加进程间协调复杂度。

### 2. RemoteSpeech 放 `src/framework/audio/`

RemoteSpeech 是 host cell 侧的代理，不依赖 ReachyMini 硬件，只依赖 ZenohProxyChannel（framework 层已有依赖）。和 `PatchedTTSSpeech` 同级，任何 mode 都能通过 providers 切换。

### 3. RemoteSpeech 实现 `TTSSpeech`

- `tts()` 返回 NullTTS（dummy，batch 是 no-op）
- `new_stream()` / `new_tts_stream()` 返回 `RemoteSpeechStream`
- `RemoteSpeechStream` 收集文本，在 `say()` 中通过 `proxy.execute("say", chunks__=buffer)` 转发
- 这样 `<say>` 标签（路径 B）继续可用，模型现有 prompt 不受影响

### 4. `src/framework/` 不动

已验证 framework 层（vision, identity, mindflow, hearing, audio 等）与 ReachyMini 硬件解耦，只依赖 ghoshell_moss 契约。保留为共享库。

### 5. Speech 实现的四层体系

| 实现 | 位置 | 场景 |
|------|------|------|
| `PatchedTTSSpeech` | `bodies/reachy_mini` app | 真实 TTS + ReachyMini 喇叭 |
| `RemoteSpeech` | `src/framework/audio/` | host cell，ReachyMini 在线时 |
| `LocalSpeech` | `src/framework/audio/` | 桌面开发，无 ReachyMini 时 |
| `NullSpeech` | ghoshell_moss（已存在） | 无语音能力时 |

Mode 的 `providers.py` 决定注入哪个实现。

## Implementation Steps

### Step 1: 创建 `bodies/reachy_mini` app 骨架

创建 `.moss_ws/apps/bodies/reachy_mini/`，包含 `main.py`、`MANIFEST.md`、`requirements.txt`（如有额外依赖）。App 通过 `Matrix.discover().run(main)` 启动，在 `main()` 中初始化 ReachyMini 硬件并注册 channel。

**关键点**：
- 将 `src/moss_in_reachy_mini/channel.py` 的 `_bootstrap_reachy_mini` 逻辑移入 app 的 `main()`
- App 内注册 `SpeechChannel`（使用真实 `PatchedTTSSpeech` + `ReachyMiniStreamPlayer`）
- App 内注册 `reachy_mini` channel（原 `MossInReachyMini.as_channel()` 的内容）
- Channel 通过 `matrix.provide_channel(channel)` 暴露给外部

**依赖治理**：
- 在 app 目录下创建 `requirements.txt`，声明 ReachyMini 专属依赖：
  - `reachy-mini==1.8.0`
  - `reachy-mini-dances-library==0.2.1`
- 这些依赖从顶层 `pyproject.toml` 的 `[project.optional-dependencies]` 中移除（见 Step 5）
- `scipy` 注释提到「与 reachy_mini extra 同版本」，需确认是否只有 ReachyMini app 用，如果是也一并移入 app 依赖

**产出**：`bodies/reachy_mini` app 可独立启动，ReachyMini 硬件初始化成功，app 自含所有硬件专属依赖。

### Step 2: 实现 `RemoteSpeech` + `RemoteSpeechStream`

在 `src/framework/audio/remote_speech.py` 中实现：

- **`RemoteSpeech(TTSSpeech)`**：持有 ZenohProxyChannel 引用
  - `new_stream()` → `RemoteSpeechStream`
  - `new_tts_stream(batch)` → `RemoteSpeechStream`（忽略 batch）
  - `tts()` → NullTTS（dummy，所有方法 no-op）
  - `player()` → NullPlayer
  - `start()` / `close()` / `clear()` / `is_running()` / `wait_closed()`
- **`RemoteSpeechStream(SpeechStream)`**：文本收集 + 远程转发
  - `_buffer(text)` → 追加到内部 buffer
  - `_commit()` → 标记文本完成
  - `buffered()` → 返回 buffer 内容
  - `start_synthesis()` → no-op
  - `start_play()` → 等待 commit，然后 `proxy.execute("say", chunks__=buffer)`
  - `wait_played()` → 等待播放完成事件
  - `say()` → override，直接调远程
  - `close()` / `close_sync()` / `fail()` / `is_closed()`
- **`RemoteSpeechProvider(Provider[Speech])`**：从 IoC 拿 Matrix，获取 speech channel 的 proxy，构造 RemoteSpeech

**关键点**：
- RemoteSpeechStream 需要正确处理文本流式输入与远程 RPC 调用的桥接
- `say_partial`（路径 B）创建的 TTS batch 在 RemoteSpeech 中被忽略
- ZenohProxyChannel 的获取方式：`matrix.channel_proxy("apps/bodies/reachy_mini", name="speech")`

**产出**：`RemoteSpeech` 可被 host cell 的 IoC 容器注入使用。

### Step 3: 调整 mode 的 providers 和 channels

**3a. `providers.py`**（home / show_moshi / show / live_stream）：
- 在 `PatchedTTSSpeechProvider` 之前注入 `RemoteSpeechProvider`
- 或根据环境变量/配置决定用 RemoteSpeech 还是 LocalSpeech

**3b. `channels.py`**（home / show_moshi）：
- 不再 `import reachy_mini_chan`（该 channel 现在在 app 进程中）
- 保持 mode 的 main channel 结构不变（desktop、editor 等仍在 host cell）

**3c. 确保 `SpeechChannelModule(register_content=True)` 在 host cell 的 main channel 中生效**（目前 show_moshi mode 已有，home mode 需要确认）。

**产出**：`show_moshi` 和 `home` mode 能在 host cell 启动，speech 走 RemoteSpeech 代理。

### Step 4: 全局 CTML 路径替换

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

### Step 5: 清理 host cell 残留代码

- 删除或标记废弃 `src/moss_in_reachy_mini/channel.py` 中的 `reachy_mini_chan` 模块级对象（或保留作为桌面开发 fallback）
- 检查 `src/moss_in_reachy_mini/` 中哪些代码仍需保留（如 `state/`, `components/` 在 app 中复用）
- **依赖清理**：从 `pyproject.toml` 的 `[project.optional-dependencies]` 中移除 `reachy_mini` extra（`reachy-mini==1.8.0`、`reachy-mini-dances-library==0.2.1`），这些依赖已随 Step 1 移入 app 的 `requirements.txt`
- 确认 `scipy` 等「与 reachy_mini extra 同版本」标注的依赖是否仍被 host cell 需要

**产出**：host cell 不再直接持有 ReachyMini 硬件引用，顶层 pyproject.toml 不再声明 ReachyMini 专属依赖。

### Step 6: 端到端验证

- `moss --mode show_moshi run-ghost lynn`：语音正常从 ReachyMini 喇叭播放
- `moss --mode home run-ghost lynn`：同上
- 桌面开发模式（无 ReachyMini）：LocalSpeech 正常在 Mac 喇叭播放
- 视觉追踪、头部运动、舞蹈、音乐播放等命令在 app 内正常执行

**产出**：所有 mode 功能正常，无回归。

### Step 7: 项目更名为 `lynn-project`

Step 5 清理后，`src/moss_in_reachy_mini/` 已基本空壳，项目本质上是 Lynn ghost 的 MOSS workspace。更名为 `lynn-project` 反映这个事实。

**需要改的**：
- `pyproject.toml`：`name` 字段从 `moss-in-reachy-mini` → `lynn-project`
- `src/moss_in_reachy_mini/` → `src/lynn_project/`（Python package 重命名）
- 全局 import 路径替换：`from moss_in_reachy_mini.xxx` → `from lynn_project.xxx`，`import moss_in_reachy_mini` → `import lynn_project`
- `.moss_ws/` 内各 mode 的 `channels.py` 中如有 `from moss_in_reachy_mini` 的 import 也需更新
- Git 仓库目录名（如果用户愿意）：`moss-in-reachy-mini` → `lynn-project`

**不需要改的**：
- `src/framework/` — 共享库，包名不变
- `.moss_ws/apps/` — app 路径体系不变
- `.moss_ws/src/MOSS/` — MOSS manifests 路径不变

**产出**：项目以 `lynn-project` 命名，`lynn_project` 为 Python 包名。

## Dependencies Between Steps

```
Step 1 (app 骨架)
  └── Step 2 (RemoteSpeech) ← 可与 Step 1 并行
        └── Step 3 (providers/channels 调整) ← 依赖 1+2
              └── Step 4 (CTML 全局替换) ← 可与 Step 3 并行
                    └── Step 5 (清理残留)
                          └── Step 6 (端到端验证) ← 依赖所有前序步骤
                                └── Step 7 (项目改名) ← 最后，验证通过后再改
```

Steps 1 和 2 可并行处理。Steps 3 和 4 可并行处理。Step 5、6、7 必须串行在最后。

## Implementation Notes

- ZenohProxyChannel 的获取参考 `.moss_ws/apps/_system_tests/proxy_channel_case/main.py`
- RemoteSpeechStream 的难点在桥接「流式 feed → commit → say」的异步模型与「单次 RPC 调用」的远程模型
- `SpeechChannelModule` 通过 `CommandUtil.get_contract(Speech)` 从 IoC 拿 Speech 实例，RemoteSpeech 通过 IoC Provider 注入即可
- ReachyMini 的 `__init__` 和 `__exit__` 有连接/断开 WiFi 的副作用，app 生命周期管理需注意