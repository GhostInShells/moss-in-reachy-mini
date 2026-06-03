---
created: 2026-06-02
depends:
- moss-upgrade
description: 优化 Music 组件架构：缓存修复、下载/播放分离、内联编舞、MOSS Signal/Observe 集成
milestone: null
priority: P1
status: in-progress
status_note: 已回滚 ChoreographyEngine/Performer 为内联实现，29 个测试全部通过。静音 bug 待定位，3 个新发现问题待修。
title: Music Optimization
updated: '2026-06-03'
---

# Music Optimization

## Revival Guide

> 第一次接手：先读完下面"已识别问题（已修复）"和"当前存在的问题"，再看"架构决策"。

**一句话**：从旧的 EventBus/CTML 架构迁移到 MOSS 原生 Signal/Observe 体系，编舞从
ChoreographyEngine + 4 Performer 的接口抽象简化为 Music 类的内联方法。

## 已识别问题（已修复）

### 1. 缓存索引键不匹配（严重 bug）✅ 已修复

`SongCache` 使用 bvid 主键 + query→bvid 反向索引 + 双向子串 fallback，
`lookup(query)` 可正常工作。

### 2. 编舞引擎过度抽象 ✅ 已回滚

`ChoreographyEngine` + `ChoreographyPerformer` Protocol + 4 个 Performer 类
的抽象层已删除（`music_engine.py`、`music_performers.py`），编舞逻辑内联到
`Music._auto_choreography()` 中。理由：动态调度使静态分析/追踪工具失效，
且 Performer 抽象在只有一个实现时只增加复杂度。

### 3. EventBus/CTML 体系依赖 ✅ 已替换

旧 main 分支的 rich/loop 模式依赖 `framework/abcd/`(EventBus, CTMLAgentEvent)
和 `framework/moss_contrib/`(CtmlRepo)，这些模块已被删除。改用 MOSS 原生
`CommandUtil.observe()` / `CommandUtil.send_input_signal()` 体系。

### 4. 超长歌曲先下载后丢弃 ✅ 已修复

`_prepare_song` 在下载前用 Bilibili API 返回的 `duration` 字段预过滤。

### 5. 固定 8 拍片段 ✅ 已解决

内联 `_auto_choreography` 按小节（4 拍）为粒度循环，每小节独立决策动作。

## 已识别问题（未修复 / 延后）

### 6. Loop 模式未实现

`_loop_dances` 概念已移除。当前只有 auto（代码随机）和 rich（Ghost 编排）两种模式。
未来如需循环回放 Ghost 编排的舞蹈序列，需重新实现。

### 7. 其他遗留问题

- 下载失败半截文件未清理
- Resume 使用全长而非剩余时长
- `_on_playback_finish`（worker 线程回调）与 `_stop_current`（event loop）竞态
- 播放列表功能已移除（单曲播放）

## 当前存在的问题

### A. 播放几秒后静音（P0 bug）

已在 file_player.py 和 mixer.py 添加 debug 日志，待运行时定位根因。

### B. `resume_music` 忽略 rich 模式

`resume_music()` 始终创建 `_auto_choreography` 任务，不检查
`REACHY_MINI_PERFORMANCE_MODE`。用户在 rich 模式下暂停后恢复会静默切换到 auto 模式。

### C. `_auto_choreography` 无硬件可用性检查

`_auto_choreography` 直接调用 `runtime.execute_command("dance", ...)` 等命令，
不检查 `self._body` / `self._head` / `self._antennas` / `self._rgb` 是否为 None。
硬件缺失时异常被捕获并记录，但每个小节都会触发一次异常日志，产生噪音。

### D. Docstring 过时

- 模块 docstring 描述 rich 模式为"发送 signal"，实际使用 `CommandUtil.observe()`
- `_gen_rich_choreography_prompt` docstring 说"Send a signal"，实际只返回字符串

## 架构决策

### 决策 1：下载与播放分离

**选型**：显式两段 Command。

```
download_music(query) → 搜索 + 下载 + BPM分析 + 缓存 → signal → Ghost 感知
play_music(query)      → 从缓存秒开 + 同步启动编舞
```

**拒绝的方案**：Signal 驱动的自动播放。理由：Signal 是异步事件通知，音乐编排是同步协作任务，
LLM 必须在播放前完成编排。分离让 Ghost 对时序有完全控制权。

**拒绝的方案**：`play_music` 内部等待 LLM 编排完成后才开始播放。
理由：`play_music` 是 blocking=False 的命令，无法等待 LLM 多轮思考。

### 决策 2：context_messages 暴露下载状态

`Music` 组件的 `context_messages` 维护下载任务列表（含进度），
LLM 每轮都能感知：哪些歌下载中、哪些已完成、哪些已编排。

### 决策 3：编舞内联化（2026-06-03 更新）

**选型**：Mood 驱动的内联 `_auto_choreography(bpm, duration_s, runtime)` 方法。

ChoreographyEngine + 4 个 ChoreographyPerformer 的抽象层已删除。理由：
- Protocol 的动态调度使 codegraph/grep 等静态工具无法追踪调用链
- 只有一个 Engine 实现和一个 Performer 集合时，抽象不带来复用价值
- 内联版本代码量更少（~90 行 vs ~300+ 行分散在 3 个文件）

**两模式设计**（env `REACHY_MINI_PERFORMANCE_MODE`）：

| 模式 | 行为 | 返回 |
|---|---|---|
| `rich`（默认） | `_gen_rich_choreography_prompt()` 生成编排 prompt | `CommandUtil.observe(prompt)` |
| `auto` | `asyncio.create_task(_auto_choreography(...))` 后台循环 | 状态字符串 |

**Rich 模式流程**：
```
play_music(query) → stop_current → play_sound → gen_rich_choreography_prompt
→ CommandUtil.observe(prompt) → Ghost 看到 prompt → Ghost 输出 CTML → 执行
```
注意：音乐先于编排开始播放（时序错位在决策 1 中已记录，未解决）。

### 决策 4：躯体模块独立 Channel 化（延后）

Body/Head/Antennas/RGB 应拆为独立 channel，各自维护 `is_available()`。
引擎通过 `Shell.commands(available_only=True)` 查询运行时可用硬件，
动态跳过不可用模块的命令。

当前这些模块的命令通过 `WakenState.own_commands()` 平铺注册，
无动态可用性检查。`_auto_choreography` 调用硬件命令前也不检查可用性（问题 C）。

### 决策 5：保留 rich 模式（推翻旧决策）

旧决策（废弃 rich 模式，用 loop 替代）已推翻。理由：
- `CommandUtil.observe()` 机制让 Ghost 可以直接看到编排 prompt 并以 CTML 响应，
  比旧 EventBus + CtmlRepo 路径更简洁
- Rich 模式设为默认，因为 Ghost 端编排质量高于代码随机
- Loop 模式暂不实现，因为 CtmlRepo 文件持久化路径需要额外的基础设施

## 当前状态 (2026-06-03)

### 已完成

- ✅ 缓存索引修复（SongCache: bvid 主键 + query→bvid 反向索引 + 双向子串 fallback）
- ✅ 下载/播放分离（download_music / play_music 两段 Command）
- ✅ ChoreographyEngine/Performer 回滚为内联 `_auto_choreography()`
- ✅ Rich 模式改为 `CommandUtil.observe()`（替代 EventBus signal）
- ✅ 删除 `music_engine.py`、`music_performers.py`
- ✅ 29 个单元测试全部通过（`tests/music/test_music.py`）
- ✅ `_analyze_audio` 使用 PyAV decode + librosa beat tracking
- ✅ 音频管线：batch resample 在 file_player.py 中完成

### 待解决

- ❌ 播放几秒后静音（P0 bug，已有 debug 日志，待运行时定位）
- ❌ `resume_music` 忽略 rich 模式（问题 B）
- ❌ `_auto_choreography` 无硬件可用性检查（问题 C）
- ❌ Docstring 过时（问题 D）
- ❌ 下载失败半截文件未清理
- ❌ Resume 使用全长而非剩余时长

## 实施计划

### Phase 1：缺陷修复 ✅ 已完成

- ✅ 修复缓存索引键不匹配（SongCache 反向索引）
- ✅ 下载前用搜索结果 duration 字段预过滤
- ✅ 删除旧 ChoreographyEngine/Performer 抽象
- ✅ 迁移到 MOSS Signal/Observe 体系
- ⬜ 下载失败清理半截文件
- ⬜ 修复 resume 使用剩余时长

### Phase 2：下载/播放分离 ✅ 已完成

- ✅ 新增 `download_music(query)` 命令（blocking=False，后台下载）
- ✅ `context_messages` 暴露下载状态
- ✅ `play_music` 简化为纯缓存播放
- ✅ Signal `music:download_complete` 通知 Ghost

### Phase 3：编舞内联 ✅ 已完成

- ✅ Mood 分类体系（intro/verse/chorus/bridge/outro）
- ✅ 动作池按 mood 归类 + 概率选择 + `_pick()` 去重
- ✅ 内联 `_auto_choreography()` 通过 `runtime.execute_command()` 注入命令
- ✅ Rich 模式通过 `CommandUtil.observe()` 委托 Ghost 编排
- ⬜ Loop 模式暂不实现

### Phase 4：稳定性修复 ⬜ 待开始

- ⬜ 定位并修复静音 bug（P0）
- ⬜ 修复 `resume_music` 模式感知（问题 B）
- ⬜ `_auto_choreography` 添加硬件可用性守卫（问题 C）
- ⬜ 更新 Docstring（问题 D）
- ⬜ 下载失败半截文件清理
- ⬜ Resume 使用剩余时长而非全长
- ⬜ `_on_playback_finish` / `_stop_current` 竞态加固

### Phase 5：躯体 Channel 化（延后）

- Body channel / Head channel / Antennas channel / RGB channel
- 各自 `is_available()` 动态检查
- WakenState.own_commands() 从 channel tree 聚合而非直接持有 PyCommand

## 文件变更记录

| 文件 | 状态 | 说明 |
|---|---|---|
| `music.py` | 重写 | 内联编舞，MOSS Signal/Observe 集成 |
| `music_engine.py` | 删除 | 抽象层回滚 |
| `music_performers.py` | 删除 | 抽象层回滚 |
| `test_music.py` | 重写 | 29 测试，覆盖内联编舞 |
| `waken.py` | 未改 | Music 构造兼容 |
| `sound.py` | 未改 | set_on_finish 回调不变 |
| `file_player.py` | 未改 | 已加 debug 日志待定位静音 bug |
| `mixer.py` | 未改 | 已加 debug 日志待定位静音 bug |
