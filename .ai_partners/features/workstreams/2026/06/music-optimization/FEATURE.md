---
created: 2026-06-02
depends:
- moss-upgrade
description: 优化 Music 组件架构：缓存修复、下载/播放分离、编舞引擎重构、硬件自适应
milestone: null
priority: P1
status: in-progress
status_note: 重构代码已完成，存在播放几秒后静音的 bug，已加 debug 日志待定位。
title: Music Optimization
updated: '2026-06-02'
---

# Music Optimization

## Revival Guide

> 第一次接手：先读完下面"已识别问题"，再看"架构决策"。

**一句话**：修复缓存永不出命中的 bug，将 `play_music` 拆为下载/播放两步，用基于 mood 的编舞引擎替换 auto 模式的纯随机选择，让编舞在运行时感知可用硬件。

## 已识别问题

### 1. 缓存索引键不匹配（严重 bug）

`_prepare_song` 用 `bvid` 写入 index，`_lookup_cache(query)` 用歌名查询 ——
`_lookup_cache` 永远命中不了，每次播放都重新下载。

### 2. 编舞与音乐播放时序错位（rich 模式）

`play_music` 先 `play_sound()` 再 `return CommandUtil.observe(编排prompt)`，
LLM 收到 prompt 需要时间思考，中间数秒音乐空放无舞蹈。

### 3. 超长歌曲先下载后丢弃

`_MAX_SINGLE_SONG_DURATION` 校验在下载+分析完成后才执行，浪费带宽。
Bilibili 搜索结果自带的 `duration` 字段可提前过滤。

### 4. 固定 8 拍片段不匹配实际舞蹈时长

auto/loop 模式硬编码 `seg_beats=8`，与舞蹈实际时长（2.6-5.8s）不一致。
60 BPM 下间隙过大，180 BPM 下动作被截断。

### 5. `_loop_dances` 从未被填充

Loop 模式设计意图是回放 LLM 编排的舞蹈序列，但无代码路径写入 `_loop_dances`，
永远回退到随机 auto 模式。

### 6. Rich 模式只在第一首歌生效

`_handle_song_finish` 只调 `_start_choreography`（仅处理 auto/loop），
rich 模式下播放列表后续歌曲无编舞。

### 7. 其他问题

- 下载失败半截文件未清理
- Resume 使用全长而非剩余时长
- `_reset_playback` / `_on_playback_finish` 竞态
- 无线程安全保护
- `_per_song_duration` 是每首而非总计

## 架构决策

### 决策 1：下载与播放分离

**选型**：显式两段 Command。

```
download_music(query) → 搜索 + 下载 + BPM分析 + 缓存 → signal → Ghost 感知
play_music(song_id)   → 从缓存秒开 + 同步启动编舞
```

**拒绝的方案**：Signal 驱动的自动播放（下载完成自动发 signal 编排播放）。
理由：Signal 是异步事件通知，音乐编排是同步协作任务，LLM 必须在播放前完成编排。
分离让 Ghost 对时序有完全控制权。

**拒绝的方案**：`play_music` 内部等待 LLM 编排完成后才开始播放。
理由：`play_music` 是 blocking=False 的命令，无法等待 LLM 多轮思考。

### 决策 2：context_messages 暴露下载状态

`Music` 组件的 `context_messages` 维护下载任务列表（含进度），
LLM 每轮都能感知：哪些歌下载中、哪些已完成、哪些已编排。

### 决策 3：编舞引擎替代 auto 模式纯随机

**选型**：Mood 驱动的规则引擎（当前阶段不做子 Agent）。

```
Ghost → compose_mood(song_id, sections=[
  {"start": 0,   "end": 45,  "mood": "intro_gentle"},
  {"start": 45,  "end": 120, "mood": "groovy_verse"},
  {"start": 120, "end": 180, "mood": "explosive_chorus"},
  {"start": 180, "end": 200, "mood": "soft_outro"},
]) → mood_map.json

play_music(song_id) → 引擎读取 mood_map + 查询可用硬件 → execute_command() 注入 CTML
```

**拒绝的方案**：子 Agent 出完整 CTML 编排。
理由：当前阶段 ROI 不成立——子 Agent 能做的工作太薄（BPM → mood 映射），
代码规则直接做即可。且子 Agent 框架（agent_task）虽现成，但编排 domain 的
tool 定义、输出协议、错误处理都是空白，工作量不亚于写好引擎规则。

**未来扩展**：当 mood 档位 × 动作池 × RGB 组合的参数空间大到代码调不过来时，
引入子 Agent 做参数决策。

### 决策 4：躯体模块独立 Channel 化

Body/Head/Antennas/RGB 应拆为独立 channel，各自维护 `is_available()`。
引擎通过 `Shell.commands(available_only=True)` 查询运行时可用硬件，
动态跳过不可用模块的命令。

当前这些模块的命令通过 `WakenState.own_commands()` 平铺注册，
无动态可用性检查。这是一个独立的架构重构，不在本 feature 第一阶段。

### 决策 5：废弃 rich 模式

Rich 模式要求 LLM 在思考时间内完成整首歌的逐拍编排，且 CTML 占满对话上下文。
这两个根本矛盾无法在现有框架内解决。

Loop 模式作为替代：Ghost 只需编排一个约 20s 的循环单元，
系统自动重复到歌曲结束。编排数据存文件，不占上下文。

## 当前状态 (2026-06-02)

Phase 1-3 重构代码已完成，包括：
- 缓存索引修复（SongCard 双向索引）
- 下载/播放分离（download_music / play_music 两段 Command）
- Mood 驱动编舞引擎（ChoreographyEngine + 4 个 Performer）
- 音频管线重构（file_player.py batch resample + 移除 PyAV resampler）

**已知问题：play_music 播放几秒后静音。** 已在 file_player.py 和 mixer.py 添加详细 debug 日志，待运行定位根因。

## 实施计划

### Phase 1：缺陷修复

- 修复缓存索引键不匹配（`_lookup_cache` 改为按 title 匹配或建立反向索引）
- 下载前用搜索结果 duration 字段预过滤
- 下载失败清理半截文件
- 修复 resume 使用剩余时长
- 修复 `_per_song_duration` 语义（改为总时长预算）
- 修复 rich 模式后续歌曲无编舞

### Phase 2：下载/播放分离

- 新增 `download_music(query)` 命令（blocking=False，后台下载）
- `context_messages` 暴露下载状态
- `play_music` 简化为纯缓存播放
- Signal `music:download_complete` 通知 Ghost

### Phase 3：编舞引擎

- Mood 分类体系设计（intro/verse/chorus/bridge/outro × energy level）
- 动作池按 mood 归类 + 权重 + 去重策略
- 播放时实时查可用硬件，生成对应 CTML
- 通过 `runtime.execute_command()` 注入 Shell 执行队列
- Loop 模式打通：Ghost 编排 → `_loop_dances` → 循环执行

### Phase 4：躯体 Channel 化（前置依赖）

- Body channel / Head channel / Antennas channel / RGB channel
- 各自 `is_available()` 动态检查
- WakenState.own_commands() 从 channel tree 聚合而非直接持有 PyCommand
