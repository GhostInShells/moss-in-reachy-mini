---
created: 2026-06-17
depends: []
description: Multi-channel choreography — one interleaved macro per song covering all
  available hardware channels.  Auto-choreograph on first play, regenerate when hardware
  changes, mood inferred from audio features.
milestone: null
priority: P1
status: completed
status_note: Single interleaved macro + positive channel discovery + mood inference +
  auto-choreograph — done, tested with reachy_mini + rgb + xgo
title: Music × Dance × Emotion Integration
updated: '2026-06-19'
---

# Music × Dance × Emotion Integration

## Motivation

当前放歌+跳舞的体验有三个断层：

1. **两步确认**：`play_music` 发现没编舞时，只返回一句"这首歌还没有编排舞蹈。请询问用户是否需要编排"。Ghost 必须再问一次用户 → 用户说好 → Ghost 调 `choreograph` → 输出 CTML → `save_macro`。一首新歌要 3 轮对话才能开始跳。

2. **编舞跟情绪脱节**：编舞 prompt 完全基于 BPM 和 duration 做时间片切分，dance 是随机挑的，跟音乐情绪（开心/悲伤/激昂）没有关联。Reachy Mini 有 `emotion` 命令但编排时完全不用。

3. **多通道硬编码**：dance channels 写死在代码里，加一个机械臂要改代码。同时家里没有的 channel（如 jetarm）也会出现在 prompt 里，Ghost 硬编不存在的硬件命令 → 失败。

## 核心思路：交织编排 + 正向发现

> 一首歌一个 interleaved macro，覆盖所有可用声部。硬件变了就全量重新生成——简单、正确、零残留。

```
SongCache entry
  ├── beat_grid          ← 共享时间结构（BPM、beat_times、段落边界、总时长、mood）
  ├── macro_name         ← 单一交织 macro 的名字（如 song_BVxxx）
  └── macro_channels     ← 保存时在线的声部列表（如 ["reachy_mini", "body_rgb", "xgo"]）
```

三个核心决策：

1. **一首歌一个 macro** — Ghost 生成一个交织 CTML 流，所有声部命令（dance、emotion、灯光、机器狗动作）交叉排列。不再拆 per-channel macro。

2. **声部变化 = 全量重新生成** — 下次播放时 `macro_channels` 跟当前可用声部不匹配 → 删旧 macro → 返回新 prompt → Ghost 重新生成覆盖所有声部的新 macro。无残留、无版本漂移。

3. **正向识别声部（零黑名单）** — 谁可以跳舞？
   - 自己（`reachy_mini`）
   - 远程硬件代理（`DuplexChannelProxy` — `xgo`、`jetarm`）
   - `apps.body_rgb`（唯一显式白名单）

   新硬件只要是通过 `main.import_channels(ZMQChannelProxy(...))` 导入的 → 自动发现。

同步是如何工作的：所有声部命令在同一个 CTML 流中交织，sleep 基于同一个 BPM，BPM 本身就是时钟。

## Design Index

| 文件 | 角色 |
|------|------|
| `src/moss_in_reachy_mini/components/music.py` | `Music`、`SongCache`、`_discover_dance_channels`、`_gen_mixed_choreo_prompt` — 核心改动区 |
| `src/moss_in_reachy_mini/state/waken.py` | 注册 `play_music`、`clear_choreography` 等命令 |
| `.moss_ws/ghosts/lynn/soul.md` | Ghost 音乐编排 discipline |

## Key Decisions

### 1. BeatGrid — 共享的时间底座

每首歌包含一个 BeatGrid，是音乐的结构化时间轴：

```
BeatGrid:
  bpm: 137
  beat_interval: 0.438s          # 60/137
  bar_interval: 1.752s            # 4拍/小节
  beat_times: [0.0, 0.438, 0.876, 1.314, 1.752, ...]
  sections:                       # 段落边界（按流行歌曲比例估算）
    intro:  0.0s  ~ 23.4s
    verse:  23.4s ~ 87.8s
    chorus: 87.8s ~ 144.3s
    bridge: 144.3s~ 171.6s
    outro:  171.6s~ 195.0s
  duration_s: 195.0
  mood: excited                   # 从 title 关键词 + 音频特征推断
```

每首歌只有一个 BeatGrid，prompt 中包含完整的 BeatGrid 数据，Ghost 按它编排所有声部的时间线。

### 2. 单 macro 交织编排

存储结构（song entry 顶层字段）：

```json
{
  "bvid": "BVxxx",
  "beat_grid": { "bpm": 148, "beat_times": [...], "sections": {...}, "duration_s": 284.4, "mood": "neutral" },
  "macro_name": "song_BVxxx",
  "macro_channels": ["reachy_mini", "body_rgb"]
}
```

CTML 是交织的，例如：

```xml
<reachy_mini:emotion emoji="😊"/>
<reachy_mini:dance name="side_to_side_sway"/>
<apps.body_rgb:bpm_flash bpm="148" mode="chase_clear" duration="6"/>
<sleep duration="0.5"/>
<xgo:action action_name="wave_hand"/>
<sleep duration="0.3"/>
...
<!-- ⏹ 收尾 -->
<reachy_mini:emotion emoji="😊"/>
<reachy_mini:dance name="simple_nod"/>
<xgo:action action_name="sit_down"/>
<apps.body_rgb:blackout duration="2"/>
```

### 3. play_music 流程

```
play_music(query)
  ├── 查 SongCache → 拿到 song entry
  ├── 启动音乐播放
  ├── _discover_dance_channels() → 获当前可用声部
  ├── 比对 song.macro_channels vs 当前声部
  │     ├── 匹配 → 加载 macro CTML → CommandStackResult 执行
  │     ├── 不匹配 → 删旧 macro → 返回混合编排 prompt（case 2）
  │     └── 无 macro → 返回混合编排 prompt（case 3）
  └── Ghost 对 prompt 响应:
        <save_macro name="song_BVxxx" mode="run">
          ... 交织 CTML ...
        </save_macro>
        mode="run" = 保存并立即执行——音乐不等人
```

### 4. 声部发现（正向识别，零黑名单）

```python
def _discover_dance_channels():
    tree = runtime.tree
    for path, ch_rt in tree.all():      # 只返回 is_running() 的 channel
        if path in _DANCE_APP_CHANNELS:  # "apps.body_rgb"
            include if is_available()
        elif _is_hardware_channel():     # self || DuplexChannelProxy
            include if is_available()
        else:
            skip  # apps, memory, websearch, sensors, ...
```

不维护黑名单。新硬件 `DuplexChannelProxy` 自动发现。`apps.body_rgb` 不在线时自动跳过。

### 5. mood 推断（多维度音频特征）

优先级从高到低：

1. Title 关键词匹配（calm 优先于 excited，避免误判）
2. 多特征加权打分：BPM(25%) + spectral centroid(30%) + RMS energy(20%) + ZCR(15%) + RMS variance(10%)
   - score ≥ 0.65 → excited
   - score ≥ 0.25 → neutral
   - score < 0.25 → calm
3. BPM-only fallback（无特征数据的旧歌）：≥130=excited, ≥90=neutral, <90=calm

### 6. xgo 约束

音乐播放时 xgo 禁止 `bark`（叫声干扰听歌）和 `pee`（不雅），只允许肢体动作。系统通过 prompt 指令约束 Ghost。

## Implementation Notes

### 改动清单

| 文件 | 改动 | 复杂度 |
|------|------|--------|
| `src/moss_in_reachy_mini/components/music.py` | SongCache 简化为 song-level 存储；`_discover_dance_channels` 正向识别；`_gen_mixed_choreo_prompt` 交织编排 prompt；`play_music` 单 macro 执行；删除 per-channel 旧代码（`choreograph`、`_gen_track_prompt`、`_extract_channels` 等）| 🔴 核心 |
| `src/moss_in_reachy_mini/state/waken.py` | 移除 `choreograph` 命令注册 | 🟡 轻量 |
| `.moss_ws/ghosts/lynn/soul.md` | 更新音乐编排 discipline：统一用 `play_music` + `save_macro(mode="run")` | 🟡 轻量 |

### 不需要改的

- MOSS 框架的 `save_macro` / `run_macro` — 直接复用
- 各 mode 的 `channels.py` — channel 拓扑不变

## MVP 范围

| 能力 | MVP | 说明 |
|------|-----|------|
| BeatGrid 数据结构 | ✅ | `build_beat_grid` |
| 单 macro 交织存储 | ✅ | 替代 per-channel tracks |
| 正向声部发现（零黑名单） | ✅ | self + DuplexChannelProxy + allowlist |
| play_music 自动执行 macro | ✅ | `CommandStackResult` |
| 声部变化自动重新生成 | ✅ | `macro_channels` 比对 |
| 首次播放自动编排 | ✅ | 去掉确认轮 |
| 情绪→dance 映射 + emotion 插入 | ✅ | 多维度特征打分 |
| 多通道 prompt（reachy_mini + rgb + xgo + jetarm） | ✅ | 交织编排 |
| xgo bark/pee 禁止 | ✅ | prompt 指令约束 |
| 收尾序列（身体回正、灯光熄灭） | ✅ | prompt 指令约束 |
| 时长精确匹配（命令+sleep = duration_s） | ✅ | prompt 指令约束 |
| `clear_choreography(query="*")` 全部清除 | ✅ | 通配符支持 |
| Ghost 手动指定 mood | ❌ | P2 — 先自动推断 |
| Bilibili tags → mood 自动识别 | ❌ | P2 |
