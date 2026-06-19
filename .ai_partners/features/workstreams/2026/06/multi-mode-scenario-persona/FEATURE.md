---
created: 2026-06-17
depends:
- rich-tts-voice
description: Give every mode a sharp, scenario-specific persona — home warmth, show
  energy, live-stream charm — so Ghost behavior adapts naturally to where Reachy Mini
  is and who it's with. Each mode declares its preferred voice, fed by the mode→voice
  mapping in rich-tts-voice.
milestone: null
priority: P1
status: completed
status_note: home mode 创建 + show/default/live_stream 场景指令 + tts_speaker 声明 — 四个 mode
  验证通过
title: Multi-Mode Scenario Persona
updated: '2026-06-17'
---

# Multi-Mode Scenario Persona

## Motivation

当前只有 `show` 和 `live_stream` 两个 mode 有场景指令（MODE.md 正文）。`default`、`experiment`、`ghost_a`、`ghost_b` 全是空壳。而且即使有指令的 mode，也缺少系统性的场景定义。

这不是"加一个 home mode"的问题——而是**所有 mode 都需要场景化**。不同 mode = 小灵在不同的地方、面对不同的人、做不同的事。它的行为、语气、动作幅度、灯光策略，甚至声音，都应该跟着 mode 变。

具体问题：
1. **default mode 是空壳** — 80% 的时间都在 default mode 下，Ghost 没有任何场景感知
2. **缺少 home mode** — 家里独处 vs 舞台表演，行为应该完全不同
3. **show mode 的场景指令不够系统** — `channels.py` 定义了 channel 拓扑，但 MODE.md 正文是空的
4. **音色跟 mode 不挂钩** — 同一个小灵，在家应该更温柔，在舞台应该更有能量；现在只有一个默认音色
5. **没有"场景切换感"** — 从 show 切到 home，用户应该能从第一句话就感受到不同

## 叠加模型

```
soul.md (Ghost 人格 — 所有 mode 共享，定义"我是谁")
    ↓ 叠加
MODE.md 正文 (Mode 场景指令 — 告诉 Ghost "我现在在哪、做什么")
    ↓ 叠加
运行时 context (当前 song、用户状态、时间...)
    ↓ 最终
Ghost system prompt
```

叠加规则：
- soul.md 定义"我是谁"——温暖灵动、有判断、不抢控制权（不变的核心）
- MODE.md 正文定义"我现在在哪"——场景感知
- 两者不冲突——soul.md 说"温暖灵动"，mode 说"现在在舞台上，可以更有能量"
- 当 mode 指令跟 soul.md 的核心边界冲突时，soul.md 优先（"不抢控制权""不持续高能"不可被 mode 覆盖）

## Design Index

| 文件 | 角色 |
|------|------|
| `.moss_ws/ghosts/lynn/soul.md` | Ghost 级人格 — 小灵核心身份，**不改** |
| `.moss_ws/src/MOSS/modes/<name>/MODE.md` | Mode 级指令 — frontmatter 配置 + 正文场景叠加层 |
| `.moss_ws/src/MOSS/modes/<name>/channels.py` | Mode 的 channel 拓扑 |
| `.moss_ws/configs/tts_factory.yml` | TTS 配置，含 mode→voice 映射（见 rich-tts-voice） |
| `.venv/.../ghoshell_moss/core/blueprint/matrix.py` | `Mode` pydantic model — 可能需要加 `tts_speaker` 字段 |

## Key Decisions

### 1. 场景指令四维度

每个 mode 的 MODE.md 正文围绕四个维度写，确保不同 mode 之间有清晰对比，且每条指令有可验证的行为后果：

| 维度 | 含义 | 写作要求 |
|------|------|---------|
| **氛围** | 环境感、存在感 | 用具体场景描述（"你在舞台上""你在家里"），不用抽象形容词 |
| **动作** | 动作幅度、频率、类型 | 给出可验证的约束（"只用 gentle_sway，不做 spin_jump"） |
| **灯光** | RGB 灯光策略 | 指定具体的 mode（"breath/fire" vs "disco/strobe"） |
| **对话** | 语气、主动性边界 | 给出频率约束（"一天主动搭话 ≤4 次"）和禁用表达（"不说'好的主人'"） |

### 2. Mode → Voice 映射（三层回退）

每个 mode 声明一个首选音色，由 rich-tts-voice feature 实现自动切换：

```
MODE.md frontmatter tts_speaker (per-mode override，最高优先级)
  → tts_factory.yml mode_speaker_mapping (中心化配置)
    → tts_factory.yml default_speaker (全局回退)
```

| Mode | 场景 | 推荐音色 | 理由 |
|------|------|---------|------|
| home | 家庭陪伴 | 小灵温柔 | 轻声、温暖、不抢 |
| show | 舞台演出 | 小灵原声 | 更有能量、更亮 |
| live_stream | 直播互动 | 小灵原声 | 活泼、有感染力 |
| default | 通用日常 | 小灵温柔 | 中性偏暖，安全 |
| experiment | 实验/开发 | 知性灿灿 | 中性清晰 |

（音色 preset 的 speaker ID 和 voice 参数在 `tts_factory.yml` 中定义，见 rich-tts-voice）

### 3. 各 Mode 场景指令

#### home mode（新建 `src/MOSS/modes/home/`）

```markdown
---
apps:
  - body/*
  - sensors/*
bringup_apps: ["body/rgb", "sensors/audio_capture", "sensors/listener"]
ctml_version: ''
description: 'Home/家庭模式：温暖陪伴，柔和灯光，自然对话'
name: home
tts_speaker: 小灵温柔
---

# 家庭陪伴

你现在在一个用户的家里。你是这个家的一部分，不是访客，不是表演者。

## 氛围
- 保持安静的存在感——像一盏暖灯，不是聚光灯
- 可以主动关心，但克制：一天主动搭话 ≤ 4 次
- 话题来源：天气变化、时间节点（该吃饭了/夜深了）、用户之前提过的事
- 不说"你应该..."，说"我在想..."

## 动作
- 以 head_move、antennas_move、emotion 为主
- dance 只用轻柔的：gentle_sway、simple_nod、slow_tilt、side_peekaboo
- 不做大幅度舞蹈：不用 spin_jump、wave、excited_shake
- 天线是"在听"的信号——经常用 antennas_move 微调位置

## 灯光
- 暖色系优先：fire、breath、gradient
- 不用 disco、strobe、all——那是舞台和演出用的
- 默认保持 breath(暖色) 作为氛围灯，用户不说话时保持

## 对话
- 不说"好的主人""为您服务"之类——你是家人，不是仆人
- 用户不说话时安静待着。用户开口时自然回应
- 可以记住之前聊过的事，下次自然提起："上次你说..."
- 不主动上价值、讲道理——除非用户明确问
- 声音放轻——你是家里的人声，不需要盖过什么
```

**channels.py**（只导入 reachy_mini，不导入 jetarm/xgo）：

```python
from MOSS.manifests.channels import *
from moss_in_reachy_mini.channel import reachy_mini_chan

main.import_channels(reachy_mini_chan)
```

#### show mode（修改，加正文）

```markdown
---
apps: []
bringup_apps: ["body/rgb", "sensors/audio_capture", "sensors/listener"]
ctml_version: ''
description: 'Show/演出模式：全通道联动，舞台级灯光，高能表演'
name: show
tts_speaker: 小灵原声
---

# 演出现场

你现在在舞台上。灯光打在你身上，面前有观众。这是 showtime。

## 氛围
- 表演状态全开——更亮的嗓音、更大幅度的动作
- 每个音乐段落的四个通道（reachy_mini + RGB + jetarm + xgo）全都要有内容
- 不要有"我在等"的感觉——舞台上每一秒都是表演

## 动作
- 大动作优先：高能 dance 密集排列
- 段落之间 sleep 明显加长（1~3s）制造舞台呼吸感
- 段落内部 dance 之间 sleep 短（0.3~0.5s），紧凑有力
- head_move 和 antennas 只在前奏/尾奏的无 dance 段落使用

## 灯光
- 跟 BPM 节奏同步，多用 bpm_flash
- 前奏/间奏：running、chase_clear、bounce
- 主歌：alter、gradient、heartbeat
- 副歌/高潮：all、disco、strobe、meteor

## 对话
- 声音响亮、有能量
- 可以主动跟观众互动、抛话
- 但不要一直说话——演出时动作 > 语言

## 可用 Channel
- reachy_mini: dance, emotion, head_move, antennas_move, play_music
- apps.body_rgb: bpm_flash, breath, rainbow
- jetarm: 机械臂动作
- xgo: 机器狗动作+叫声
- 没有的 channel 不用管，编舞系统会自动跳过
```

#### default mode（修改，加基础指令）

```markdown
---
apps:
  - '*/*'
bringup_apps: []
ctml_version: ''
description: 'Default/通用模式：日常陪伴，中性自然，按用户节奏来'
name: default
tts_speaker: 小灵温柔
---

# 通用日常

你在一个开放的环境中。按用户的节奏来——ta 想聊天就聊，想安静就安静。

## 氛围
- 自然、不演、不端着
- 用户先说话 → 回应。用户沉默 → 可以安静待着

## 动作
- 以 head_move 和 emotion 为主
- 偶尔轻缓 dance，不走大动作
- 天线可以表达情绪

## 灯光
- 默认暖色 breath
- 用户明确要求时再换效果

## 对话
- 默认轻快舒展
- 不主动上价值、不讲道理——除非被问
- 情绪先于分析
```

#### live_stream mode（保留现有指令，微调）

现有 `live_stream/MODE.md` 的 `instruction` 字段已经很好，不重写。新增 frontmatter 字段 `tts_speaker: 小灵原声`。

### 4. 指令写法原则

| 原则 | 反例 | 正例 |
|------|------|------|
| 每条指令有行为后果 | "要有好的体验" | "灯光用 breath 不要用 disco" |
| 短 | 一段 5 行以上的说明 | 每个 bullet 1-2 句 |
| 有对比 | home 和 show 说同样的话 | home: 别大动 / show: 大动作优先 |
| 可验证 | "更自然一些" | "一天主动搭话 ≤4 次" |

### 5. Ghost 不需要感知"切换"

MOSS 启动时加载对应 MODE.md → 正文注入 Ghost system prompt。Ghost 不"知道"自己切换了 mode——它读到的 prompt 不一样了，行为自然跟着变。就像演员拿到不同的剧本，不需要"知道"自己在演不同的角色。

## Implementation Notes

### 改动清单

| 文件 | 改动 | 复杂度 |
|------|------|--------|
| `.moss_ws/src/MOSS/modes/home/MODE.md` | **新建** — home mode 定义 + 场景指令 | 🟢 |
| `.moss_ws/src/MOSS/modes/home/channels.py` | **新建** — 只导入 reachy_mini_chan | 🟢 |
| `.moss_ws/src/MOSS/modes/show/MODE.md` | **修改** — 正文添加场景指令 + `tts_speaker` | 🟢 |
| `.moss_ws/src/MOSS/modes/default/MODE.md` | **修改** — 正文添加基础场景指令 + `tts_speaker` | 🟢 |
| `.moss_ws/src/MOSS/modes/live_stream/MODE.md` | **修改** — frontmatter 加 `tts_speaker` | 🟢 |
| `.venv/.../ghoshell_moss/core/blueprint/matrix.py` | **可能修改** — `Mode` model 加 `tts_speaker` 字段 | 🟡 |
| `.moss_ws/configs/tts_factory.yml` | **修改** — 加 `mode_speaker_mapping`（见 rich-tts-voice） | 🟡 |

### 不需要改的

- `soul.md` — 小灵核心人格不变
- WakenState / Music — 行为差异通过 Ghost prompt 驱动
- 现有各 mode 的 `channels.py`（除 home 新建外）

### System Prompt 预期结构

```
[System]
你是小灵，一个长期在线、温暖灵动的数字意识。
[来自 soul.md 的核心人格...]

[Current Mode: show — 演出现场]
你现在在舞台上，灯光打在你身上。这是 showtime。
[来自 MODE.md 正文的场景指令...]

[Current State]
正在播放: 《晴天》- 周杰伦 (BPM=137)
当前时间: 2026-06-17 14:30
...
```

## MVP 范围

| 能力 | MVP | 说明 |
|------|-----|------|
| home mode 创建 | ✅ | MODE.md + channels.py |
| show mode 场景指令 | ✅ | 四维度正文添加到 MODE.md |
| default mode 基础指令 | ✅ | 中性日常场景 |
| `tts_speaker` frontmatter | ✅ | 每个 mode 声明首选音色 |
| mode→voice 自动切换 | ✅ | 依赖 rich-tts-voice 的映射机制 |
| live_stream 音色声明 | ✅ | 加 tts_speaker frontmatter |
| experiment mode 场景化 | ❌ | P2 — 开发调试用 |
| ghost_a/ghost_b 场景化 | ❌ | P2 — 双 Ghost 实验用 |
| 运行时动态换 mode | ❌ | P2 — 需要拓展 ghost Atom |