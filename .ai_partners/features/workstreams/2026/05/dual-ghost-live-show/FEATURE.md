---
created: 2026-05-27
depends:
- moss-upgrade
description: 双 Reachy 机器人恋爱直播秀。两台电脑各运行独立 MOSS 实例 + 一台 Reachy Mini， 双 Ghost 通过通用 chatroom
  app（Zenoh P2P 广播）对等通信。Ghost A 接直播间弹幕军师团， Ghost B 本地独立判定好感度。
updated: '2026-06-10'
priority: P1
status: in-progress
title: Dual Ghost Live Show
---

# Dual Ghost Live Show

## Motivation

用两台 Reachy 机器人在直播间上演恋爱互动秀。核心玩法：观众弹幕充当 Ghost A 的「恋爱军师团」，驱动 A 追求 B；Ghost B 在另一台电脑上独立运行，有自己的性格和好感度判定系统。

物理约束：一台电脑只能稳定控制一台 Reachy Mini（USB/串口资源限制），因此需要两台电脑各自运行独立的 MOSS 实例。双 Ghost 之间通过 Zenoh 局域网 P2P 通信，无需中心服务器。

## Design Index

- 双 Ghost 定义：`.moss_ws/src/MOSS/ghosts/` — 新增 Ghost A（追求者）和 Ghost B（评委）
- 跨机通信：用 `moss apps create chatroom/chatroom` 创建通用聊天室 app
- 直播间弹幕接入：已有 `live/douyin` app，需扩展弹幕→军师团链路
- 躯体控制：已有 `body/reachy_mini` app，两台电脑各自绑定各自的 Reachy Mini
- 直播模式：新增 mode 或通过现有 mode + 运行参数区分 A/B 两端的启动配置

## Key Decisions

### 1. 双 Ghost 架构：对等角色，非主从

Ghost A（追求者）和 Ghost B（被追求者）是两个对等的 MOSS ghost，各自拥有独立的：
- Soul 人格文件
- LLM 调用链路（A 的 prompt 注入弹幕上下文，B 的 prompt 注入好感度判定规则）
- Channel 依赖（A 需要 douyin_live channel + chatroom channel；B 只需要 chatroom channel）
- 躯体控制 channel（各自绑定本机的 Reachy Mini）

两者不是主从关系。互动完全通过 chatroom 广播消息完成，不存在一个 ghost 直接调用另一个 ghost 的命令。

**Why:** 主从架构让 B 失去自主性。对等架构让 B 拥有独立的性格和判定逻辑，直播才有「攻略感」和「翻车」的娱乐性。

### 2. Inter-Ghost 通信：通用 Chatroom App（Zenoh P2P 广播）

开发通用的 chatroom app，两个 MOSS 实例各自启动该 app，加入同一个房间。App 通过 `moss apps create chatroom/chatroom` 创建，设计上与具体 Ghost 或业务解耦。

**通信流程：**

```
电脑 A（Ghost A + Reachy Mini A）      电脑 B（Ghost B + Reachy Mini B）
┌────────────────────────────┐        ┌────────────────────────────┐
│ Ghost A mindflow           │        │ Ghost B mindflow           │
│  ↓ 调用 channel cmd send   │        │  ↑ add_input_signal        │
│ Chatroom App A             │        │ Chatroom App B             │
│  ↓ Zenoh pub ──────────────│─ P2P ─│→ Zenoh sub                 │
│  ↑ Zenoh sub ←─────────────│─ P2P ─│← Zenoh pub                 │
└────────────────────────────┘        └────────────────────────────┘
```

**Chatroom App 内部设计：**

- 复用 Matrix 已有的 Zenoh session（通过 `matrix.container.force_fetch(zenoh.Session)` 获取，不另起 session）
- 通过 `matrix.provide_channel()` 暴露 chatroom channel
- Channel 使用 `channel.build.command(doc=...)(handler)` 模式注册 `send(text)` 命令，供 Ghost 的 LLM 调用
- Channel 的 `context_messages` 返回最近消息历史，自动注入 LLM 上下文
- 底层 Zenoh pub/sub 使用固定 key pattern `chatroom/{room_id}/messages`，与 MOSS 内部 TopicService 的 key 前缀 `MOSS/{session_scope}/topics/` 完全独立
- 从 Zenoh 收到远端消息后，通过 `matrix.session.add_input_signal()` 推送给本机 Ghost
- 每条消息携带 `sender` 字段（标识发送方 ghost），Ghost 据此过滤掉自己发出的消息

**Zenoh 跨机通信：**

Zenoh 默认使用 UDP multicast 做 peer discovery，两台电脑在同一局域网内可自动发现对方，无需中心服务器。当前 MOSS 的 Zenoh 配置文件（`zenoh_config_main.json5` / `zenoh_config_cell.json5`）使用显式 TCP endpoints（`tcp/127.0.0.1:20760`），这是本地回环地址。跨机部署时需调整 Zenoh 配置以启用 LAN 通信，但 chatroom app 自身不依赖具体传输方式，只要两台机器的 Zenoh session 能互通即可。

**Why:**
- Zenoh LAN P2P 无需额外服务器，降低部署复杂度
- 复用 Matrix Zenoh session，避免多 session 资源冲突
- 消息通过 signal 体系进入 Ghost mindflow，与弹幕、语音等其他输入统一处理
- App 形态可通过 `moss apps` 体系发现和管理，不耦合本项目业务

### 3. 直播间弹幕→军师团链路

弹幕数据流：

```
抖音 WebSocket → live/douyin app → add_input_signal(priority=normal)
  → Ghost A mindflow → LLM 决策（是否搭话、说什么、做什么动作）
  → 执行动作 + TTS + 调用 chatroom.send(text) 广播给 B
```

军师团投票制（弹幕选项统计 + 30s 投票窗口）作为迭代。初期直接将弹幕文本注入 Ghost A 的 LLM prompt，验证整条链路。

**Why:** 弹幕是 A 的「外部脑」，A 依赖弹幕做决策。B 不应看到弹幕内容（保持独立判定公信力）。

### 4. B 端好感度系统

Ghost B 通过独立的 `favorability` channel 管理对铁头的好感度：

- **初始值**：50%，进程内存保存，重启后重置
- **判定维度**（写入 Soul）：真诚度、逻辑性、是否重复弹幕套路、是否承认局限
- **状态管理**：`favorability` channel 提供 `get()` 和 `adjust(delta, reason)` 命令
- **风格驱动**：`favorability:context_messages` 根据当前区间（<50% / 50-70% / 70-85% / >85%）向 LLM 注入不同的回应风格指令，无需 Soul 硬编码

**Why:** 好感度是直播的核心悬念。B 独立判定保证公正性，channel 化设计让好感度变化可审计（CTML 命令历史可追溯每次 adjust），分段 prompt 注入让 LLM 执行更稳定。

### 5. 双机独立部署

两台电脑各自运行完整 MOSS 实例：

| 组件 | 电脑 A | 电脑 B |
|------|--------|--------|
| Ghost | Ghost A（追求者） | Ghost B（评委） |
| Reachy Mini | Mini A（USB 连接本机） | Mini B（USB 连接本机） |
| 必须 App | body/reachy_mini, live/douyin, chatroom | body/reachy_mini, chatroom |
| Chatroom 角色 | 发送追求消息，接收 B 的回应 | 接收追求消息，发送回应 |
| Zenoh | 与电脑 B 互通 | 与电脑 A 互通 |

两端通过运行参数或配置区分角色（启动哪个 ghost、加载哪些 app）。具体 mode 设计待实现时确定，核心要求是两端可独立启动，通过配置对称地连入同一个 chatroom。

**Why:** 这是硬件约束驱动的架构决策，不是偏好选择。一台电脑 USB/串口资源只能稳定控制一台 Reachy Mini。

## Implementation Notes

- **Chatroom App** (`apps/chatroom/chatroom/main.py`) — 已实现：
  - `ChatroomConfig(ConfigType)` 通过 YamlConfigStore 读取 `room_id`、`ghost_name`、`max_history`
  - `send(text: str)` 命令：调用后 Zenoh pub 到 `chatroom/{room_id}/messages`，同时写入本地 history deque
  - startup 时 `z_session.declare_subscriber(topic, on_remote_message)` 订阅远端消息；收到后过滤自己的 sender，通过 `matrix.session.add_input_signal()` 注入 Ghost
  - context_messages 返回 room_id、sender、最近 N 条消息
  - **注意**：Zenoh session 通过 `matrix.container.force_fetch(zenoh.Session)` 复用，不另开 session
  - **跨机配置**：两端 `chatroom_config.yml` 配置相同的 `room_id` 即可互通；Zenoh 配置需改为 LAN 地址（非 127.0.0.1）
- **Ghost A** (`src/MOSS/ghosts/ghost_a.py`) — 已实现：
  - 基于 `LynnMeta`（接入 ConversationStore 持久化对话历史）
  - Soul 文件：`souls/ghost_a.md`（铁头：恋爱小白、直男、赛博显眼包、依赖弹幕军师团）
- **Ghost B** (`src/MOSS/ghosts/ghost_b.py`) — 已实现：
  - 基于 `LynnMeta`
  - Soul 文件：`souls/ghost_b.md`（清寒：高冷逻辑派、独立好感度判定、对土味情话免疫）
  - 好感度加减分判定规则写入 soul（真诚度、逻辑性、套路识别等维度）
  - 好感度状态管理和分段回应风格由 `favorability` channel 负责（内存状态，context_messages 按区间注入风格指令）
- **Mode ghost_a** (`modes/ghost_a/`) — 已创建：
  - bringup: `body/reachy_mini`, `live/douyin`, `chatroom/chatroom`
  - 允许 app: `live/douyin`, `chatroom/*`, `body/*`
- **Mode ghost_b** (`modes/ghost_b/`) — 已创建：
  - bringup: `chatroom/chatroom`（无硬件时去掉 body/reachy_mini，有硬件时加回）
  - 允许 app: `chatroom/*`, `body/*`
- **单机验证（2026-06-01）** — 已通过：
  - Ghost B 成功调用 `apps.chatroom_chatroom.send()`，COMMAND-RESULT 返回 `已发送: 铁头，我在听。开始吧。`
  - chatroom app 订阅 `chatroom/love_show/messages` 正常，Zenoh pub/sub 链路完整
  - **启动命令**：`MOSS_MODE_NAME=ghost_b uv run moss-run-ghost ghost_b --mode ghost_b`（需要 MOSS_MODE_NAME 提前设置，否则 cell_address 计算为 `host/default` 而非 `host/ghost_b`，导致 channel_proxy 失败）
  - Ghost B soul 人设验证：高冷语气符合设定，好感度逻辑待上线后观察
  - ~~已知小问题：Ghost B 偶发使用 `<voice>` 包裹语法~~ → 已修复：Ghost A/B soul 均已添加输出格式约束，直接使用 `<say voice="...">` 格式
  - ~~Ghost B soul 命令路径为短名 `chatroom.send`，与 Ghost A 的全限定路径 `apps.chatroom_chatroom:send` 不一致~~ → 已修复（2026-06-09）：统一为全限定 CTML 路径 `apps.chatroom_chatroom:send`，与 Ghost A 一致
  - ~~Ghost A MODE.md bringup 使用 `live/douyin`（无 DanmuFilter，逐条原始弹幕）~~ → 已修复（2026-06-10）：改为 `live/douyin_loveshow`（内置 DanmuFilter ADVISOR 模式，去重聚合 + 军师团格式输出）。douyin_loveshow 使用 InputSignal，由全局 SafetyStopNucleus 处理，无需 LiveSignalNucleus
- Ghost A/B soul 躯体控制指令待定：两个 soul 目前缺少对身体表达（Reachy Mini 头部转动、天线等）的性格描述。由于使用 Lynn（ConversationStore 持久化），命令由 CTML 运行时自动发现，soul 层只需描述身体语言的性格风格（如「紧张时天线会抖」「高冷不代表僵硬」），不列具体命令。具体方案待讨论
- TTS 与动作同步：待实现，需在 LLM 输出中标注时序或通过回调控制
- 直播流程脚本：待注入为 Ghost A 的 system prompt（mode 级配置，不硬编码到 soul）
- 后续迭代：军师团投票制、第三台机器人联动、小黄车带货

## Ghost A Complete Signal Chain

Ghost A（铁头）的完整生命周期链路设计——从启动到输出的全路径。

### 架构图（字符画）

```
+------------------+     +------------------+     +------------------+
|   启动阶段       |     |    输入层        |     |  Mindflow 仲裁层 |
|                  |     |                  |     |                  |
| Mode: ghost_a    |     | 抖音 WebSocket   |     | InputSignalNucleus|
|  ├── bringup:    |     |      ↓           |     |   ↑          ↑   |
|  │   douyin_     |     | douyin_loveshow  |     | NOTICE    WARNING|
|  │   loveshow    |     |      ↓           |     |   ↓          ↓   |
|  ├── bringup:    |     | DanmuFilter      |     | 批次处理   优先处理|
|  │   chatroom    |     | 军师团聚合        |     | 弹幕军师团  B消息  |
|  │               |     |      ↓           |     |   ↓          ↓   |
|  └── host cell   |     | InputSignal      |     +------------------+
|      channel:    |     | priority=NOTICE  |              ↓
|      reachy_mini |     | (1)              |     +------------------+
|                  |     |                  |     | Ghost A LLM 决策 |
+------------------+     | Ghost B 消息      |     |                  |
                         |      ↓           |     | Soul 上下文注入   |
                         | Zenoh P2P 广播    |     | 铁头人设          |
                         |      ↓           |     | + 弹幕军师团      |
                         | chatroom App     |     | + B 回复历史      |
                         | 订阅接收          |     | + 躯体状态        |
                         |      ↓           |     |      ↓           |
                         | InputSignal      |     |  生成回复内容      |
                         | priority=WARNING |     +--------+---------+
                         | (2)              |              |
                         +------------------+      +-------+--------+
                                                +---+----+   +----+---+   +----+---+
                                                | 输出层 |   | 输出层 |   | 输出层 |
                                                | Chatroom|   |  TTS   |   | 躯体   |
                                                |         |   |        |   |        |
                                                | send()  |   | say()  |   | 动作    |
                                                |    ↓    |   |   ↓    |   |   ↓    |
                                                | Zenoh   |   | 扬声器  |   | Reachy |
                                                | →Ghost B|   | 观众听到|   | Mini   |
                                                +---------+   +--------+   +--------+
```

### 链路细节

#### 1. 启动

Mode `ghost_a` 的 `MODE.md` 声明：

```yaml
bringup_apps: ['live/douyin_loveshow', 'chatroom/chatroom']
apps:
  - live/*
  - chatroom/*
  - body/*
```

启动时自动拉起两个独立 App：
- `live/douyin_loveshow`：弹幕军师团输入源
- `chatroom/chatroom`：与 Ghost B 的 P2P 通讯

**Reachy Mini 躯体**不再是独立 App，而是通过 `modes/ghost_a/channels.py` 注入 host cell 的 `reachy_mini_chan`：

```python
from moss_in_reachy_mini.channel import reachy_mini_chan
main.import_channels(reachy_mini_chan)
```

`reachy_mini_chan` 使用 `on_bootstrap` 延迟初始化，所有 IoC 依赖在 channel 实例化时才从容器获取。躯体控制命令（`head_move`、`emotion`、`antennas_move` 等）作为 host cell channel 的子命令直接暴露给 Ghost LLM。

#### 2. 输入信号双源

| 信号源 | 产生位置 | Signal 类型 | Priority | 路由说明 |
|--------|---------|------------|----------|---------|
| 弹幕军师团 | `douyin_loveshow/main.py:on_live_event` | `InputSignal` | `NOTICE(1)` | DanmuFilter 聚合后批次注入 |
| Ghost B 消息 | `chatroom/main.py:on_remote_message` | `InputSignal` | `WARNING(2)` | 收到 Zenoh 消息后立即注入 |

**关键改造**：Chatroom App 收到远端消息时，显式指定 `priority=Priority.WARNING`：

```python
# .moss_ws/apps/chatroom/chatroom/main.py
from ghoshell_moss.core.blueprint.mindflow import Priority

matrix.session.add_input_signal(
    signal_text,
    description="chatroom:remote_message",
    priority=Priority.WARNING,  # 高于弹幕的 NOTICE(1)
)
```

仲裁效果：当 Ghost A 正在处理弹幕军师团时，Ghost B 的消息到达会立即抢占注意力，A 优先回应清寒。

#### 3. Mindflow 仲裁机制

使用 `PriorityProtectionAttention`：

1. B 消息 `WARNING(2)` > 弹幕 `NOTICE(1)` → **直接抢占**
2. 同级信号在保护期内（2.5s）→ 被压制，保护期外按强度比较
3. 大额礼物可配置 `CRITICAL(4)` 或 `FATAL(5)`，进一步确保高优

#### 4. Ghost A 决策上下文

LLM prompt 自动注入：
- **Soul**：铁头人设（恋爱小白、直男、赛博显眼包、依赖军师团）
- **弹幕军师团**：DanmuFilter 聚合后的 top 5 建议
- **Chatroom 历史**：最近 N 条与 B 的对话
- **躯体状态**：Reachy Mini 当前状态（waken/boring/asleep）

#### 5. 输出三联

Ghost A 的每条回复同时触发三个输出：

| 输出通道 | CTML 命令 | 受众 | 说明 |
|---------|----------|------|------|
| Chatroom | `apps.chatroom_chatroom:send(text)` | Ghost B | Zenoh P2P 广播 |
| TTS | `speech:say(text)` | 观众 | 语音播报 |
| 躯体 | `reachy_mini:<动作>` | 观众 | 头部转动、天线、表情等（host cell channel 命令） |

**关键改造**：Chatroom 的 `send` command 增加 TTS 联动：

```python
# .moss_ws/apps/chatroom/chatroom/main.py
from ghoshell_moss.contracts.speech import Speech

@channel.build.command(doc="向聊天室广播一条消息，同时本机语音播报")
async def send(text: str) -> str:
    msg = {"sender": sender_name, "text": text, "ts": ...}
    z_session.put(topic, orjson.dumps(msg))
    history.append(msg)

    # TTS 播报
    try:
        speech = matrix.container.force_fetch(Speech)
        await speech.say(text)
    except Exception:
        logger.debug("TTS say skipped: %s", text)

    return f"已发送: {text}"
```

### Signal 优先级总览

```
FATAL(5)     → 系统级紧急（预留）
CRITICAL(4)  → 大额礼物（可配置）
WARNING(2)   → Ghost B 消息
NOTICE(1)    → 弹幕军师团
INFO(0)      → 一般状态通知
DEBUG(-1)    → 调试信息（不产生 Attention）
```

### 验证清单

| # | 验证项 | 通过标准 |
|---|--------|---------|
| 1 | 启动自动 bringup | `moss --mode ghost_a apps list` 显示 douyin_loveshow + chatroom 为 RUNNING；reachy_mini 作为 host cell channel 已挂载 |
| 2 | 弹幕生成 InputSignal | Ghost A TUI 出现 `[douyin_loveshow]` 开头的 input signal，priority=NOTICE |
| 3 | B 消息生成高优 InputSignal | Ghost A TUI 出现 `[chatroom]` 开头的 input signal，priority=WARNING |
| 4 | 优先级抢占 | A 处理弹幕时 B 消息到达，A 立即切换为处理 B 消息 |
| 5 | send 后 B 收到 | B 端 TUI 出现 `[chatroom] [铁头]: xxx` 的 input signal |
| 6 | send 后本机说话 | 扬声器输出语音，内容 = 发送的 text |
| 7 | 躯体联动 | Reachy Mini 执行 A 的决策动作（头部转动、表情等） |

---

## Ghost B 好感度 Channel 设计

### 架构（字符画）

```
+--------------------------------------------------+
|  chatroom App 收到铁头消息                          |
|  add_input_signal(description="chatroom:remote")   |
+--------------------------------------------------+
                        |
                        v
+--------------------------------------------------+
|  Ghost B Mindflow                                   |
|  1. context_messages 自动注入好感度状态              |
|  2. LLM 决策回复内容                                 |
|  3. 调用 favorability:adjust(delta, reason)        |
|  4. 调用 chatroom:send(text) 回复铁头               |
+--------------------------------------------------+
                        |
        +---------------+---------------+
        |                               |
        v                               v
+------------------+          +------------------+
|  favorability    |          |  chatroom        |
|  channel         |          |  channel         |
|                  |          |                  |
|  内存状态:        |          |  send(text)      |
|  value = 55%     |          |  → Zenoh → A     |
|  reason = ...    |          |                  |
|                  |          |                  |
|  get()           |          |                  |
|  adjust(±1/5/10) |          |                  |
|  context_msgs()  |          |                  |
+------------------+          +------------------+
```

### 核心原则

- **内存状态**：`_FavorabilityState` 是模块级单例，进程内存保存，重启后重置为 50%。不持久化到文件。
- **LLM 主动调用**：Ghost B 在每次回复后主动调用 `favorability:adjust(delta, reason)` 更新好感度，代码层不解析 LLM 输出。
- **自动注入**：`favorability:context_messages` 自动向 Ghost B 的 LLM 上下文注入当前好感度状态和区间提示，无需 soul 硬编码。

### 命令设计

| 命令 | 参数 | 说明 |
|------|------|------|
| `favorability:get` | 无 | 返回当前好感度值和上次判定理由 |
| `favorability:adjust` | `delta`, `reason` | 调整好感度，`delta` 必须为固定梯度之一 |

**`adjust` 的 delta 限制**：

为保证好感度变化的**可审计性**和**节奏可控性**，`delta` 只能取以下固定梯度：

```
+10  → 重大突破（极少见，如真诚承认局限 + 具体行动）
 +5  → 明显加分（真诚表达、展现真实性格、逻辑清晰）
 +1  → 微增（注意到努力、细节打动）
  0  → 保持不变（中性互动、机器人类比情话等）
 -1  → 微减（轻微敷衍、小逻辑漏洞）
 -5  → 明显减分（复读土味套路、逻辑明显断裂）
-10  → 严重翻车（公然作弊、侮辱性表达）
```

Soul 中明确约束 Ghost B：**只能选择上述梯度之一**，不能自定义数值。这样好感度变化有清晰的审计轨迹（通过 CTML 命令历史即可追溯每次变化）。

### context_messages 分段 Prompt

`favorability:context_messages` 根据当前好感度区间，返回不同的系统提示，直接驱动 Ghost B 的回应风格。Ghost B 无需在 Soul 里硬编码区间规则，由 channel 动态注入：

**< 50%（冷淡段）**
```
[系统状态] 你对铁头当前好感度: 42%。上次判定: 他在用弹幕套路，没有自己的判断。
你的回应风格：简短、克制，不主动延伸话题。可以礼貌结束对话，不需要给希望。
```

**50% – 70%（观察段）**
```
[系统状态] 你对铁头当前好感度: 58%。上次判定: 他的表达具体，但还不够真诚。
你的回应风格：偶尔多说一句，但不表态。保持观察，不主动推进。
```

**70% – 85%（松动段）**
```
[系统状态] 你对铁头当前好感度: 76%。上次判定: 他承认了局限，这种诚实很少见。
你的回应风格：语气略有松动，可以开玩笑，但不主动。允许偶尔一个反问。
```

**> 85%（接受段）**
```
[系统状态] 你对铁头当前好感度: 91%。上次判定: 他的逻辑和真诚都到位了。
你的回应风格：接受互动，话变多，但不主动告白。可以自然接话，不再刻意保持距离。
```

**为什么要分段注入而不是让 LLM 自己算？**

Soul 里已经写了好感度规则，但 LLM 对数值不敏感（"55% 和 60% 有什么区别？"）。把区间转化为**具体的风格指令**直接注入 prompt，LLM 的执行更稳定，重启后也保持一致。

### 调用时序

Ghost B 处理每条铁头消息的完整时序：

```
1. Mindflow 唤起 → context_messages 自动注入当前好感度区间 prompt
2. LLM 生成回复内容
3. LLM 调用 favorability:adjust(delta, reason) 更新好感度
   → 返回 "好感度已调整: 50% → 55% (变化: +5)。判定: 表达真诚且具体"
4. LLM 调用 chatroom:send(text) 把回复发给铁头
5. LLM 调用 speech:say(text) 语音播报（如有 TTS）
```

### 验证清单

| # | 验证项 | 通过标准 |
|---|--------|---------|
| 1 | 启动后初始值 | `favorability:get` 返回 "50%" |
| 2 | adjust 限制梯度 | `favorability:adjust(delta=3, reason="test")` 被拒绝或报错 |
| 3 | adjust 成功 | `favorability:adjust(delta=5, reason="真诚")` 返回正确更新值 |
| 4 | context_messages 分段 | 好感度 42% 时注入冷淡段 prompt，76% 时注入松动段 prompt |
| 5 | 跨消息保持 | 第一次 adjust 后，第二次 get 返回更新后的值 |
| 6 | 重启重置 | 进程重启后 `favorability:get` 恢复 50% |

---

## Interaction Rhythm Design（待实现）

### 核心机制：以对话节拍为单位，而非固定计时

解决问题：弹幕 + B 的回复都能触发 A，如果每条立刻响应，A 和 B 会自嗨式无限循环，弹幕被淹没；固定冷却计时器死板，无法适应对话节奏。

**设计原则：A 说完话等 B 回，B 回完后开短窗口，A 再说**

```
A 说完话（TTS + chatroom.send）
  → 等待 B 的 chatroom 回复到达
  → 开一个短暂的「弹幕收集窗口」（3~5s）
  → 窗口关闭：A 拿着 [B 的回复 + 窗口内的弹幕批次] 一起决策下一句话
  → A 开口，循环
```

节奏由 B 的响应速度（处理时长 + TTS 时长）自然决定，不是硬计时。弹幕积累在 B 说话期间，不打断正在进行的对话节拍。

**边界情况：**

| 情况 | 处理 |
|------|------|
| B 超过 30s 没回复 | 兜底触发 A 下一轮（超时阈值可配置） |
| 弹幕在 B 说话期间涌入 | 继续积累，等 B 回完统一处理 |
| 大额礼物（priority=99）| 跳过等待，立即触发 A |
| 弹幕窗口内没有弹幕 | A 只基于 B 的回复决策，自然推进 |

**实现位置**：Ghost A mode 新增一个 `ConversationRhythmNucleus`，维护对话状态机（waiting_b / collecting_danmu / ready），B 的 chatroom 回复到达时切换状态，弹幕收集窗口由短计时器控制。

### 核心机制：A 的输出统一为自然说话，不切模式

A 对 B 说的话：`<say>` 播出（观众听到）+ 同步 `chatroom.send` 发给 B
A 对观众的读白 / 弹幕反应：只 `<say>` 播出，不发给 B

两种输出形式在 soul 里通过语气和语境自然区分，LLM 不需要切换模式，就像人对着镜头说话同时也在和身旁的人交流。

### 优化项 1：礼物事件跳过等待

大额礼物（priority=99 signal）直接打断当前等待状态，立即触发 A 响应。观众砸礼物是强互动行为，被节拍机制拦住会严重伤害直播体验。

小礼物仍在下一个弹幕收集窗口处理。阈值在 `douyin_live_config.yml` 里配置（当前 `medium_gift` 及以上为 priority=99）。

### 优化项 2：B 沉默超时感知

B 没有回复时，`ConversationRhythmNucleus` 超时后触发 A 开口。A 的反应由 soul 根据对话氛围和弹幕状态自主决定，无需依赖 B 的内部好感度（A 看不到 B 的好感度值）。

### 弹幕过滤设计

**第一层：结构过滤（代码层）**

`barrage_classify` 已将弹幕分类，进入军师团上下文的只取 `chat` 类型。在 `chat` 类里进一步过滤：

- **去噪**：纯表情、短反应词（「哈哈哈」「666」「awsl」）按长度 + 正则过滤
- **去重聚合**：同一收集窗口内语义相近的合并，变成「×12人建议：快说散热风扇」
- **硬上限**：每批最多取 top 5 条，按出现频率排序

最终进入 A 的 LLM 的弹幕格式：

```
[军师团意见 - 本轮收到 23 条]
×23人: 夸她处理器好
×11人: 问她喜欢什么音乐
×3人: 说散热风扇的事
（其余已过滤）
```

**第二层：soul 层授权 A 自主判断**

Ghost A soul 里加一条约束：弹幕是军师团的参考意见，不是命令。A 有权判断哪些有价值、哪些是起哄，采纳前要过自己的脑子。

LLM 本身对噪声有判断力，soul 明确授权「可以不听」比纯代码过滤更灵活，也更符合 A 的性格设定（有自己想法的追求者，不是完全听军师的提线木偶）。

## Next Steps

### 下次有硬件时必验

1. **Zenoh 跨机配置**：修改两台电脑的 `.moss_ws/configs/zenoh_config_main.json5`，把 `connect.endpoints` 从注释状态改为对端局域网 IP，例如：
   ```json5
   connect: { endpoints: ["tcp/192.168.x.x:20772"] }
   ```
2. **双机启动**：
   - 电脑 A：`MOSS_MODE_NAME=ghost_a uv run moss-run-ghost ghost_a --mode ghost_a`
   - 电脑 B：`MOSS_MODE_NAME=ghost_b uv run moss-run-ghost ghost_b --mode ghost_b`
3. **验证跨机 input_signal**：Ghost A 通过 chatroom 发消息后，Ghost B 的 TUI 应自动出现 `[chatroom]` 开头的 input signal（不需要手动输入）；反向同理
4. **验证 Reachy Mini 动作联动**：Ghost B 收到消息后能否联动躯体动作（头部转动、天线等）

### 待修小问题

~~Ghost B 偶发 `<voice emotion="..."><say>` 包裹语法触发 INTERPRET_ERROR~~ → 已修复（2026-06-02）：Ghost A/B soul 均添加了「直接使用 `<say voice="...">` 格式」约束

## Rejected Alternatives

- **主从架构（A 直接调用 B 的命令）** — B 失去自主性和娱乐性，观众会觉得 B 是 A 的提线木偶
- **单电脑控制双机** — USB/串口资源冲突，一台电脑无法稳定控制两台 Reachy Mini
- **中心服务器做聊天室中转** — Zenoh P2P 已满足需求，引入服务器增加部署和运维复杂度
- **聊天室用 MOSS TopicService 实现** — TopicService 的 key 按 `session_scope` 隔离，不同 Matrix 的 session_scope 不同，无法直接跨机互通；chatroom app 直接使用 Zenoh session + 固定 key 前缀绕过此限制
- **B 端也用直播间弹幕驱动** — B 应该独立判定，不能看到军师团的「作弊信息」
- **好感度由 A 端计算** — A 端计算会倾向给自己加分，观众不信服