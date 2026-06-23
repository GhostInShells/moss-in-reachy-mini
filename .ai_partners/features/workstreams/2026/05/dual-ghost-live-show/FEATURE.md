---
created: 2026-05-27
depends:
- moss-upgrade
description: 双 Reachy 机器人恋爱直播秀。两台电脑各运行独立 MOSS 实例 + 一台 Reachy Mini， 双 Ghost 通过通用 chatroom
  app（Zenoh P2P 广播）对等通信。Ghost A 接直播间弹幕军师团， Ghost B 本地独立判定好感度。
updated: '2026-06-21'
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
- 躯体控制：Reachy Mini 作为 host-cell channel（`reachy_mini_chan`），`MOSS_REACHY_MINI_ENABLED` 控制启用
- 直播模式：新增 mode 或通过现有 mode + 运行参数区分 A/B 两端的启动配置

## Key Decisions

### 1. 双 Ghost 架构：对等角色，非主从

Ghost A（追求者）和 Ghost B（被追求者）是两个对等的 MOSS ghost，各自拥有独立的：
- Soul 人格文件
- LLM 调用链路（A 的 prompt 注入弹幕上下文，B 的 prompt 注入好感度判定规则）
- Channel 依赖（A 需要 douyin_loveshow channel + chatroom channel；B 只需要 chatroom channel）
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
  → 执行动作 + TTS + 调用 apps.chatroom_chatroom:send(text) 广播给 B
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
| 必须 App | live/douyin_loveshow, chatroom/chatroom | chatroom/chatroom |
| Reachy Mini | host-cell channel（MOSS_REACHY_MINI_ENABLED 控制） | host-cell channel（MOSS_REACHY_MINI_ENABLED 控制） |
| Chatroom 角色 | 发送追求消息，接收 B 的回应 | 接收追求消息，发送回应 |
| Zenoh | 与电脑 B 互通 | 与电脑 A 互通 |

两端通过运行参数或配置区分角色（启动哪个 ghost、加载哪些 app）。具体 mode 设计待实现时确定，核心要求是两端可独立启动，通过配置对称地连入同一个 chatroom。

**Why:** 这是硬件约束驱动的架构决策，不是偏好选择。一台电脑 USB/串口资源只能稳定控制一台 Reachy Mini。

## Implementation Notes

- **Chatroom App** (`apps/chatroom/chatroom/main.py`) — 已实现：
  - `ChatroomConfig(ConfigType)` 通过 YamlConfigStore 读取 `room_id`、`max_history`
  - `send(text: str)` 命令：调用后 Zenoh pub 到 `chatroom/{room_id}/messages`，同时写入本地 history deque
  - startup 时 `z_session.declare_subscriber(topic, on_remote_message)` 订阅远端消息；收到后通过 `msg_sender == sender_name` 过滤自己的消息，其余通过 `matrix.session.add_input_signal()` 注入 Ghost
  - sender 由 `MOSS_GHOST_NAME`（优先）或 `MOSS_MODE_NAME`（fallback）决定，不写在配置文件中
  - context_messages 返回 room_id、sender、最近 N 条消息
  - **注意**：Zenoh session 通过 `matrix.container.force_fetch(zenoh.Session)` 复用，不另开 session
  - **跨机配置**：两端 `chatroom_config.yml` 配置相同的 `room_id` 即可互通；Zenoh 配置需改为 LAN 地址（非 127.0.0.1）
- **Ghost tietou** (`src/MOSS/ghosts/tietou/__init__.py`) — 已实现：
  - 基于 `LynnMeta`，soul 默认取 workspace `ghosts/tietou/soul.md`
  - 基础人格：恋爱小白、直男、赛博显眼包、依赖军师团
- **Ghost qinghan** (`src/MOSS/ghosts/qinghan/__init__.py`) — 已实现：
  - 基于 `LynnMeta`，soul 默认取 workspace `ghosts/qinghan/soul.md`
  - 基础人格：高冷逻辑派、独立好感度判定、对土味情话免疫
- **输出格式**（由 MODE.md instruction 定义，不在 soul 中）：
  - 铁头：`<reachy_mini:动作/> <apps.chatroom_chatroom:send>回复文本</apps.chatroom_chatroom:send>`（对对方）或 `<reachy_mini:动作/> <say>说话内容</say>`（对军师/自言自语），**二选一不能混用**
  - 清寒：`<reachy_mini:动作/> <apps.chatroom_chatroom:send>回复文本</apps.chatroom_chatroom:send>`（只对对方），无 `<say>`
  - ⚠️ chatroom 自带 TTS 播报，因此不要同时使用 `<say>` 和 `<apps.chatroom_chatroom:send>` 发同一句话——会导致播出两遍
  - 清寒额外追加 `<favorability:adjust delta=N reason="..."/>` 记录好感度变化
  - Soul 只保留基础人格，love-show 专属 prompt（好感度、互动规则、输出格式）均在 MODE.md instruction 中
- **Mode admirer** (`modes/admirer/`) — 追求者模式（原 tietou），Ghost 无关：
  - bringup: `live/douyin_loveshow`, `chatroom/chatroom`
  - Reachy Mini 作为 host-cell channel 注入（非 App），`MOSS_REACHY_MINI_ENABLED` 条件启用
  - 允许 app: `live/*`, `chatroom/*`, `body/*`
  - instruction 不写死任何 Ghost 名，任何追求者 Ghost 均可使用
- **Mode beloved** (`modes/beloved/`) — 被追求者模式（原 qinghan），Ghost 无关：
  - bringup: `chatroom/chatroom`
  - 内置好感度系统（favorability channel），追踪对当前互动对象的好感度
  - Reachy Mini 同上（host-cell channel，按需启用）
  - 允许 app: `chatroom/*`, `body/*`
  - instruction 不写死任何 Ghost 名，任何被追求者 Ghost 均可使用
- **单机验证（2026-06-01）** — 已通过：
  - Ghost B 成功调用 `apps.chatroom_chatroom.send()`，COMMAND-RESULT 返回 `已发送: 铁头，我在听。开始吧。`
  - chatroom app 订阅 `chatroom/love_show/messages` 正常，Zenoh pub/sub 链路完整
  - **启动命令**：`MOSS_MODE_NAME=qinghan uv run moss-run-ghost qinghan --mode qinghan`（需要 MOSS_MODE_NAME 提前设置，否则 cell_address 计算为 `host/default` 而非 `host/qinghan`，导致 channel_proxy 失败）
  - Ghost B soul 人设验证：高冷语气符合设定，好感度逻辑待上线后观察
  - ~~已知小问题：Ghost B 偶发使用 `<voice>` 包裹语法~~ → 已修复（2026-06-02）：Ghost A/B soul 均已添加输出格式约束
  - ~~Ghost B `<say voice="...">` 无语音输出~~ → 已修复（2026-06-13）：根因 `SpeechChannel.say()` 不接受 `voice` 参数，改为 `<say>文本</say>` body 内容形式
  - ~~Ghost B soul 命令路径为短名 `chatroom.send`，与 Ghost A 的全限定路径不一致~~ → 已修复（2026-06-09）：统一路径；后续因 AppStore ChannelProxy 无法调用 app channel，改为 host-cell `chatroom_reply:send`
  - ~~Ghost A MODE.md bringup 使用 `live/douyin`（无 DanmuFilter，逐条原始弹幕）~~ → 已修复（2026-06-10）：改为 `live/douyin_loveshow`（内置 DanmuFilter ADVISOR 模式，去重聚合 + 军师团格式输出）。douyin_loveshow 使用 InputSignal，由全局 SafetyStopNucleus 处理，无需 LiveSignalNucleus
- ~~Ghost A/B soul 躯体控制指令待定~~ → 已实现（2026-06-13）：
  - Soul 层：tietou.md / qinghan.md 各新增「身体语言」小节，描述躯体表达的性格风格（铁头：情绪外露、天线抖、动作幅度大；清寒：克制精准、天线微表情、不做大幅度动作），不列具体命令
  - 行为层：参照 live_stream 模式，tietou / qinghan 的 MODE.md 各新增 `instruction` 字段，包含动作-语音输出规范（动作在前话在后、每句≤25字、自闭合标签）、身体表达风格指南、命令速查表（emotion / head_move / antennas_move / head_reset）
  - 差异性：铁头 12 个外露情绪 emoji + 多 head_move；清寒 8 个克制 emoji + 优先 antennas_move
  - 约束：dance 暂不对两个 ghost 开放
- ~~TTS 与动作同步~~ → 已实现（2026-06-13）：
  - 沿用 live_stream 同步模式，动作为先、语音在后，不同 channel 并行执行。注意：chatroom 自带 TTS 播报，对对方说话只用 `<apps.chatroom_chatroom:send>`，不再同时使用 `<say>`（避免播出两遍）；对军师/自言自语才用 `<say>`
  - `blocking=True` 不变——跨 channel 不互斥，并行天然成立
  - 改动：tietou.md / qinghan.md soul 输出格式补全 `<reachy_mini:动作/>`，消除 soul 与 MODE.md instruction 不一致
- ~~直播流程脚本~~ → 已实现（2026-06-13）：注入 tietou MODE.md `instruction`，6 阶段（开播/互动循环/主动冒泡/挫折处理/高光时刻/下播），不硬编码到 soul。流程指引侧重节奏感和军师团互动，不写死台词
- 后续迭代：军师团投票制、第三台机器人联动、小黄车带货

## Ghost A Complete Signal Chain

Ghost A（铁头）的完整生命周期链路设计——从启动到输出的全路径。

### 架构图（字符画）

```
+------------------+     +------------------+     +------------------+
|   启动阶段       |     |    输入层        |     |  Mindflow 仲裁层 |
|                  |     |                  |     |                  |
| Mode: tietou    |     | 抖音 WebSocket   |     | InputSignalNucleus|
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

Mode `tietou` 的 `MODE.md` 声明：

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

**Reachy Mini 躯体**不再是独立 App，而是通过 `modes/tietou/channels.py` 注入 host cell 的 `reachy_mini_chan`：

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
| Chatroom | `apps.chatroom_chatroom:send text="..."` | Ghost B | Zenoh P2P 广播（app channel，CTML 直接调用）。chatroom 自带 TTS 播报，观众也能听到 |
| TTS | `say` (body content) | 观众 | 仅对军师团/自言自语时使用。对对方说话时不使用 `<say>`，避免与 chatroom TTS 重复播报 |
| 躯体 | `reachy_mini:<动作>` | 观众 | 头部转动、天线、表情等（host cell channel 命令） |

Chatroom App 注册的 `send` 命令通过 `apps.chatroom_chatroom:send` 路径被 CTML 直接调用。接收路径（Zenoh sub → input_signal）仍由 Chatroom App 负责，自消息由 `msg_sender == sender_name` 在代码层过滤。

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
| 1 | 启动自动 bringup | `moss --mode admirer apps list` 显示 douyin_loveshow + chatroom 为 RUNNING；reachy_mini 作为 host cell channel 已挂载 |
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
|  3. 调用 apps.chatroom_chatroom:send(text) 回复铁头（chatroom 自带 TTS） |
|  4. 调用 favorability:adjust(delta, reason) 记录    |
+--------------------------------------------------+
                        |
        +---------------+---------------+
        |                               |
        v                               v
+------------------+          +------------------+
|  favorability    |          |  chatroom app    |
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
3. LLM 调用 apps.chatroom_chatroom:send(text) 把回复发给铁头（chatroom 自带 TTS 播报，观众同时听到）
4. LLM 调用 favorability:adjust(delta, reason) 更新好感度
   → 返回 "好感度已调整: 50% → 55% (变化: +5)。判定: 表达真诚且具体"
```

注意：清寒只使用 `<apps.chatroom_chatroom:send>` 发回复，不再单独 `<say>`（chatroom 自带 TTS，避免同一句话播出两遍）。favorability:adjust 最后（记录判定）。无好感度变化时跳过 adjust。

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

## Output Style & Danmaku Quality

### A 的输出统一为自然说话，不切模式

A 对 B 说的话：直接通过 `<apps.chatroom_chatroom:send>` 发给 B（chatroom 自带 TTS 播报，观众同时听到）
A 对观众的读白 / 弹幕反应：只 `<say>` 播出，不发给 B

两种输出形式在 soul 里通过语气和语境自然区分，LLM 不需要切换模式。

对话节拍由 Mindflow 优先级仲裁自然驱动：B 消息 WARNING(2) > 弹幕 NOTICE(1)，B 的响应时长就是天然的弹幕积累窗口，无需额外的状态机或计时器。

### 弹幕过滤设计

**第一层：结构过滤（代码层）**

`barrage_classify` 已将弹幕分类，进入军师团上下文的只取 `chat` 类型。在 `chat` 类里进一步过滤：

- **去噪**：纯表情、短反应词（「哈哈哈」「666」「awsl」）按长度 + 正则过滤
- **去重聚合**：语义相近的合并，变成「×12人建议：快说散热风扇」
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

## Test Plan: Same-Machine Dual-Ghost Verification

**约束**：一台电脑 + 一台 Reachy Mini。在双机双机器人就绪之前，通过两种互补路线完成可验证的部分。

### 路线 1：双 Workspace 隔离（验证完整启动 + Zenoh P2P）

核心思路：两个 MOSS 进程各自使用独立的 workspace 目录，通过 `MOSS_WORKSPACE` 环境变量指向不同路径。

**为什么双 workspace 能解决昨天的三类冲突：**

| 冲突点 | 昨天原因 | 双 workspace 如何解决 |
|--------|---------|---------------------|
| AppStore 锁 | `moss_runtime.py` 硬编码 `namespace="MOSS/app_store/main"`，两个进程争同一个锁文件 | 不同 workspace → 不同 `runtime/locks/` → 无冲突 |
| Circus 端口 | `circus.ini` 固定 20771/20772 | Ghost B workspace 的 `circus.ini` 改为 20774/20775 |
| Zenoh 端口 | `zenoh_config_main.json5` 固定 listen 20772 | Ghost B workspace 改为 listen 20773 + connect 20772 |

**不需要改框架代码。** 所有配置差异都在 workspace 级别，`.venv` 保持原样。

**Workspace 结构：**

```
项目根/
├── .moss_ws/                  # Ghost A 的 workspace（默认）
│   ├── configs/
│   │   ├── circus.ini         # endpoint=20771, pubsub=20772
│   │   └── zenoh_config_main.json5  # listen 20772
│   ├── runtime/               # A 的锁、会话、记忆
│   ├── apps/                  # chatroom, douyin 等
│   ├── ghosts/                # tietou/soul.md, qinghan/soul.md（基础人格）
│   └── src/                   # MOSS 核心 + modes
│
└── .moss_ws_ghost_b/          # Ghost B 的 workspace
    ├── configs/
    │   ├── circus.ini         # endpoint=20774, pubsub=20775
    │   └── zenoh_config_main.json5  # listen 20773 + connect 20772
    ├── runtime/               # B 的锁、会话、记忆（独立）
    ├── apps/ → symlink        # 共享
    ├── ghosts/ → symlink      # 共享（soul.md 在此）
    └── src/ → symlink         # 共享
```

**启动命令（新 — Ghost/Mode 正交）：**

```
# 终端 A — 铁头（默认 workspace，连 Reachy Mini，Zenoh listen 20772）
uv run moss-run-ghost tietou --mode admirer

# 终端 B — 清寒（独立 workspace，MOSS_REACHY_MINI_ENABLED=0，Zenoh listen 20773 → connect 20772）
MOSS_WORKSPACE=.moss_ws_ghost_b MOSS_REACHY_MINI_ENABLED=0 \
  uv run moss-run-ghost qinghan --mode beloved
```

chatroom sender 自动使用 Ghost 名（`tietou`/`qinghan`），无需再设 `MOSS_MODE_NAME`。
换 Ghost 组合只需改 ghost 名，Mode 不动：`moss-run-ghost tietou2 --mode admirer`。

**Reachy Mini 互换：** USB 从 A 拔下插到 B 端，B 端去 `MOSS_REACHY_MINI_ENABLED` 重启即可。A 端加上 `MOSS_REACHY_MINI_ENABLED=0`。

### 路线 2：单实例 + Zenoh 对话模拟器（验证 chatroom 链路 + 对话闭环）

核心思路：只启动一个 MOSS 实例（Ghost A 或 Ghost B），用轻量 Python 脚本连入同一个 Zenoh 网络，模拟对端 Ghost 收发消息。

**适用场景：**
- 快速验证 chatroom channel 的 Zenoh pub/sub 路径
- 验证 input_signal 优先级（WARNING vs NOTICE）
- 验证 favorability 系统（启动 Ghost B，脚本模拟铁头发消息）
- 不想同时维护两个完整 MOSS 进程时

**模拟器脚本功能：**
1. 连接到 `127.0.0.1:20772`（MOSS 实例的 Zenoh listen 端口）
2. 订阅 `chatroom/{room_id}/messages`，打印收到的消息
3. 提供输入接口，向 chatroom 发送模拟消息

**使用方式：**

```
# 终端 A — 启动一个 MOSS 实例（如清寒测试 favorability）
uv run moss-run-ghost qinghan --mode beloved

# 终端 B — 运行模拟器，扮演铁头发消息
uv run python tests/dual_ghost/chatroom_sim.py --as tietou --room love_show
```

### 分阶段验证

#### Phase 1: 单实例基础验证（路线 2，无需双 workspace）

| # | 验证项 | 操作 | 通过标准 |
|---|--------|------|---------|
| 1 | Ghost A 独立启动 | 启动 Ghost A + Reachy Mini | TUI 正常，reachy_mini channel 挂载成功 |
| 2 | Ghost B 独立启动 | 启动 Ghost B | TUI 正常，favorability channel 挂载，初始值 50% |
| 3 | Ghost A body 控制 | TUI 输入 `<reachy_mini:emotion emotion="happy"/>` | Reachy Mini 执行表情动作 |
| 4 | Ghost A TTS | TUI 输入 `<speech:say text="测试语音"/>` | 扬声器播放 |
| 5 | Ghost B favorability | TUI 输入 `<favorability:get/>` → `<favorability:adjust delta="5" reason="测试"/>` → `<favorability:get/>` | 50% → 55%，调整记录可审计 |
| 6 | Ghost B 好感度分段 prompt | favorability 设为 42%/76% 分别验证 context_messages | 冷淡段/松动段 prompt 正确注入 |

#### Phase 2: Chatroom 通信（路线 2 模拟器，或路线 1 双实例）

| # | 验证项 | 操作 | 通过标准 |
|---|--------|------|---------|
| 7 | chatroom send → Zenoh pub | Ghost A TUI 输入 `send` 命令 | 模拟器收到消息 |
| 8 | Zenoh pub → chatroom input_signal | 模拟器发消息 | Ghost A/B TUI 出现 `[chatroom]` signal |
| 9 | input_signal priority=WARNING | 模拟器发消息时 Ghost A 正在处理弹幕 | B 消息抢占，A 优先处理 |
| 10 | Soul 三联输出完整性 | Ghost TUI 模拟输入对端消息，观察 CTML 输出 | 依次执行 chatroom_reply:send → say → [favorability:adjust]，无 INTERPRET_ERROR |

#### Phase 3: 双实例完整闭环（路线 1） — ✅ 已完成（2026-06-14）

| # | 验证项 | 操作 | 通过标准 | 结果 |
|---|--------|------|---------|------|
| 11 | 双实例同时启动 | 两个 screen 会话分别启动 Ghost A + Ghost B | 均无报错，两个 TUI 正常运行 | ✅ 通过 |
| 12 | A → B 消息 | Ghost A 自然对话触发 `chatroom_reply:send` | Ghost B TUI 出现 `[chatroom] [host/ghost_a]: xxx` | ✅ 通过 |
| 13 | B → A 回复 | Ghost B 自然对话触发 `chatroom_reply:send` | Ghost A TUI 出现 `[chatroom] [host/ghost_b]: xxx`，Ghost A 作出回应 | ✅ 通过 |
| 14 | B favorability 全流程 | Ghost B 收到消息后 favorability:adjust + send 回复 | 好感度变化（+1/+5 等梯度） + 回复同时发出 | ✅ 通过 |
| 15 | B 无 reachy_mini 冲突 | `MOSS_REACHY_MINI_ENABLED=0` 启动 Ghost B | B 只输出 `<chatroom_reply:send>` + `<say>`，不产生 reachy_mini 命令 | ✅ 通过 |
| 16 | 完整 A↔B 对话闭环 | 双 ghost 持续自然对话数轮 | 双方 chatroom_reply:send 均成功，消息双向流动 | ✅ 通过 |

#### Phase 4: Reachy Mini 硬件互换 — ⏭️ 跳过（2026-06-14）

硬件可用/不可用两端的代码路径已在 Phase 3 完整覆盖（A 连硬件正常控制、B 设 `MOSS_REACHY_MINI_ENABLED=0` 正确降级）。互换仅为对称操作——改环境变量重启，无新代码路径。

| # | 验证项 | 操作 | 通过标准 | 结果 |
|---|--------|------|---------|------|
| 18 | A 连硬件，B 虚拟 | 默认配置 | A 正常控制机器人，B 返回降级信息 | ✅ Phase 3 已验证 |
| 19 | USB 换到 B 端 | 重启 B 不带 `MOSS_REACHY_MINI_ENABLED=0` | B 正常控制机器人，A 返回降级信息 | ⏭️ 纯对称，跳过 |

### Reachy Mini 硬件降级

当前 `reachy_mini_chan` 通过 `on_bootstrap` 延迟初始化硬件连接。当 `MOSS_REACHY_MINI_ENABLED=0` 时，`providers.py` 不注册 ReachyMini 相关 Provider，channel 启动时检测到硬件不可用返回降级信息（如 `"Reachy Mini 未连接"`），不影响进程存活和其他 channel。

对应的 `channels.py` 和 `providers.py` 使用环境变量条件导入：

```python
# modes/ghost_a/channels.py（Ghost B 同理）
import os
from MOSS.manifests.channels import *

extra_channels = []
if os.environ.get("MOSS_REACHY_MINI_ENABLED", "1") != "0":
    from moss_in_reachy_mini.channel import reachy_mini_chan
    extra_channels.append(reachy_mini_chan)

main.import_channels(*extra_channels)
```

### 同机能验证 vs 必须双机

**同机可验证（~80% 集成面）：** 双实例启动隔离、Chatroom Zenoh P2P 通信、Priority 抢占、Favorability 系统、Soul 三联输出、TTS 播报、躯体动作（单侧）、完整对话闭环

**同机测不了（需双机双 Reachy Mini）：** Zenoh LAN UDP multicast peer discovery、跨机网络延迟对节奏影响、两台机器人同时互动、两台电脑独立音频输出的空间感

### 双机部署（硬件就绪后）

同机验证通过后，过渡只改 Zenoh 配置：

1. 两台电脑各自配置 `zenoh_config_main.json5` 的 `connect.endpoints` 为对端 LAN IP
2. Ghost B 端合并回单 workspace（去掉 `MOSS_WORKSPACE=.moss_ws_ghost_b`）
3. 其余启动命令、chatroom room_id 完全不变

```json5
// 电脑 A (IP: 192.168.1.100)
connect: { endpoints: ["tcp/192.168.1.101:20772"] }

// 电脑 B (IP: 192.168.1.101)
connect: { endpoints: ["tcp/192.168.1.100:20772"] }
```

### 已修复问题

- ~~Ghost B 偶发 `<voice emotion="..."><say>` 包裹语法触发 INTERPRET_ERROR~~ → 已修复（2026-06-02）：Ghost A/B soul 均添加了正确的 CTML 输出格式约束
- ~~Ghost B `<say voice="calm">` 无语音输出~~ → 已修复（2026-06-13）：根因是 `SpeechChannel.say()` 只接受 body 内容（`chunks__`），不接受 `voice` 参数。`voice="calm"` 作为无效属性静默失败。修复为 `<say>回复文本</say>`（body 内容，无属性），语音正常
- ~~Chatroom 回声（Ghost B 收到自己的 chatroom_reply）~~ → 已修复（2026-06-13）：chatroom app 新增 `exclude_senders` 配置项，过滤本机 host-cell sender
  - **再修（2026-06-13）**：`exclude_senders: [host/ghost_a]` 是双 ghost 共享配置，导致 Ghost B 端将 Ghost A 的消息全部过滤（断链 A→B）。根因分析：内置 `msg_sender == sender_name` 已通过进程唯一的 `matrix.this.address` 正确处理回声过滤，`exclude_senders` 多余且误伤跨机通信。修复为 `exclude_senders: []`
- **信号链路全追踪（2026-06-13）** — 已通过：
  - 弹幕 → Ghost A：douyin_loveshow → DanmuFilter ADVISOR 模式 → InputSignal(NOTICE=1) → SafetyStopNucleus → LLM ✅
  - Ghost B → Ghost A：chatroom_reply:send → Zenoh pub → chatroom app sub → InputSignal(WARNING=2) → 抢占弹幕 ✅
  - Ghost A → Ghost B：同上反向，`exclude_senders` 修复后畅通 ✅
  - Ghost A 上下文：soul + MODE.md instruction + chatroom 历史 + 弹幕，favorability 正确排除 ✅

- ~~Ghost A `<say voice="warm">` 同 Ghost B~~ → 已修复（2026-06-13）：根因同为 `SpeechChannel.say()` 不接受 `voice` 参数。Ghost A 的 soul 和 MODE.md instruction 均已改为 `<say>回复文本</say>`（body 内容，无属性）
- ~~Chatroom app 缺少 Priority.WARNING~~ → 已修复（2026-06-13）：Chatroom app 收到远端消息时未指定 priority，B 消息无法抢占弹幕（WARNING=2 > NOTICE=1）。修复为 `matrix.session.add_input_signal(..., priority=Priority.WARNING)`
- ~~Ghost A chatroom config 配置为 ghost_b~~ → 已修复（2026-06-13）：默认 workspace 的 `chatroom.yml` 中 `ghost_name: ghost_b` 和 `exclude_senders: [host/ghost_b]` 是之前 Ghost B 测试遗留，已修正为 `ghost_name: ""` + `exclude_senders: [host/ghost_a]`
- **静态验证（2026-06-13）** — 已通过：
  - Channel 挂载正确：Ghost A 挂载 chatroom_reply + reachy_mini（条件）；Ghost B 挂载 favorability + chatroom_reply + reachy_mini（条件）
  - Provider 注册正确：`MOSS_REACHY_MINI_ENABLED` 条件导入，两边一致
  - Favorability 系统：`ALLOWED_DELTAS` 梯度校验正确（-10/-5/-1/0/1/5/10），`context_messages` 四个区间（<50%/50-70%/70-85%/>85%）prompt 注入正确
  - Chatroom 回声过滤：`msg_sender == sender_name`（`sender_name` 取自 `matrix.this.address`，每进程唯一），无需额外配置
  - Soul 输出格式：两个 ghost 均已统一为 `<say>body</say>`（无 voice 属性）
	- Priority 抢占：`Priority.WARNING` 已加入 chatroom app 的 `add_input_signal` 调用
	- ~~moss-upgrade 合并后 Ghost 发现失败~~ → 已修复（2026-06-14）：`moss-upgrade` 合并到 `upgrade-nhd` 后，`framework/apps/conversation/local_store.py` 依赖已删除的 `ghoshell_moss.core.blueprint.conversation` 模块导致 `ghost_a`/`ghost_b` 导入静默失败。修复：本地定义 `Conversation`/`ConversationMeta` ABC，`Moment` 导入路径改为 `ghoshell_moss.core.blueprint.memento`，`previous_logos()` 改为 `previous_executed_logos()`
	- **运行时验证 — Ghost A 单实例（2026-06-14）** — 已通过：
	- 启动正常：chatroom/chatroom + live/douyin_loveshow 均为 RUNNING，chatroom_reply + reachy_mini channel 挂载
	- TTS 语音：`<say>测试语音</say>` 编译执行成功
	- 躯体控制：`<reachy_mini:emotion emoji="😊"/>` 编译执行成功，Reachy Mini 动作正常
	- Chatroom 发送：`<chatroom_reply:send text="清寒你好"/>` 返回 `已发送: 清寒你好`
	- **运行时验证 — Chatroom 通信（2026-06-14）** — 已通过：
	- send → Zenoh pub → 模拟器收到：`[chatroom] [host/ghost_a]: xxx`
	- 模拟器 pub → input_signal：Ghost A TUI 出现 `[chatroom] [ghost_b]: hi`
	- Priority.WARNING 生效：chatroom signal 正常注入
	- Soul 三联输出：`<reachy_mini:emotion/> <say>...</say> <chatroom_reply:send text="..."/>` 顺序正确
	- 回声过滤验证通过：`exclude_senders` 正确过滤 `host/ghost_a`，不再出现自收回声
		- ~~Ghost B 回音循环~~ → 已修复（2026-06-14）：`chatroom.yml` 的 `exclude_senders` 仅包含 `host/ghost_a`，Ghost B 运行时自己的 `chatroom_reply:send`（sender=`host/ghost_b`）未被过滤。添加 `host/ghost_b` 后回音消除。双 ghost 共享 workspace 时需同时排除两者
	- **运行时验证 — Ghost B 单实例（2026-06-14）** — 已通过：
		- Favorability 系统：`get` → `adjust delta="5"` → `get` 完整周期通过（50% → 55% → 55%），`adjust delta="3"` 正确拒绝并列出合法梯度
		- 躯体控制：`reachy_mini:antennas_move` 编译执行成功，Reachy Mini 天线动作正常
		- Chatroom 接收：模拟器（`--as ghost_a`）发送消息 → Ghost B TUI 出现 `[chatroom] [ghost_a]: xxx`
		- Soul 四联输出：`<reachy_mini:antennas_move/> <chatroom_reply:send text="..."/> <say>...</say> <favorability:adjust delta=N reason="..."/>` 顺序正确，三通道 + 好感度全部执行
		- 好感度上下文注入：favorability context_messages 按区间向 LLM 注入风格指令，Ghost B 回应语气符合好感度区间

### 待处理

当前验证进度：Phase 1 + Phase 2 + Phase 3 全部完成，Phase 4 跳过（对称场景）。后续待办：

- ~~双机部署验证（Zenoh LAN 配置 + 两台 Reachy Mini 同时互动）~~ — ✅ 已完成（2026-06-21）
- 无人值守稳定性：screen 会话中 Ghost B 出现的 EOFError 和未处理异常会触发 prompt_toolkit 的 `_handle_exception` → `_do_wait_for_enter("Press ENTER to continue...")`，阻塞事件循环后续渲染，需排查根异常并处理
- 双机部署中发现的优化项（见下方「Optimization Backlog」）

### Optimization Backlog（2026-06-21，双机部署后复盘）

#### ✅ 已完成清理（2026-06-21）

双机部署后发现的残留问题，已修复：

- **命令路径统一**：MODE.md instruction 中所有 `chatroom_reply:send`（不存在的 channel）改为 `apps.chatroom_chatroom:send`
- **输出顺序统一**：qinghan soul 和 MODE.md 的 send/say 顺序改为 say 在前、send 在后，与 tietou 一致
- **sender 格式统一**：两端 soul 统一为不带 `host/` 前缀的格式（`tietou` / `qinghan`），与 chatroom 实际发出的 sender 一致
- **soul 自过滤规则移除**：chatroom app 代码层已过滤自消息，soul 中的过滤规则是死代码
- **`exclude_senders` 移除**：ChatroomConfig 模型、过滤逻辑、yml 中全部移除（`msg_sender == sender_name` 已足够）
- **`ghost_name` 配置移除**：sender 由 `MOSS_MODE_NAME` 环境变量直接决定（如 `tietou` / `qinghan`），无需在配置文件中手动维护

#### ✅ 已完成优化（2026-06-21 / 2026-06-22）

##### 1. Ghost 独立定义 + Soul 解耦

- `ghost_a.py` → 两个独立 ghost 包：`ghosts/tietou/__init__.py` + `ghosts/qinghan/__init__.py`
- 各自不设 `soul_path`，默认取 workspace `ghosts/{name}/soul.md`
- Soul 移至 `ghosts/tietou/soul.md`、`ghosts/qinghan/soul.md`（原 `souls/` 目录已清理）
- Soul 只保留基础人格（性格、语言风格、身体语言），love-show 专属内容解耦到 MODE.md instruction
- Ghost 不再依赖 `MOSS_MODE_NAME` — 两个完全独立的 ghost

##### 2. MODE 重命名

- 目录：`modes/ghost_a/` → `modes/tietou/`，`modes/ghost_b/` → `modes/qinghan/`
- MODE.md `name` 字段：`tietou` / `qinghan`
- Soul sender 引用：`ghost_a` → `tietou`，`ghost_b` → `qinghan`

##### 3. MODE.md instruction 吸收 love-show prompt

- 铁头 MODE.md：新增场景身份、行为规则、输出格式、与清寒互动
- 清寒 MODE.md：新增场景身份、好感度系统（完整）、行为规则、输出格式、与铁头互动

##### 4. Prompt 表现优化

- 铁头身体语言：新增 4 个场景（被夸奖、长时间等待、被军师团起哄、恍然大悟）
- 清寒身体语言：新增天线差值语义、弹幕套路反应、好感度-反应速度关联

### Phase 3 关键发现（2026-06-14）

- **Symlink 陷阱**：`.moss_ws_ghost_b/configs/` 下指向 Ghost A workspace 的 symlink（`conversation`、`face_recognizer`、`reachy_mini_emotions`、`instructions`）会触发 `LocalStorage._safe_path()` 的 `Path.resolve()` 检查，报 `Path escape detected`。**必须用真实目录替换所有 symlink**。
- **`MOSS_WORKSPACE` 必须是绝对路径**：在 screen 会话中，`MOSS_WORKSPACE=.moss_ws_ghost_b` 因 CWD 不是项目根而失败。正确写法：`MOSS_WORKSPACE=/absolute/path/.moss_ws_ghost_b`
- **双 ghost 机器人冲突**：两台 ghost 同时注册 `reachy_mini` channel 会导致机器人收到冲突指令。Ghost B 必须 `MOSS_REACHY_MINI_ENABLED=0` 以禁用硬件控制
- **MODE.md instruction 硬件降级有效**：B 的 instruction 中已写「硬件不可用时省略躯体动作标签，直接输出 chatroom_reply:send + say」，配合 `MOSS_REACHY_MINI_ENABLED=0` 完全生效
- **Chatroom 回声过滤**：内置 `msg_sender == sender_name`（`sender_name` 取自 `matrix.this.address`，每进程唯一）正确处理回声，无需额外配置 `exclude_senders`
- **未处理异常阻塞 TUI**：screen 会话中 Ghost B 启动时的 EOFError 等未处理异常被 prompt_toolkit `_handle_exception` 捕获后调用 `_do_wait_for_enter`，阻塞渲染循环，需排查根异常

## Rejected Alternatives

- **主从架构（A 直接调用 B 的命令）** — B 失去自主性和娱乐性，观众会觉得 B 是 A 的提线木偶
- **单电脑控制双机** — USB/串口资源冲突，一台电脑无法稳定控制两台 Reachy Mini
- **中心服务器做聊天室中转** — Zenoh P2P 已满足需求，引入服务器增加部署和运维复杂度
- **聊天室用 MOSS TopicService 实现** — TopicService 的 key 按 `session_scope` 隔离，不同 Matrix 的 session_scope 不同，无法直接跨机互通；chatroom app 直接使用 Zenoh session + 固定 key 前缀绕过此限制
- **B 端也用直播间弹幕驱动** — B 应该独立判定，不能看到军师团的「作弊信息」
- **好感度由 A 端计算** — A 端计算会倾向给自己加分，观众不信服