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

B 的 LLM prompt 中嵌入好感度判定规则：
- 初始值 50%（或由角色设定调整），根据 A 的言行加减分
- 判定维度：真诚度、幽默感、逻辑性、是否在重复弹幕套路
- 好感度状态存储在 B 的 memory channel 中（session_scope 隔离）
- 好感度变化影响 B 的回应风格和行为倾向

好感度达到阈值触发剧情节点（关系升级、贴贴等），由直播流程脚本的 system prompt 规则控制，不硬编码。

**Why:** 好感度是直播的核心悬念。B 独立判定保证公正性（观众能看到 B 不是被 A 操控的），加减分逻辑的不可预测性制造「翻车」娱乐效果。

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
  - 好感度规则完整写入 soul，初始值 50%，分五段影响回应风格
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

### 优化项 2：好感度影响对话节拍密度

B 的 chatroom 消息里附带好感度标记（如 `[affection:high]`），A 解析后动态调整弹幕收集窗口时长和超时阈值：

| 好感度段 | 弹幕窗口 | B 超时阈值 |
|---------|---------|-----------|
| <50% | 8s（A 更谨慎，多收集意见）| 45s |
| 50–70% | 5s | 35s |
| 70–85% | 3s（A 更积极）| 25s |
| >85% | 2s | 20s |

好感度提升，对话节奏加快，制造关系升温的视觉感。

### 优化项 3：B 沉默超时感知

B 没有回复时，`ConversationRhythmNucleus` 超时后触发 A 开口，A 的 soul 根据当前好感度决定反应——好感度高时主动追问，低时等待观众建议。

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