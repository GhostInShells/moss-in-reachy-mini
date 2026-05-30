---
title: Dual Ghost Live Show
status: draft
priority: P1
created: 2026-05-27
updated: 2026-05-30
depends: [moss-upgrade]
milestone:
description: >-
  双 Reachy 机器人恋爱直播秀。两台电脑各运行独立 MOSS 实例 + 一台 Reachy Mini，
  双 Ghost 通过通用 chatroom app（Zenoh P2P 广播）对等通信。Ghost A 接直播间弹幕军师团，
  Ghost B 本地独立判定好感度。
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

- **Chatroom App**（`moss apps create chatroom/chatroom`）：
  - `main.py` 结构参考 `live/douyin/main.py`：获取 Matrix → 创建 channel → 注册 commands 和 context_messages → `matrix.provide_channel(channel)`
  - `send(text: str)` channel command：Ghost 调用后，app 将消息通过 Zenoh pub 广播到 `chatroom/{room_id}/messages`
  - 启动一个 asyncio 后台任务，持续从 Zenoh sub 拉取远端消息，每条通过 `matrix.session.add_input_signal()` 注入 Ghost；signal 文本中携带 `[sender: ghost_x]` 前缀
  - room_id 通过 YamlConfigStore 读取（创建 `ChatroomConfig` 配置模型），两边配置相同的 room_id 即可互通
  - context_messages 返回当前 room_id、在线状态、最近 N 条消息摘要
- Ghost A 的 Soul：参考 `ghosts/lynn.py` 格式，人设关键词：恋爱小白、直男、赛博显眼包、依赖弹幕军师团
- Ghost B 的 Soul：高冷、逻辑派、对土味情话免疫、独立判定
- TTS 与动作同步：需支持回调或在 LLM 输出中标注时序
- 直播流程脚本作为 Ghost A 的 system prompt 规则注入，不硬编码
- 后续迭代：军师团投票制、第三台机器人联动、小黄车带货

## Rejected Alternatives

- **主从架构（A 直接调用 B 的命令）** — B 失去自主性和娱乐性，观众会觉得 B 是 A 的提线木偶
- **单电脑控制双机** — USB/串口资源冲突，一台电脑无法稳定控制两台 Reachy Mini
- **中心服务器做聊天室中转** — Zenoh P2P 已满足需求，引入服务器增加部署和运维复杂度
- **聊天室用 MOSS TopicService 实现** — TopicService 的 key 按 `session_scope` 隔离，不同 Matrix 的 session_scope 不同，无法直接跨机互通；chatroom app 直接使用 Zenoh session + 固定 key 前缀绕过此限制
- **B 端也用直播间弹幕驱动** — B 应该独立判定，不能看到军师团的「作弊信息」
- **好感度由 A 端计算** — A 端计算会倾向给自己加分，观众不信服
