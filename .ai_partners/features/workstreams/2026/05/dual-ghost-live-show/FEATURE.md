---
title: Dual Ghost Live Show
status: draft
priority: P1
created: 2026-05-27
updated: 2026-05-27
depends: [moss-upgrade]
milestone:
description: >-
  双 Reachy 机器人恋爱直播秀：Ghost A 接直播间弹幕军师团 + LLM 驱动追求 Ghost B，Ghost B 本地独立判定 + 好感度系统，双 Ghost 通过房间广播协议通信。
---

# Dual Ghost Live Show

## Motivation

用两台 Reachy 机器人（一公一母）在直播间上演「机娘/机哥恋爱」互动秀。核心玩法：观众弹幕充当 A 的「恋爱军师团」，驱动 A 追求 B；B 在本地独立运行，有自己的性格和好感度判定系统。A 的终极目标是让 B 的好感度拉满。

当前 moss-upgrade 已将单 Ghost（Lynn）跑通，但没有任何 inter-ghost 通信机制。本 feature 需要设计并实现双 Ghost 协同工作的完整链路。

## Design Index

- 双 Ghost 定义：`.moss_ws/src/MOSS/ghosts/` — 需新增 Ghost A（恋爱小白）和 Ghost B（高冷评委）
- 房间广播通信：新建 `framework/room/` 或利用现有 Zenoh pub/sub
- 直播间弹幕接入：已有 `apps/live/douyin/`，需扩展弹幕→军师团投票/统计链路
- 躯体控制：已有 `apps/body/reachy-mini/`，需确认双机分别控制
- UI 层：自研 GUI 方案（非 OBS），后续集成，本 feature 先记录不实现

## Key Decisions

### 1. 双 Ghost 架构：对等角色，非主从

Ghost A（追求者）和 Ghost B（被追求者）是两个对等的 MOSS ghost，各自拥有独立的：
- Soul 人格文件
- LLM 调用链路（A 的 prompt 注入弹幕军师团上下文，B 的 prompt 注入好感度判定规则）
- Channel 依赖（A 需要直播间 channel，B 不需要）
- 躯体控制 channel（各自绑定一台 Reachy Mini）

两者不是主从关系，不存在一个 ghost 调用另一个 ghost 的命令。互动完全通过对等消息传递完成。

**Why:** 主从架构会让 B 失去自主性，变成 A 的「外设」。对等架构让 B 拥有独立的性格、判定逻辑和表现力，直播才有「攻略感」和「翻车」的娱乐性。

### 2. Inter-Ghost 通信：房间广播模型

架构师建议方案：两个 ghost 连接到同一个「房间」，任一 ghost 发送消息即对房间广播，接收方过滤掉自己发出的消息。

具体实现选型待定，两个候选方向：

**方向 A — 基于现有 Zenoh pub/sub：**
- 已有 `ZenohTopicServiceProvider` 和 topic 机制
- 定义 `GhostMessage` topic，两个 ghost 各自 subscribe + publish
- 优点：复用现有基础设施，与 Signal 体系一致
- 缺点：Zenoh 是通用 pub/sub，需要额外设计「房间」隔离和消息路由

**方向 B — 新建轻量 Room 抽象：**
- 在 framework 层新建 `Room` 抽象，底层可用 TCP/WebSocket/Zenoh 任一广播协议
- ghost 通过 `room.join()` 进入房间，`room.broadcast(msg)` 发消息，`room.on_message(callback)` 收消息
- 优点：语义清晰，排己逻辑内置，与 ghost 生命周期自然绑定
- 缺点：引入新抽象层

**Why:** 两个 ghost 的互动是双向、对等的，不是单向 signal 推送。现有 `add_input_signal` 是外部→ghost 的单向通道，不适合 ghost↔ghost 对话。

### 3. Ghost 间消息协议：结构化 JSON

A 发给 B 的消息不是自然语言文本，而是结构化指令：

```json
{
  "sender": "ghost_a",
  "speech": "你今天的漆面真光滑，像刚打过12层蜡。",
  "action": "nod_frantically",
  "emoji": "heart_eyes",
  "intent": "compliment",
  "danmaku_refs": ["霸道总裁流：说她的漆面像12层蜡"]
}
```

B 收到后，在自己的 LLM 判定链路中处理，返回：

```json
{
  "sender": "ghost_b",
  "reaction": "roll_eyes",
  "speech": "你的核心算法里只有打蜡吗？无聊。",
  "emoji": "unamused",
  "score_impact": -10,
  "inner_thought": "又是弹幕教的土味情话，毫无诚意。"
}
```

**Why:** 结构化协议让 B 端可以精确执行动作+语音+表情的同步，而不是从自然语言中猜测意图。`score_impact` 驱动好感度 UI，`inner_thought` 可选择性展示给观众增加娱乐性。

### 4. 直播间弹幕→军师团链路

弹幕数据流：

```
抖音 WebSocket → live/douyin app → add_input_signal(priority=normal)
  → Ghost A mindflow → LLM prompt 注入弹幕上下文
  → LLM 输出结构化 JSON（speech + action + emoji）
  → A 执行动作+TTS + 广播给 B
```

军师团投票制（直播运营玩法）需要额外一层：
- 弹幕聚合统计（识别选项编号 1/2/3 或关键词）
- 30 秒投票窗口 + 结果喂给 LLM
- 这一层放在 Ghost A 的 channel 逻辑中还是独立 app 待定

**Why:** 弹幕直接灌入 LLM 会导致 prompt 过长且信号嘈杂。投票制既能控制 prompt 长度，又能增强观众参与感。但初期可以先做直接注入验证链路，投票制作为迭代。

### 5. B 端好感度系统

B 的 LLM prompt 中嵌入好感度判定规则：
- 初始值 50%，根据 A 的言行加减分
- 判定维度：真诚度、幽默感、逻辑性、是否在重复弹幕套路
- 好感度变化通过 B 的 response JSON 中 `score_impact` 字段输出
- 好感度状态存储在 B 的 memory channel 中（session_scope 隔离）

好感度达到阈值触发剧情节点（告白、贴贴等），由直播流程脚本控制。

**Why:** 好感度是直播的核心悬念。B 独立判定保证公正性（观众能看到 B 不是被操控的），加减分逻辑的不可预测性制造「翻车」娱乐效果。

### 6. 双机躯体控制

两台 Reachy Mini 分别由各自的 ghost 通过各自的 body app 控制。需要在 mode 层面区分：
- `live_douyin_dual` mode：同时启动 ghost_a + ghost_b + 两个 body app + 一个直播 app
- 每个 body app 通过不同的串口/USB 连接各自的 Reachy Mini

具体设备标识和绑定方式待硬件环境确认后细化。

### 7. UI 层：自研 GUI（非 OBS）

项目有自己的 GUI 方案，不在本 feature 中用 OBS 实现。UI 需求记录如下，后续集成：

- 好感度能量条 / 波形图
- LLM 思考过程可视化（军师团弹幕解析中 → 计算求爱策略 → 生成情话）
- A/B 头顶 emoji 表情
- A 的 CPU 占用率（紧张度）模拟
- 投票看板（弹幕选项统计）
- 小黄车带货挂载

**Why:** OBS 浏览器源适合快速原型，但自研 GUI 可以深度集成 MOSS 数据通道，减少中间层。

## Implementation Notes

- Ghost A 的 Soul 人格文件参考现有 `souls/lynn.md` 格式，人设关键词：恋爱小白、直男、赛博显眼包、依赖弹幕军师团
- Ghost B 的 Soul 人格文件：高冷、逻辑派、对土味情话免疫、独立判定
- TTS 与动作同步：需使用支持 `on_speech_start`/`on_speech_end` 回调的 TTS 库，或按字数估算播放时长
- B 端 MQTT/消息监听必须在独立线程，防止阻塞 Reachy SDK 动作执行
- 直播流程脚本（节奏剧本）作为 Ghost A 的 system prompt 规则注入，不硬编码
- 第三台机器人联动（情敌/导师/机器狗）作为后续迭代，本 feature 不涉及
- 小黄车带货（「卖孩子」谢幕环节）属于运营层，不涉及技术架构

## Rejected Alternatives

- **主从架构（A 直接调用 B 的命令）** — B 失去自主性和娱乐性，观众会觉得 B 是 A 的提线木偶
- **B 端也用直播间弹幕驱动** — B 应该独立判定，不能看到军师团的「作弊信息」
- **好感度由 A 端计算** — A 端计算会倾向给自己加分，观众不信服。B 端独立计算保证公正
- **直接用 OBS 做 UI** — 项目已有自研 GUI 方案，OBS 引入额外依赖和中间层
