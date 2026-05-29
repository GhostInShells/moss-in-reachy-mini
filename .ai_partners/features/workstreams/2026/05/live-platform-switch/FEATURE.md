---
created: 2026-05-27
depends:
- moss-upgrade
description: 统一直播平台接入层：集成 B 站直播弹幕采集，与已有抖音直播通过 switch 切换，两平台互斥运行。
milestone: null
priority: P1
status: in-progress
title: Live Platform Switch
updated: '2026-05-29'
---

# Live Platform Switch

## Motivation

当前仅实现了抖音直播弹幕接入（`apps/live/douyin/`），尚无 B 站直播能力。dual-ghost-live-show 需要灵活的直播平台支持——同一时间只在一个平台直播，但需要能通过配置切换。

目标：补齐 B 站直播弹幕采集能力，并构建统一的平台切换层，使上层 ghost 不感知底层是哪个平台。

## Design Index

- 抖音直播 app：`.moss_ws/apps/live/douyin/main.py`
- 抖音核心库：`src/framework/apps/live/douyin_live.py`
- 底层 WebSocket：`src/framework/apps/live/DouyinLiveWebFetcher/`
- 弹幕分类器：`src/framework/apps/live/barrage_classify/`
- 直播配置：`.moss_ws/configs/douyin_live/douyin_live_config.yml`
- B 站直播（新增）：`src/framework/apps/live/bilibili_live.py`
- B 站 app（新增）：`.moss_ws/apps/live/bilibili/main.py`
- 平台统一 channel（新增/重构）：`.moss_ws/apps/live/platform_switch/main.py`

## Key Decisions

### 1. 统一 Channel 抽象：`live_platform` channel

重构现有的 `douyin_live` channel 为统一的 `live_platform` channel：

- Channel 名称固定为 `live_platform`，ghost 始终对接这一个 channel
- Channel 的 description 和 context_messages 由底层平台实例提供
- 底层平台（DouyinLive / BilibiliLive）实现相同的事件回调接口

**Why:** ghost 不应关心底层是哪个平台。统一 channel 名让上层逻辑稳定，平台切换只影响 app 层配置。

### 2. 平台切换机制：配置驱动

在 `.moss_ws/configs/` 下新增 `live_platform/live_platform_config.yml`：

```yaml
platform: douyin  # douyin | bilibili
```

`platform_switch` app 启动时读取此配置，根据 `platform` 值选择初始化 `DouyinLive` 还是 `BilibiliLive`。

两平台互斥：同一时间只有一个平台实例在运行。切换需要重启 app。

**Why:** 配置切换最简单、最可观测。不需要运行时热切换（两个平台不会同时直播），避免引入复杂的动态切换和资源管理逻辑。

### 3. B 站直播实现策略：对齐抖音接口

`BilibiliLive` 实现与 `DouyinLive` 相同的外部接口：

- `on_event` 回调签名一致：`(event, user_history, prompt) -> Awaitable[None]`
- 事件类型对齐：chat / gift / enter / like / social / periodic
- `context_messages()` 返回直播间快照
- `start()` / `stop()` 生命周期方法

B 站特有的弹幕类型（如 SC、舰长续费）映射到现有 `DouyinLiveEventType` 或扩展新的通用事件类型。

**Why:** 接口对齐让 `platform_switch` app 只需一个工厂选择，无需为不同平台写两套 channel 构建逻辑。

### 4. 事件类型通用化

将 `DouyinLiveEventType` 重命名/别名为通用的 `LiveEventType`：

```python
class LiveEventType(enum.Enum):
    super_gift = "super_gift"
    medium_gift = "medium_gift"
    small_gift = "small_gift"
    chat = "chat"
    enter = "enter"
    like = "like"
    social = "social"
    periodic = "periodic"
```

`DouyinLiveEvent` 同理重命名为 `LiveEvent`（或在 `douyin_live.py` 中保留别名向后兼容）。

**Why:** 事件类型在语义上是跨平台通用的（聊天、礼物、进入直播间等是所有直播平台的共性），B 站不需要重新发明一套类型系统。

### 5. B 站 WebSocket 接入方案

B 站直播弹幕通过 WebSocket 接入，协议不同于抖音：

- 连接 `broadcastlv.chat.bilibili.com:2243`（或 wss 端口）
- 需要获取直播间 `room_id`（从短链或主播 UID 解析真实房间号）
- 弹幕协议为 B 站自定义二进制协议（头部 16 字节 + JSON body）
- 需要处理心跳（30s 间隔）

实现方式：在 `src/framework/apps/live/` 下新建 `BilibiliLiveWebFetcher/` 目录，独立于 `DouyinLiveWebFetcher/`。

**Why:** B 站和抖音的 WebSocket 协议完全不同（抖音用 protobuf，B 站用二进制头+JSON），各自维护独立的 fetcher 是最清晰的分层。

### 6. 配置文件分离

抖音和 B 站各自保留独立的配置文件：

- `.moss_ws/configs/douyin_live/douyin_live_config.yml` — 抖音参数
- `.moss_ws/configs/bilibili_live/bilibili_live_config.yml` — B 站参数
- `.moss_ws/configs/live_platform/live_platform_config.yml` — 平台选择

`live_platform_config` 只负责选择平台，平台专属参数由各自配置管理。

**Why:** 平台参数差异大（抖音需要 live_id + cookie，B 站需要 room_id + token），混在一个配置文件里难以维护。

## Implementation Notes

- B 站弹幕协议参考：`broadcastlv.chat.bilibili.com` 的二进制协议（4 bytes 包长度 + 2 bytes 头长度 + 2 bytes 协议版本 + 4 bytes 操作码 + 4 bytes 序列号 + JSON body）
- B 站需支持的操作码：`OP_HEARTBEAT=2`, `OP_HEARTBEAT_REPLY=3`, `OP_SEND_SMS_REPLY=5`（弹幕消息）, `OP_AUTH=7`, `OP_AUTH_REPLY=8`
- 弹幕分类器（`barrage_classify`）是平台无关的，B 站事件直接复用
- `platform_switch` app 应做到：改配置→重启→切换平台，零代码改动
- 先实现 B 站基础弹幕采集（chat + gift + enter），再迭代补齐 social / like 等次要事件
- 保留 `douyin_live` channel 的向后兼容（至少在一个过渡期内），通过配置决定使用新的 `live_platform` 还是旧的 `douyin_live`

## Validation

2026-05-29 验证了抖音直播 app 的完整链路：

- `DouyinLive` 通过 WebSocket 接收弹幕、礼物、进入、点赞等事件
- 弹幕经 `BarrageClassifier` 分类后写入 `EventBuffer`
- 中/超级礼物进入 `realtime_queue` 立即触发 `on_live_event` 回调（priority=99 signal）
- 普通弹幕等事件每 10s 由聚合循环收集，通过 `add_input_signal` 发给 ghost
- 生命周期通过 `channel.build.startup/close` hooks 管理（`provide_channel` 会阻塞，不能在其后启动任务）
- Ghost 能正常接收 signal 并生成回应

**待实现**：专用的直播 signal type 和对应 nucleus（见 `live-signal-nucleus` workstream）

## Rejected Alternatives

- **运行时热切换** — 两平台不会同时直播，热切换增加复杂度但无实用价值
- **B 站复用 DouyinLiveWebFetcher** — 协议完全不同，强行复用会导致 fetcher 内部充满 if-else 分支
- **为每个平台各创建一个 channel** — ghost 需要感知平台差异，违背统一抽象原则
- **合并配置文件** — 平台参数差异大，合并后字段命名混乱且难以区分哪些是哪个平台专用