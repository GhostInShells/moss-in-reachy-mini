---
created: 2026-05-27
depends:
- moss-upgrade
description: 统一直播平台接入层：集成 B 站直播弹幕采集，与已有抖音直播通过 switch 切换，两平台互斥运行。
milestone: null
priority: P1
status: completed
title: Live Platform Switch
updated: '2026-06-02'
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

### 5. B 站接入方案：双模式 + blivedm 封装

B 站接入通过 `blivedm` 库封装，支持两种模式，由 app 目录下 `.env` 的 `BILIBILI_MODE` 控制：

**生产模式（`open_live`）：官方直播开放平台**
- 使用 `open-live.bilibili.com` 官方 WebSocket API
- 凭证：`access_key_id` + `access_key_secret`（开发者平台申请，固定不变）
- 身份码：`identity_code`（每次开播在直播姬生成，每播更新）
- 仅能监听自己的直播间，事件完整（含点赞、进房）

**测试模式（`room_id`）：直连 WebSocket**
- 直连 `broadcastlv.chat.bilibili.com`，可监听任意直播间
- 用于开发调试，无需身份码
- 点赞等部分事件支持有限

底层不自行实现 WebSocket 协议，直接封装 `blivedm`（从 GitHub 安装，PyPI 版本 0.1.0 过时）。

**Why:** B 站协议（二进制头 + JSON + Brotli 压缩）维护成本高，`blivedm` 是成熟实现。双模式让生产合规（官方 API）、测试灵活（任意房间），切换只需改 `.env`。

### 6. B 站配置：环境变量而非 YAML

B 站凭证存在 `.moss_ws/apps/live/bilibili/.env`，不走 YAML 配置：

```
BILIBILI_MODE=open_live        # open_live | room_id
BILIBILI_ACCESS_KEY_ID=        # 开发者平台密钥
BILIBILI_ACCESS_KEY_SECRET=    # 开发者平台密钥
BILIBILI_IDENTITY_CODE=        # 主播身份码，每次开播更新
BILIBILI_TEST_ROOM_ID=         # 测试模式用房间号
```

模板见 `.moss_ws/apps/live/bilibili/.env.example`，`.env` 已在 `.gitignore` 中。

抖音保留 YAML 配置（`douyin_live_config.yml`）不变，平台切换配置保留：
- `.moss_ws/configs/live_platform/live_platform_config.yml` — `platform: douyin | bilibili`

**Why:** B 站凭证含敏感密钥（access_key_secret），不适合放 YAML 提交到 git。抖音的 live_id 不是密钥，YAML 足够。

## Implementation Notes

- B 站弹幕协议由 `blivedm` 封装，无需自行处理二进制帧、Brotli 解压、心跳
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
- **自己实现 BilibiliLiveWebFetcher** — B 站协议（二进制帧 + Brotli + 心跳）维护成本高，`blivedm` 已有成熟实现，直接封装即可
- **为每个平台各创建一个 channel** — ghost 需要感知平台差异，违背统一抽象原则
- **合并配置文件** — 平台参数差异大，合并后字段命名混乱且难以区分哪些是哪个平台专用
- **`platform_switch` app（统一切换层）** — 两个独立 mode（`douyin_chat` / `bilibili_chat`）已足够，切换平台只需换 `--mode` 参数，引入额外 app 增加复杂度但无收益