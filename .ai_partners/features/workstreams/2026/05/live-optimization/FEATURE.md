---
title: Live Optimization
status: in-progress
priority: P1
created: 2026-05-31
updated: 2026-06-02
depends:
- moss-upgrade
description: 直播 signal 链路优化：补齐 B 站弹幕采集，引入专用 live signal type 和 LiveSignalNucleus 替代手动聚合循环。
---

# Live Optimization

## Motivation

当前直播链路有两个问题：

1. **只有抖音**：尚无 B 站直播弹幕采集能力。
2. **手动聚合循环**：抖音 app 在 `main.py` 里维护 10s 聚合循环，把 `EventBuffer` 事件拼成一条 input signal。这套逻辑与 `InputSignalNucleus` 的聚合能力重叠，造成额外延迟和复杂度。

目标：补齐 B 站采集，同时用专用 `live` signal type + `LiveSignalNucleus` 替代手动聚合，让 app 侧只负责"事件 → signal"，nucleus 负责聚合/优先级/prompt。

## Design Index

- 抖音直播 app：`.moss_ws/apps/live/douyin/main.py`
- 抖音核心库：`src/framework/apps/live/douyin_live.py`
- 弹幕分类器：`src/framework/apps/live/barrage_classify/`
- B 站直播（新增）：`src/framework/apps/live/bilibili_live.py`
- B 站 app（新增）：`.moss_ws/apps/live/bilibili/main.py`
- 现有 nucleus 实现参考：`InputSignalNucleus`（ghoshell_moss 包内）

## Key Decisions

### 1. 各平台独立 app，各自发 signal

抖音和 B 站各自是独立的 MOSS app，各自创建自己的 channel，各自通过 `add_signal("live", ...)` 上行推送事件。不做统一 channel 抽象，不做平台切换层。

**Why:** ghost 消费的是 signal，不需要知道 signal 来自哪个平台。各平台独立最简单、最可观测。

### 2. 新增 `live` signal name

当前所有直播事件复用通用 `input` signal name。新增专用 `live` signal name，让 `LiveSignalNucleus` 只处理直播来源的 signal，避免和语音输入等其他 input 混用同一个 nucleus。

### 3. LiveSignalNucleus 核心行为

- 监听 `live` signal
- 礼物类事件（`super_gift`、`medium_gift`）：suppress_seconds=0，立即触发，priority 提升
- 普通弹幕/进入/点赞：suppress_seconds 按 `snapshot_interval`（默认 10s），攒够一批再触发
- Impulse 的 `reaction_instruction` 根据 batch 内容动态选择：纯礼物用 `gift_prompt`，混合用 `idle_task_prompt`
- buffer_size 按条数而非字节

### 4. Prompt 通过 `Signal.prompt` 传递，不嵌入 message body

当前每条聚合 signal 都把 `idle_task_prompt` 拼在事件列表前面，导致每轮发给 ghost 的 Impulse 重复携带相同的指令文本，且 prompt 会被存入 ghost 的对话历史 context 中。

**方案：利用 `Signal.prompt` 字段。** `Signal` 模型已有 `prompt` 字段，在 `Impulse.from_signal()` 中映射为 `reaction_instruction`。ghost 每轮处理时能读到 `reaction_instruction`，但它不会被 `LocalConversation._extract_user_input()` 写入历史 context。

**需要的改动：**
1. `Session.add_input_signal()` 目前未暴露 `prompt` 参数 — 需要扩展该方法接受 `prompt: str = ''`
2. `SignalMeta.to_signal()` 同样需要支持 `prompt` 参数
3. douyin app 的 `on_live_event` 回调和聚合循环改为：event 描述放入 `*values`（message body），`idle_task_prompt` / `gift_prompt` 通过 `prompt=` 参数传递

**Why:** Prompt 是对 ghost 行为的静态指令，不应进入对话历史。`reaction_instruction` 让 ghost 每次处理时能读到，但不会被追加进 context messages。同时 `LiveSignalNucleus` 可结合 signal 的 `prompt` 和自己的 `default_prompt` 做动态选择。

### 5. app 侧简化

`main.py` 删掉聚合循环，改为每条事件直接 `add_signal("live", ...)`。礼物回调不再需要 priority=99 的特殊路径，改由 nucleus 的礼物优先级策略处理。

### 6. B 站 WebSocket 独立实现

B 站弹幕协议为自定义二进制协议（头部 16 字节 + JSON body），与抖音 protobuf 完全不同。在 `src/framework/apps/live/` 下新建 `BilibiliLiveWebFetcher/` 独立实现。

- 连接 `broadcastlv.chat.bilibili.com:2243`
- 操作码：`OP_HEARTBEAT=2`, `OP_HEARTBEAT_REPLY=3`, `OP_SEND_SMS_REPLY=5`（弹幕）, `OP_AUTH=7`, `OP_AUTH_REPLY=8`
- 30s 心跳

### 7. 弹幕分类器复用

`barrage_classify` 是平台无关的弹幕文本分类器，B 站弹幕直接复用。

## Implementation Notes

- **2026-06-02** douyin app 已改为通过 `Signal.prompt` 传递 `idle_task_prompt` / gift prompt，不再嵌入 message body。改动方式：构造 `InputSignal().to_signal(...)` 后手动设置 `signal.prompt`，绕过 `Session.add_input_signal()` 尚未暴露 `prompt` 参数的限制。ghost 通过 `Impulse.reaction_instruction` 读取，不会写进历史 context。
- B 站 app 参考抖音 app 的 signal 发送模式，不强制沿用相同的 event type 或回调签名
- B 站先实现基础弹幕采集（chat + gift + enter），再迭代补齐其他事件
- `InputSignalNucleus` 是纯 Python，无外部依赖，`LiveSignalNucleus` 可以继承或组合它
- suppress 逻辑需区分"礼物立即触发"和"普通事件等一批"，按 description 判断事件类型

## Progress

- [x] B 站弹幕采集接入（`bilibili_live.py` + `.moss_ws/apps/live/bilibili/main.py`）
- [x] 抖音直播 app（`.moss_ws/apps/live/douyin/main.py`）
- [ ] `LiveSignalNucleus` 实现（替代两个 app 的手动聚合循环）
- [ ] app 侧删聚合循环，改用 `add_signal("live", ...)`
- [ ] prompt 移至 nucleus 注入 Impulse `reaction_instruction`

## Validation

2026-05-29 验证了抖音直播 app 完整链路：WebSocket 接收事件 → BarrageClassifier 分类 → EventBuffer → realtime_queue 触发回调 / 聚合循环 → `add_input_signal` → ghost 消费。

2026-06-02 B 站弹幕采集完整接入，结构与抖音 app 对称；两个 app 均仍保留手动聚合循环，待 LiveSignalNucleus 完成后清除。

## Rejected Alternatives

- **统一 live_platform channel + 配置切换** — 过度抽象。各平台独立 app 更简单
- **B 站复用 DouyinLiveWebFetcher** — 协议完全不同
- **运行时热切换** — 两平台不会同时直播，无实用价值
- **Prompt 随 signal message 携带** — 导致 token 浪费和 context 污染，应由 nucleus 注入 Impulse
