---
title: Reminder App
status: draft
priority: P2
created: 2026-06-08
updated: '2026-06-08'
depends: []
milestone:
description: >-
  通用的定时提醒基础设施：Channel 提供提醒 CRUD 原语，到期发送独立 ReminderSignal，
  Ghost 自行决定场景、优先级、重复规则，不做硬编码分类。
---

# Reminder App

## Motivation

当前 MOSS 缺少「时间驱动的主动信号」能力。整个系统中，Signal 的来源只有外部输入（语音、弹幕、视觉），没有一个机制让"时间到了"这件事本身产生信号。

本 App 做的是**通用的提醒基础设施**——不定义"闹钟""吃药"这些场景类别，而是提供一套 Channel 原语，让 Ghost 自行组合出任意提醒场景。

核心闭环：`Ghost 调用 add → App 定时 → 到期发 ReminderSignal → Mindflow 抢占 → Ghost 响应`

## Revival Guide

> 第一次接手这个 feature 先看这里。

**一句话**：一个后台 App，暴露通用的提醒 Channel（add/list/cancel），到期发送独立的 `ReminderSignal`。场景是 Ghost 的事，App 只做时间调度和信号投递。

**交互闭环**：

```
用户语音 → Ghost 理解意图，决定场景和优先级
                │
        CTML 调用 <utility_reminder:add ... priority=3 />
                │
                ▼
         App 存储 + 后台定时轮询
                │
          时间到了！
                │
                ▼
        ReminderSignal(name="reminder", priority=Ghost指定的值)
                │
        Mindflow → Impulse 按优先级抢占 Attention
                │
                ▼
        Ghost 收到 signal.metadata，主动语音提醒用户
```

---

## 设计哲学

**App 是最小化基础设施，场景是 Ghost 的事。**

| 谁负责 | 职责 |
|--------|------|
| App | 存储提醒、按时触发、投递 Signal。不关心"这是什么类型的提醒"。 |
| Ghost | 理解用户意图、决定优先级、指定重复规则、触发后如何回应。 |
| ReminderSignal | 投递载体。携带 Ghost 写入的 metadata，不做类型校验。 |

类比：App 相当于操作系统层面的 `alarm()` 系统调用——只负责到时通知，不关心通知的是什么事。Ghost 相当于用户态程序，自己决定怎么用这个能力。

---

## Channel 设计（通用原语）

### add — 添加提醒

**参数**：

| 参数 | 类型 | 必须 | 说明 |
|------|------|------|------|
| `title` | str | ✅ | 提醒标题 |
| `content` | str | ❌ | 详细描述 |
| `scheduled_at` | str | ✅ | 触发时间，ISO 格式 `2026-06-09T08:00:00` 或仅时间 `"08:00"` |
| `minutes` | int | ❌ | 倒计时分钟数（与 scheduled_at 二选一） |
| `repeat` | str | ❌ | 重复规则：`""` \| `"daily"` \| `"weekday"` \| `"interval:45m"` |
| `priority` | int | ❌ | 0=INFO, 1=NOTICE, 2=WARNING, 3=ERROR, 4=CRITICAL, 5=FATAL。默认 1 |

**不设 `type` 字段**：场景分类是 Ghost 的事。Ghost 如果想区分，可以写在 title 或 content 里，或者约定自己的命名模式。App 不过问。

**设计要点**：
- `minutes` > 0 时忽略 `scheduled_at`，按当前时间 + N 分钟计算触发点
- `scheduled_at` 仅时间（如 `"08:00"`）→ 最近一次该时间；已过则推到明天
- `repeat` 为空 → 一次性；有值 → 自动计算下次触发
- `priority` 直接透传到 Signal，决定抢占行为

### list — 查看提醒列表

返回所有待触发提醒，按时间排序。每条包含 id、title、scheduled_at、重复规则、创建时间。

### cancel — 取消提醒

按 id 取消。id 从 `list` 获取。

### 未来扩展（不在 MVP）

| 命令 | 说明 |
|------|------|
| `update` | 修改已有提醒（改时间、改内容） |
| `snooze` | 延迟 N 分钟 |
| `pause/resume` | 暂停/恢复某个重复提醒 |

### P2：微信公众号同步推送

提醒到期时，除了通过 ReminderSignal 投递给 Ghost 做语音/桌面提醒外，同时推送一条消息到用户微信。

思路：
- 新增一个 App（如 `push/wechat`）负责与微信公众号接口通信
- Reminder App 到期时额外 `output` 一条消息到 Session，微信 App 监听并推送
- 或者 Reminder App 直接 Call 微信 App 的 Channel 命令
- 模板消息格式：标题 + 内容 + 触发时间，简洁明了
- 适用场景：不在电脑前时，手机微信也能收到吃药/会议等重要提醒

---

## ReminderSignal 设计

### 为什么独立

现有 `InputSignal` (name="input") 是所有用户输入的统包信号。提醒是**时间驱动**的主动信号，和用户输入是两类来源。

独立 name="reminder" 的意义：
1. **Nucleus 路由**：核可以按 signal name 决定是否监听
2. **优先级由 Ghost 指定**：不同于 InputSignal 固定 NOTICE，提醒的优先级由 Ghost 在 add 时写入
3. **metadata 干净**：不污染 InputSignal 的 metadata 空间

### Signal 字段

| 字段 | 取值 |
|------|------|
| `name` | 固定 `"reminder"` |
| `priority` | Ghost 在 add 时指定的值（透传） |
| `strength` | 默认 100，过期超 30s 自动加权 |
| `description` | 简短摘要，格式 `reminder:{title}` |
| `messages` | 提醒完整内容（title + content），供 Ghost 理解 |
| `stale_timeout` | 60s，超时丢弃 |
| `metadata` | 提醒业务字段（见下） |

### metadata 字段

```
title: "提醒标题"
content: "详细描述"
scheduled_at: "2026-06-09T08:00:00+08:00"
repeat: "" | "daily" | "weekday" | "interval:45m"
reminder_id: "abc123"
created_at: "2026-06-08T10:00:00+08:00"
```

不包含 `type` 字段。Ghost 如果需要在 Signal 中携带场景信息，通过 title/content 或自己约定的模式即可。

### 过期加权

- 到期后 30s 未被消费 → strength +20（最多 300）
- 60s 后 → stale_timeout 丢弃
- 不做 App 层加权，全部由 Signal/Mindflow 机制处理

---

## 场景验证

以下场景不是 App 的硬编码分类，而是**验证 Channel 通用性是否足够的测试用例**。

| # | 场景 | add 调用 | 预期行为 |
|---|------|---------|---------|
| 1 | 闹钟 | `add(title="起床", scheduled_at="07:00", repeat="daily", priority=2)` | 每天 7:00 WARNING 信号，Ghost 语音叫醒 |
| 2 | 倒计时 | `add(title="关火", minutes=5, priority=1)` | 5 分钟后 NOTICE 信号 |
| 3 | 定时备忘 | `add(title="打电话给爸妈", scheduled_at="2026-06-09T15:00:00", priority=1)` | 指定时刻 NOTICE 信号 |
| 4 | 吃药 | `add(title="吃降压药", scheduled_at="08:00", repeat="daily", priority=4)` | 每天 8:00 CRITICAL 信号，强制抢占 |
| 5 | 休息 | `add(title="起身活动", scheduled_at="09:00", repeat="interval:45m", priority=0)` | 每 45 分钟 INFO 信号，不抢占 |

如果这些场景都能通过同一套 `add` 参数覆盖，说明 Channel 设计是足够通用的。

---

## App 架构

### 定位

- 包名：`utility/reminder`
- 分组：新建 `utility`（区别于 body/input/live/chatroom/sensing）
- 类型：Channel App + Signal Producer 混合型

### 组成

```
Channel 层 (Ghost 可调用)
├── add     — 添加提醒（通用参数）
├── list    — 查看所有待触发
└── cancel  — 按 ID 取消

Timer 层 (后台轮询)
└── 每秒检查 → 到期发送 ReminderSignal

持久化
└── JSON 文件 (runtime/reminders.json)
```

### 生命周期

- Mode 配置声明 `utility/reminder` 为 bringup_app（桌面陪伴模式自动启动）
- respawn: false（暂定）

---

## Key Decisions

### 1. App 不定义场景类型

**为什么**：如果 App 内维护一个 type 枚举（alarm/countdown/memo/medication/break），每增加一种场景就要改 App。用户还可能说"提醒我每天下午 3 点撸猫"——这是哪个 type？

**做法**：App 只提供通用的时间调度 + Signal 投递。场景理解、分类、优先级判断全部交给 Ghost。App 不做业务逻辑。

### 2. 优先级由 Ghost 传入，不做映射

**为什么**：只有 Ghost 知道"吃药"比"闹钟"重要。同一个提醒在不同用户/不同场景下优先级也可能不同。

**做法**：`add` 接受 `priority` 参数（int，对应 Mindflow Priority 枚举），原样透传到 Signal。Ghost 自己决定传什么值。

### 3. 重复规则只支持三种，不做 Cron

daily / weekday / interval:Nm。原因：
- Cron 语义 Ghost 不可靠地生成
- 这三种覆盖了 90% 的桌面陪伴场景
- 复杂规则可以通过"两个独立提醒"组合

### 4. 第一版不自定义 Nucleus

复用默认的 InputSignalNucleus（它监听所有 signal name，包括 "reminder"）。后续如有特殊需求（如连续忽略后自动升级优先级），再自定义 ReminderNucleus。

### 5. JSON 持久化而非数据库

提醒列表规模小（< 100 条），JSON 文件足够。内存中持有 list，写操作同步落盘。

---

## MVP 范围

| 能力 | 包含 | 说明 |
|------|------|------|
| `add` (时间+重复+优先级) | ✅ | 通用参数，支持所有验证场景 |
| `list` | ✅ | |
| `cancel` | ✅ | |
| 到期发 ReminderSignal | ✅ | priority 由 Ghost 传入，透传 |
| 自动重复排期 | ✅ | daily/weekday/interval 三种规则 |
| JSON 持久化 | ✅ | |
| `update` 修改提醒 | ❌ | cancel + add 可替代 |
| `snooze` 稍后提醒 | ❌ | P2 |
| 番茄钟 | ❌ | P2 |
| 微信公众号同步推送 | ❌ | P2 — 打通公众号，提醒到期时同步推送微信消息 |
| 自定义 ReminderNucleus | ❌ | 复用默认 |
| Cron 表达式 | ❌ | Ghost 组合替代 |

---

## 与其他模块关系

- **Voice App**：用户语音 → InputSignal → Ghost 理解 → 决定调用 `add`
- **Live App**：弹幕/礼物事件也可以触发 Ghost 调用 `add`（如"感谢礼物，5 分钟后提醒我读 SC"）
- **Mindflow**：ReminderSignal 进入感知循环，按 priority 抢占 Attention
- **TTS**：Ghost 响应提醒时调用语音播报
- **微信公众号 (P2)**：提醒到期时同步推送微信模板消息，覆盖不在电脑前的场景
