---
title: Reminder App
status: completed
priority: P2
created: 2026-06-08
updated: '2026-07-19'
depends: []
milestone:
description: >-
  通用的定时提醒基础设施：Channel 提供提醒 CRUD 原语，到期发送独立 ReminderSignal，
  Ghost 自行决定场景、优先级、重复规则，不做硬编码分类。
  
  MVP 已全部完成并通过实机验收（reminder-panel-embed 2026-07-15）。
  未完成的 P2 项（update、番茄钟、重启补问、微信公众号推送）挪到后续迭代。
---

# Reminder App

## Motivation

当前 MOSS 缺少「时间驱动的主动信号」能力。整个系统中，Signal 的来源只有外部输入（语音、弹幕、视觉），没有一个机制让"时间到了"这件事本身产生信号。

本 App 做的是**通用的提醒基础设施**——不定义"闹钟""吃药"这些场景类别，而是提供一套 Channel 原语，让 Ghost 自行组合出任意提醒场景。

核心闭环：`Ghost 调用 add → App 定时 → 到期发 ReminderSignal → Mindflow 抢占 → Ghost 响应`

## Revival Guide

> 第一次接手这个 feature 先看这里。

**一句话**：一个后台 App，暴露通用的提醒 Channel（add/list/cancel/ack/snooze），到期发送独立的 `ReminderSignal`。场景是 Ghost 的事，App 只做时间调度和信号投递。

**交互闭环**：

```
用户语音 → Ghost 理解意图，决定场景和优先级
                │
        CTML 调用 <reminder:add ... priority=3 />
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
| `scheduled_at` | str | ✅ | 触发时间，ISO 格式 `2026-06-09T08:00:00+08:00` 或仅时间 `"08:00"` |
| `minutes` | float | ❌ | 倒计时分钟数，可带小数（与 scheduled_at 二选一，可与 seconds 叠加） |
| `seconds` | float | ❌ | 倒计时秒数（"十秒后提醒我"→ seconds=10，不换算成小数分钟） |
| `repeat` | str | ❌ | 重复规则：`""` \| `"daily"` \| `"weekday"` \| `"interval:45m"` |
| `priority` | int | ❌ | 0=INFO, 1=NOTICE, 2=WARNING, 3=ERROR, 4=CRITICAL, 5=FATAL。默认 1 |

**不设 `type` 字段**：场景分类是 Ghost 的事。Ghost 如果想区分，可以写在 title 或 content 里，或者约定自己的命名模式。App 不过问。

**设计要点**：
- `minutes`/`seconds` 合计 > 0 时忽略 `scheduled_at`，按当前时间 + 倒计时计算触发点。曾用 int 分钟导致 Ghost 传 `minutes=0.17`（想表达 10 秒）被截成 0 而失败——秒级需求真实存在（"十秒后提醒我"），故两参数均为 float 且显式提供 seconds
- 短倒计时（<10 分钟）的 add/snooze 回执显示到秒（`07-17 20:23:10`），否则秒级提醒的回执分钟粒度下看不出差别
- `scheduled_at` 仅时间（如 `"08:00"`）→ 最近一次该时间；已过则推到明天。需要精确日期时 Ghost 传完整 ISO 字符串
- `repeat` 为空 → 一次性；有值 → 自动计算下次触发
- `priority` 直接透传到 Signal，决定抢占行为

### list — 查看提醒列表

返回所有待触发提醒，按时间排序。每条包含 id、title、scheduled_at、重复规则、创建时间。

### cancel — 取消提醒

按 id 取消。id 从 `list` 获取。

### snooze — 推迟提醒

用户被提醒后说「过 N 分钟/N 秒再提醒我」时调用。终止当前强化追击，到点后重新走完整提醒流程。
`minutes`（float）与 `seconds` 可叠加，都不传默认 10 分钟。
一次性提醒写回列表并落盘（重启不丢）；重复提醒只推迟本次触发（独立一次性 job），不动原 cron/interval 规则。

### 未来扩展（不在 MVP）

| 命令 | 说明 |
|------|------|
| `update` | 修改已有提醒（改时间、改内容） |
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

### 强化与确认（ack）

- 到期发主信号（stale_timeout=60s），hint 指示 Ghost：播报后**等用户回应**（"知道了"等）再执行 `ack`
- `ack` 语义是「用户已确认」而非「Ghost 已播报」——播报完就 ack 会把兜底强化提前取消（实测踩过：用户没听到但强化被吞了）
- hint 与 ack docstring 明确禁止用延时块（`<_ timeout>`）预约 ack——实测 Ghost 会在播报同回合挂一个 30s 延时 ack，并编造用户回应（"火已经关啦"），等于绕过整个确认机制
- 已播报待确认的提醒进入 `pending_acks`，通过 `context_messages` 每回合注入 Ghost 上下文（含精确的 ack/snooze CTML 调用）——否则「等回应再 ack」的指令和 reminder_id 活不过一个回合，实测 Ghost 会忘掉或编造 ID
- 未 ack → 递进式强化追击：NOTICE 及以下只追一级（60s 后一次）；WARNING 及以上走完整序列 60s → 2min → 5min，每级 strength 120/140/160、priority 逐级 +1（上限 CRITICAL），stale_timeout=30s。首级 60s 而非 30s：强化信号若撞上用户回应窗口，会抢占 in-flight 的 ack/snooze 命令（实测踩过，snooze 被掐死整链丢失）
- `ack` / `snooze` / `cancel` 任意时刻终止整个追击序列（序列 job 复用同一 id `reinforce_{id}`，一次 remove_job 全清）
- 最后一级仍无响应 → stale 丢弃，等下一个提醒周期（重复提醒）或不再提醒（一次性）

---

## 场景验证

以下场景不是 App 的硬编码分类，而是**验证 Channel 通用性是否足够的测试用例**。

| # | 场景 | add 调用 | 预期行为 |
|---|------|---------|---------|
| 1 | 闹钟 | `add(title="起床", scheduled_at="07:00", repeat="daily", priority=2)` | 每天 7:00 WARNING 信号，Ghost 语音叫醒 |
| 2 | 倒计时 | `add(title="关火", minutes=5, priority=1)` | 5 分钟后 NOTICE 信号 |
| 3 | 定时备忘 | `add(title="打电话给爸妈", scheduled_at="2026-06-09T15:00:00+08:00", priority=1)` | 指定时刻 NOTICE 信号 |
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

Scheduler 层 (APScheduler AsyncIOScheduler)
└── 每条提醒独立 job → 到期精确触发 ReminderSignal

持久化
└── JSON 文件 (runtime/reminders.json)
```

### 生命周期

- Mode 配置声明 `utility/reminder` 为 bringup_app（桌面陪伴模式自动启动）
- respawn: true（静默失效风险：崩溃后 JSON 数据保留，_load() 重建状态，基本无损）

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

### 4. 自定义 ReminderNucleus（必需，非可选）

~~复用默认的 InputSignalNucleus~~ 原设计有误：InputSignalNucleus 只监听 name="input" 的信号（`add_signal` 中 `signal.name != target` 直接丢弃），"reminder" 信号没有核消费会被 Mindflow 静默丢弃——集成测试实测确认。

实现：`framework.mindflow.reminder_nucleus.ReminderNucleus` 继承 InputSignalNucleus（复用 FIFO 聚合，多条提醒不丢），仅把 target 改为 "reminder"；`ReminderNucleusMeta` 在全局 `MOSS/manifests/nuclei.py` 登记，所有 mode 继承。

### 5. JSON 持久化而非数据库

提醒列表规模小（< 100 条），JSON 文件足够。内存中持有 list，写操作同步落盘。

### 6. Timer 用 APScheduler，每条提醒独立 job

**为什么**：每秒轮询在列表小时开销可忽略，但调度语义不自然——cron/interval 规则天然映射到 APScheduler 的 CronTrigger/IntervalTrigger，不需要手动计算下次触发时间。一次性提醒用 DateTrigger，触发精确到秒级。

**做法**：`add` 时直接向 `AsyncIOScheduler` 注册 job，`cancel` 时移除。重启时 `_load()` 重建 reminders 列表，再逐条 `_schedule_reminder()`。

### 7. `scheduled_at` 支持裸时间 shorthand，需要精确日期时用完整 ISO

**为什么**：裸时间（如 `"08:00"`）对重复提醒（`repeat="daily"`）完全自然，Ghost 不需要计算具体日期。App 的启发式逻辑（已过当天时间则推到明天）对这类场景行为正确。

**做法**：App 解析 `"08:00"` 时取最近一次该时间，已过则推到明天。Ghost 在需要精确日期（如"明天下午 3 点"一次性提醒）时自己传完整 ISO 字符串（如 `2026-06-09T15:00:00+08:00`）。

---

## MVP 范围

| 能力 | 包含 | 说明 |
|------|------|------|
| `add` (时间+重复+优先级) | ✅ | 通用参数，支持所有验证场景；2026-07-17 起支持秒级倒计时（minutes float + seconds） |
| `list` | ✅ | |
| `cancel` | ✅ | |
| 到期发 ReminderSignal | ✅ | priority 由 Ghost 传入，透传 |
| 自动重复排期 | ✅ | daily/weekday/interval 三种规则 |
| JSON 持久化 | ✅ | |
| `update` 修改提醒 | ❌ | cancel + add 可替代 |
| `snooze` 稍后提醒 | ✅ | 2026-07-07 实现 — 终止追击 + N 分钟后重新提醒 |
| 递进式 reinforce | ✅ | 2026-07-07 实现 — WARNING+ 走 60s→2min→5min 追击序列 |
| 番茄钟 | ❌ | P2 |
| 重启补问 | ❌ | P2 — 重启时发现过期提醒（一次性或重复），发带 `missed=True` 的 ReminderSignal，Ghost 改为补问"xxx 的时间过了，你做了吗？"。过期超过 2 小时跳过，避免离线过久后批量轰炸 |
| 微信公众号同步推送 | ❌ | P2 — 打通公众号，提醒到期时同步推送微信消息 |
| 自定义 ReminderNucleus | ✅ | 必需 — 无核消费的信号会被 Mindflow 丢弃（见 Key Decision #4） |
| Cron 表达式 | ❌ | Ghost 组合替代 |

---

## 与其他模块关系

- **Voice App**：用户语音 → InputSignal → Ghost 理解 → 决定调用 `add`
- **Live App**：弹幕/礼物事件也可以触发 Ghost 调用 `add`（如"感谢礼物，5 分钟后提醒我读 SC"）
- **Mindflow**：ReminderSignal 进入感知循环，按 priority 抢占 Attention
- **TTS**：Ghost 响应提醒时调用语音播报
- **微信公众号 (P2)**：提醒到期时同步推送微信模板消息，覆盖不在电脑前的场景

---

## 后续优化（来自 2026-07 竞品调研）

> 调研结论一句话：纯计时/提醒不构成价值点，价值在「不响应就追着提醒」（Due 的 Auto Snooze 是付费级刚需，验证了我们的 reinforce/ack 方向）和「专注有正反馈」。强制锁机/白名单是手机场景专属，跳过。

### ~~P2：`snooze` 命令~~ ✅ 已实现（2026-07-07）

用户被提醒后说「过 10 分钟再提醒我」。

**实现**（实际落地）：
- channel command `snooze(reminder_id: str, minutes: float = 0, seconds: float = 0)`——都不传默认 10 分钟；2026-07-17 加入 seconds（实测 `minutes=0.5` 被 int 截成 0 报错）
- 终止追击：pop `pending_acks` + remove `reinforce_{id}` job
- 一次性提醒：写回 reminders 重挂主 job 并 `_save()`（重启不丢）；已触发的从 `pending_acks` 快照恢复数据
- 重复提醒只影响本次触发：独立 `snooze_{id}` 一次性 job 重走 `_fire_signal`，不动原 cron/interval job；未触发的重复提醒不可 snooze（提示 cancel+add）
- `context_messages` 的待确认列表携带精确的 snooze CTML 调用，MODE.md 告知 Ghost 用 snooze 而不是 cancel+add

### ~~P2：递进式 reinforce~~ ✅ 已实现（2026-07-07）

高优先级提醒（吃药 priority=4）不响应就该追着提醒。

**实现**（实际落地）：
- 序列由 priority 决定：NOTICE 及以下一次（60s）；WARNING 及以上完整序列 `60s → 2min → 5min`
- 每级 strength 120/140/160，priority 逐级 +1（上限 CRITICAL）
- `_fire_reinforce_signal` 链式接力：未到最后一级则注册下一级 job（携带 level 索引）
- `ack` / `snooze` / `cancel` 均终止整个序列（序列 job 复用同一 id `reinforce_{id}`）
- 序列上限 3 级（`_REINFORCE_DELAYS` 长度），避免无限骚扰

### P3：番茄钟场景（零代码）

不新造计时器，用现有原语组合 + prompt 层引导。

**实现**：
- 只改 MODE.md：用户说「进入专注/番茄钟」时，Ghost 依次 `add(title="专注结束", minutes=25)` → 到期播报并问一句本轮做了什么（reflection）→ `add(title="休息结束", minutes=5)` → 循环
- 开始前 Ghost 问一句「这轮打算做什么」（intention），写进 reminder 的 content，到期播报时带出来
- 无 App 代码改动

### P3：专注陪伴模式

实体在场感是相对纯软件番茄钟的差异化：专注期间机器人「陪着你」。

**实现**：
- 依赖番茄钟场景。专注期间 Ghost 切换身体状态：头部低垂/缓慢、灯光冷色低亮度、不主动说话
- 专注结束给即时正反馈：语音 + emotion 动作（已有能力，prompt 层的事）
- 涉及 body channel 调用，写进对应 MODE.md 的场景指引即可，同样无 App 代码改动

### P3：时段与情景模式（勿扰/工作/娱乐）

类比 iPhone 专注模式 / Apple Watch 站立提醒：用户主动进入某种模式，或按时间段自动切换，提醒行为随模式变化。

| 模式 | 行为 |
|------|------|
| 睡眠模式 | 时段内不打扰：抑制所有提醒信号，到期的延后到时段结束统一补报（或直接静默丢弃） |
| 工作模式 | 进入时批量挂一组周期提醒（喝水 `interval:45m`、站立 `interval:60m`、活动休息），退出时批量取消 |
| 娱乐模式 | 只放行高优先级提醒（如吃药 CRITICAL），其余静默 |

**实现分两层**：
- **Ghost/prompt 层（零代码起步）**：模式的进入/退出由 Ghost 理解意图后用现有原语组合——工作模式就是批量 `add`/`cancel`，写进 MODE.md 场景指引即可
- **App 层（需要新原语）**：勿扰/按优先级静默需要 App 支持，如 `quiet(start, end, min_priority)` 配置或未来扩展里的 `pause/resume` 命令——时段内到期的提醒不发信号或只发高优先级，时段结束后补报（与「重启补问」共享补报机制）
- 按时间段自动切换可以用本 App 自举：模式切换本身就是一条 daily 提醒，Ghost 收到后执行模式进入动作
