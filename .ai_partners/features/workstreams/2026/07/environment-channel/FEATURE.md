---
title: Environment Channel 边界与扩增
status: completed
priority: P2
created: 2026-07-22
updated: 2026-07-23
depends: []
milestone:
description: >-
  environment channel 的稳态环境事实边界定稿：时间维(时段/日期/周几/节日/节气) +
  空间维(城市/区县 via HTTP API，零依赖)。空间维度只走 channel context_messages，
  不进 Moment 持久化。
---

# Environment Channel 边界与扩增

## Context & Design History

以下上下文对理解本文档的全部设计决策是必要的。本文档的读者（未来的 AI 分身或人类协作者）
应能仅凭此节还原出完整的改动力场。

### 起源：从 lifecycle_nucleus 拆出稳态事实

`LifecycleNucleus`（`src/framework/mindflow/lifecycle_nucleus.py`，议题9：GreetingNucleus 重设计）
在 woke impulse 产出的 fact 中原本混杂了两类事实：

| 类型 | 例子 | 性质 |
|---|---|---|
| 事件事实 | "你睡了大约7小时""深夜开机" | 一次性，仅在 woke 时刻有意义 |
| 稳态环境事实 | "现在是上午10点多""今天是周二" | 始终成立，每帧都应可见 |

把它们混在同一个 woke impulse 里有两个问题：
1. 事件事实只在 woke 那一帧注入，稳态事实却在每一帧都有意义——稳态事实不该只随 woke 出现一次
2. 两种生命周期不同的数据耦合在同一组函数和同一个 Message 里

**拆分目标**：事件事实留核（`_fact_sleep_gap` / `_fact_boot_anomaly` → `_assemble_event_facts()`），
稳态事实独立出来作为"每帧都有的上下文"。拆完后 `_EVENT_FACTS` 只含 sleep/boot 两类，
time_of_day / date_semantic / uptime 移出。

### 方案演进：两次否决后落定 channel

拆分目标定了之后，走了三次方案迭代：

**方案 A（直接否决）**：每帧拼感知交给 LLM 自己检索。否决理由：无约束、不可控，等价于丢弃稳态环境信息。

**方案 B — `perspective_func` 注入**（实施后撤回，commit `eee95756` 附近）：
- 在 mindflow 框架层（wheel 内部）改 `Attention`，加 `with_perspective_func` 注册 per-frame callable
- 在 `ghost_runtime.py` 中 try/import 环境事实函数，注册到 `environment` key
- **撤回理由**：改动轮子内部（`base_mindflow.py` + `ghost_runtime.py`），将来 wheel 升级静默断裂。
  且 `with_perspective_func` 是框架内部能力，不暴露在 `Mindflow` ABC 上，接线处与 wheel 实现绑定。

**方案 C — channel `context_messages`**（最终落地，零框架改动）：
- `PyChannel`（`ghoshell_moss` 原生抽象）有 `build.context_messages(func)` 扩展点
- Shell 每帧收集所有 channel 的 context_messages → `moss_dynamic` perspective → 注入 Moment → 模型可见
- 不需要改任何框架代码或 wheel 文件；开关 = 在 mode 里 import / 不 import 这个 channel

**方案 C 胜出的实质优势**：
- 零 wheel 改动——这是最硬的约束。改轮子内部实现（即使只加一行回调注册）将来升级 wheel 必断。
- mode 级 opt-out 自然成立——mode 不 import environment channel 即关，不需要 env var 或 feature flag
- channel 是框架原生扩展点，不受 mindflow 抽象边界限制

### 文件落位：两次被否后到 `src/framework/channels/`

| 尝试 | 位置 | 否决理由 |
|---|---|---|
| 第 1 次 | `src/framework/mindflow/environment_context.py` | mindflow 是脑流框架，环境感知不属于脑流域 |
| 第 2 次 | `src/framework/environment_channel.py` | 根目录扁平文件，不符合项目 convention——channels 是独立品类，应与 favorability / editor / text_edit 并列 |
| 最终 | `src/framework/channels/environment.py` | 与其他 channel 同目录，语义清晰 |

### 边界大讨论的触发点

文件落定后，讨论从"已有 3 条够不够"扩展到"对于一个具身机器人 / AI 系统，environment channel 应该放什么"。
这场讨论产出了本文档的核心输出——boundary criteria（5 条判据）、时间/空间/物理/身体/场景/社交六维 scope 表、
以及 channel vs Moment 的同源分流设计。讨论结论在 feature 作者脑中经过一轮整理后写进本文档各节。

## Motivation

`src/framework/channels/environment.py` 已落 3 项稳态环境事实(time_of_day / date_semantic / uptime)，
经 `context_messages` 每帧注入，模型始终可见。现状 3 条对具身机器人太薄——一个被问到"今天是什么日子"
时的回答缺少节日/节气上下文，被问到"你在哪"时完全不知道所在城市。需要明确：

1. **channel 的边界**：什么该进、什么不该进
2. **扩增维度和优先级**
3. **空间数据只走 channel，不进 Moment 持久化**

## Boundary Criteria

进入 environment channel 的事实须同时满足：

| # | 条件 | 说明 |
|---|---:|---|
| 1 | **稳态** | 分钟内不变，不属于事件（事件事实进 lifecycle_nucleus 的 fact，如"睡了多久"） |
| 2 | **对话相关** | 模型问"今天什么日子""你在哪个城市"时需要这份上下文才能正确回答 |
| 3 | **不依赖外部 API** | 无请求延迟、无鉴权过期、无网络故障——离线可用。**例外**：空间维需启动时一次 HTTP API 调用获取城市（见 Key Decisions），失败则静默降级 |
| 4 | **非 mode/scene 管辖** | mode 配置覆盖的场景语义（如"你现在在公司"）不进 channel |
| 5 | **非其他 channel 已有** | body 能力已在 reachy_mini、身份已在 identity，不重复 |

**不进的典型反例**：
- 天气 → 需外部 API，有延迟和故障域，且不是稳态
- 你的身体姿态 → reachy_mini channel 管
- 你现在在"工作模式" → mode config / scene 语义

## Current State

`src/framework/channels/environment.py`（当前已落地，架构重写完成）：

```
time      → tag="time"      "现在是晚上7点多\n今天是8月6日周四，工作日"（时段/日期/节日/节气合一）
uptime    → tag="uptime"    "已运行约N分钟/小时"（>24h 静默跳过）
location  → tag="location"  "你在陕西西安"（HTTP init 失败则静默跳过）
```

内部结构：
- 每条 fact 建模为 `EnvFact` dataclass（key / tag / description / fetch），按 tag 分 `_TIME_FACTS` / `_UPTIME_FACTS` / `_SPACE_FACTS` 扁平列表
- `startup()`：空间维 async HTTP init（框架保证第一帧前 blocking 完成）
- `context_messages()`（sync）：遍历 `_all_facts()`，按 `fact.tag` 聚合，同 tag 的 fact 内容以换行合并为一条 `Message`，fetch 返回 None 时静默跳过
- 外部契约不变：仍走 `context_messages`，零框架改动

channel 在 `MOSS/manifests/channels.py` 挂载到 main，全 mode 继承生效。mode 级开关：不 import 即关。

## Design

> **实现架构**已拆为独立设计文档：[design/channel-architecture.md](design/channel-architecture.md)。
> 本节保留各维度的内容决策（加什么、输出什么），fact 模型/注册表/lifecycle/output 格式等
> channel 内部结构决策见该文档。

### 时间维 (Time)

当前 3 项保留。扩增：

| 事实 | 函数 | 示例输出 | 优先级 | 依赖 |
|---|---|---|---|---|
| 节日 | `_fact_holiday` | "今天是春节" / "今天是中秋节" | P1 | `chinese-calendar` 或 `lunardate` 库 |
| 节气 | `_fact_solar_term` | "今天是冬至" / "今天是小寒" | P2 | 同上，或内置近似公式 |
| 周几 | `_fact_day_of_week` | "今天是周二" | — | **已完成**（inline 在 `_fact_date_semantic`） |

`_fact_day_of_week` 当前内嵌在 `_fact_date_semantic` 里——拆不拆独立函数视输出格式需求定。

节日与节气共用一个库即可（`chinese-calendar` 同时覆盖公历节日、农历节日、节气）。

**为什么选库而非 API**：节日/节气是纯历法计算，不需要网络请求，满足"零外部依赖"条件。

### 空间维 (Space)

| 事实 | 函数 | 示例输出 | 优先级 | 依赖 |
|---|---|---|---|---|
| 城市/区县 | `_fact_location` | "你在陕西省西安市" | P1 | 启动时一次 HTTP GET（`myip.ipip.net`），零额外依赖 |

**方案选型**：放弃 mmdb 路线（`geoip2` + 70MB 文件 + MaxMind license key + 下载脚本），改用一步到位的 HTTP API：

```
启动时 HTTP GET myip.ipip.net
  → "当前 IP：113.200.174.122  来自于：中国 陕西 西安  联通"
  → 按 "来自于：" 分割 → 空格切分 → country=中国, region=陕西, city=西安
  → 拼接为 "你在陕西省西安市"
  → 缓存字符串，每帧注入
```

选型理由：
- **零依赖**：标准库 `urllib` 即可，不需要 `geoip2`、不需要 mmdb 文件、不需要 license key
- **零部署**：没有文件下载、没有路径管理、没有首次启动检查
- **性能更优**：每帧 `_fact_location()` 直接 return 缓存字符串，比本地 mmdb 查盘还快。每帧注入，和时间事实保持一致的注入策略
- **代码量极小**：一个 HTTP GET + 文本解析 + 字符串拼接，~15 行
- **tradeoff 可接受**：启动时多一次 HTTP 请求（~200-500ms），但仅在 channel 首次加载时发生一次；失败则空间维静默降级，不影响其他 fact

候选 API 实测（2026-07-23，国内网络）：
- `ip-api.com` — 超时不可达
- `ip.sb` — 可达，但返回英文地名（`"city":"Xi'an"`），不支持中文参数
- **`myip.ipip.net`** — 可达且稳定，直接返回中文地名（`"中国 陕西 西安"`），纯文本易解析

**选定 `myip.ipip.net`**。解析方式：按 `来自于：` 分割取后半，再按空格切分得 country/region/city。

**精确位置（GPS/基站）不进**：需要硬件权限、有隐私敏感度、并且不是稳态（移动时持续变化）。

### 为何不做 Moment 持久化

最初考虑空间数据走 channel + Moment 双路径——Moment 持久化位置，实现"历史对话发生在哪"的跨重启检索。经讨论（2026-07-23）确认**不进 Moment**，理由：

1. **per-Moment 粒度不合理**：位置是稳态事实，几千条 Moment 全记录同一个城市是纯噪声。有意义的是"位置变了"这个离散事件，而非每条对话附带位置。
2. **框架不支持**：`with_perspective_func` → `moment.perspectives` 在序列化落盘时默认 `exclude_perspectives=True`，不进 Memento。要在 Moment 中持久化位置需要动框架层，违背"零框架改动"原则。
3. **价值不大**：机器人固定部署，偶尔搬动频率极低。channel 每帧的"此刻在哪"已覆盖当前对话需求。

将来若需要记录位置变迁，应作为独立的事件机制（类似 lifecycle event），不与 per-Moment 绑定。

### 时间维同理

时间事实只走 channel。Moment.created 已带时间戳，"那轮对话几点发生"可查，不需额外注入。

## Scope & Non-Scope

| 维度 | In scope | Out of scope |
|---|---|---|
| 时间 | 时段、日期、周几、节日、节气 | 纪元/年份（模型已知）、时区（默认 Asia/Shanghai、部署面配） |
| 空间 | IP→城市/区县（HTTP API，启动时一次） | GPS、基站定位、室内定位、蓝牙信标 |
| 物理 | — | 天气、温度、湿度、气压、光强（需传感器或 API） |
| 身体 | — | 已在 reachy_mini channel |
| 场景 | — | mode config / scene 语义（如"公司""家""外出"） |
| 社交 | — | mode/scene 语境（如"多人""独处"） |

## Implementation Plan

### Step 1: 节日 + 节气（时间维 P1+P2）✅ 已完成 (2026-07-23)

- 引入 `chinese-calendar`（纯 Python，无 C 扩展，覆盖公历节日 / 农历节日 / 节气）
- 新增 `_fact_holiday(now)` 和 `_fact_solar_term(now)`
- 两项返回 None 时静默（非节日/两个节气之间），不影响已有输出
- 每日最多两条额外信息的文本量可以忽略

### Step 2: IP 地理定位（空间维 P1）✅ 已完成 (2026-07-23)

- **零新依赖**：标准库 `urllib` 即可，不引入任何第三方包
- 实现：`_LocationFact` 类，`init()` 中 HTTP GET `myip.ipip.net`（超时 5 秒，不重试），按 `来自于：` 分割取后半，空格切分得 country/region/city → 拼接缓存；`fetch()` 每帧返回缓存
- 解析退化：切分后字段按实际可用数量拼接（3+ → `"你在陕西西安"`，2 → `"你在美国洛杉矶"`，1 → `"你在中国"`），完全无法解析 → None
- HTTP 失败或返回无意义数据 → 返回 None，空间维静默不注入

### Step 3: channel 输出格式收口 ✅ 已完成 (2026-07-23，随架构重写)

- 每条 fact 独立 `Message(tag="env/{key}")`，不再拼成单条 `tag="environment"`
- 已随架构重写落地（见 [channel-architecture.md](design/channel-architecture.md)）
- **2026-08-06 修订**：tag 收口为 `time` / `location` / `uptime` 三个，时间维 4 条 fact 合并进 `time` 一个块

### Step 4: 节日/节气按需降噪 ✅ 不适用 (2026-07-23)

- 线上运行无"双重提示"反馈，节日/节气注入保留，无需降级

## Key Decisions

- **离线 first**：所有扩增项必须零外部 API。节日/节气靠历法库。理由：channel 是每帧都调的热路径，不应有网络故障域。
- **空间维 HTTP API 一次调用**（2026-07-23 定）：空间维对"零外部 API"原则开一个例外——首次调用时向 `myip.ipip.net` 发一次 HTTP GET 获取城市（直接返回中文地名），缓存整个会话。选 HTTP API 而非本地 mmdb 的理由：零新依赖（`urllib` 即可）、零部署（无 70MB 文件、无 license key）、代码量小（~15 行）、每帧读缓存比查 mmdb 更快。fail-open：HTTP 失败则空间维静默降级。
- **空间维每帧注入**（2026-07-23 定）：位置事实与时间事实保持一致的注入策略——每帧注入，不设 consumed 标记。否决"首帧注入后 consumed"的理由：(1) 长对话中首帧注入的位置信息会被挤出上下文窗口，后续轮次模型失去位置感知；(2) 一句话的开销可忽略；(3) IP 定位本身不感知会话中途的位置变化，每帧 vs 首帧不影响变化检测能力。
- **空间维度不进 Moment**（2026-07-23 定）：经讨论确认——(1) 位置是稳态事实，per-Moment 记录是噪声；(2) `perspectives` 框架默认不序列化落盘，实现需要动框架层；(3) 固定部署场景价值不大。空间数据只走 channel `context_messages`，每帧注入"此刻在哪"即可。
- **天气确认不进**：虽然对具身机器人自然，但需要外部 API（网络延迟/鉴权/故障域），与"零外部依赖"原则冲突。将来若有硬件传感器或缓存层再评估。
- **场景不进 channel**："你在公司"vs"你在家"是 mode 级选择，不是自动化环境感知。mode = 用户显式切换的场景，environment channel = 自动感知的稳态事实。
- **季节不做独立 fact**（2026-07-23）：季节是日期的派生知识，模型从月日可自行推导。渠道只负责提供日期信息源，不做预消化。`_fact_date_semantic` 输出已包含月日（`"7月23日周二"`），满足季节及其他日期派生信息的推导需求。这和"纪元/年份不进"是同一原则——模型从已有信息能推的，不冗余注入。
- **tag 收口为 3 个**（2026-08-06）：per-fact 拆 `env/{key}` 让模型每帧最多消化 6 个 tag（时段/日期/节日/节气/uptime/location），噪音大于"可被 Attention 更精细关注"的收益。改为固定 `time` / `location` / `uptime` 三 tag——时间维 4 条 fact 合并进 `time` 一个块，每帧 3 tag 覆盖全部稳态事实。优先级/内容不变，只改 tag 粒度。

## Unresolved

（暂无——全部实现已完成）
