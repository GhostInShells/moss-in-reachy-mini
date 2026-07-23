# 生命周期情境大框架(定稿, 2026-07-21)

> 基于 2026-07-20 讨论稿打磨定稿。框架主线(裁决一/二/三)已定,子任务
> 按依赖能力 × 改动量排序。
>
> **状态(2026-07-21)**:P0/T1/T2/T4 部分落地,生命周期核可工作。T3(L2 写侧)依赖
> idle/shutdown hook 基础设施,暂缓。T5 远期。

## 0. 这个议题在说什么

lifecycle-nucleus.md §5.2 落地后,苏醒问候只有"时段"一条情境(现在几点),
效果局限:LLM 拿不到"睡了多久/上次聊到哪/今天星期几",问候只能泛泛。
本议题定**大框架**——生命周期情境的终态图景与分层归位原则——再切子任务。
大框架为最终效果负责,不止服务短期;短期任务只是往框架里填格子。

## 1. 推翻前提的调研发现:持久化基础设施两层都在,只是没接满

lifecycle-nucleus.md §5.2 写「ghost 历史是纯进程内内存 list、启动即空、无
持久化恢复」——**该表述已过时**(写作时以 Atom 的 `_history` 为据,未查
LynnGhost)。实况:

1. **L1 逐字对话历史已在落盘并恢复**。`ghosts/lynn.py` 的 LynnGhost
   (qinghan/tietou 人格均基于它)接 `LocalConversationStore`
   (`src/framework/apps/conversation/local_store.py`):逐轮写
   `.moss_ws/runtime/conversations/{scope}/*.convo.json`,重启后
   `get_current()` 从 `.convo_index.yml` 恢复**同一个**对话,窗口
   `max_turns=20`(ConfigStore 热改)。盘上 default scope 的对话文件持续
   更新中——链路活着。
2. **L2 长期记忆通道存在且全局挂载,但写侧从未用过**。`memory_chan`
   (`src/framework/apps/memory/storage_memory.py`)挂在
   `manifests/channels.py` 的 main 上,所有 mode 继承。六个 md 分区
   (personality / behavior_preference / mood_base / autobiographical /
   summary / consciousness),LLM 有 `refresh` 命令可写,channel
   instruction 会把已有内容注入。但 `.moss_ws/runtime/memory/` 各 scope
   目录下**只有 `.memory_meta.yml`,没有任何分区 md 落过盘**——读侧通、
   写侧空。

推论:「记起以前聊过什么」不是"被记忆持久化阻塞的独立大工程",而是
**接线问题**:L1 可能已经能用(待 P0 验证),L2 只缺写侧触发。

## 2. 裁决一(框架主线):情境分两类,各归其位

保证 LifecycleNucleus 永不膨胀的一条线:

### 事件情境 → 核注入 impulse fact

**准入特征:小、确定性、零外部依赖。** 核内用一个极简的函数列表遍历拼 fact,
不用 ABC、不用 async、不用 IoC 注入——事件情境函数是纯计算或读本地文件,
同步、确定、不失败。加一个新情境 = 写一个函数 + 在列表里加一行。

| 情境 | 来源 | 说明 |
|------|------|------|
| 时段 | `_now_phrase()` | 已实现。「现在是晚上9点多」 |
| 日期语义 | 同级零依赖函数 | 星期几 + 工作日/周末。周一早上和周六早上的问候本该不同 |
| 睡了多久 | last_alive 时间戳落盘 | woke 时核算 gap 拼进 fact |
| 上次异常关机 | 同上心跳 | 崩溃重启后说"刚才好像断片了" |
| 节假日 | yml 静态表 | 春节/中秋等,零依赖 |

核内扩展模式:

```python
# 事件情境函数签名: () -> str | None
# None = 本次无产出,调用侧跳过
_EVENT_FACTS: list[tuple[str, Callable[[], str | None]]] = [
    ("sleep_gap",      _fact_sleep_gap),
    ("boot_anomaly",   _fact_boot_anomaly),
]
```

> **2026-07-23 更新**：稳态环境事实(time_of_day/date_semantic/uptime)已拆入
> `EnvironmentChannel`（`src/framework/channels/environment.py`），
> 经 `context_messages` 每帧注入。`_EVENT_FACTS` 只留一次性事件
> （睡眠/异常）。详见 [environment-channel FEATURE.md](../../environment-channel/FEATURE.md)。

### 常驻情境 → channel / 记忆 / 历史恢复 → 大脑常驻上下文

**这些不是 lifecycle 特有的,是大脑本来就该有的。** 做在 channel/记忆侧,
收益自动覆盖所有对话,而不只是开机那一句。LifecycleNucleus 一行不改。

**核心原则:常驻情境通过 channel instruction 注入 LLM 上下文,大脑自己
知道手里有什么工具。hint 只给方向感和态度,不替大脑列工具清单。**

| 情境 | 走什么通道 | 现状 |
|------|-----------|------|
| L1 最近对话 | `LocalConversationStore` 恢复 20 轮 | Lynn 已落盘已恢复,P0 已验证在 prompt 中 |
| L2 记忆分区 | `memory_chan` instruction 注入 | 读侧通,写侧空——从未有 md 落盘 |
| websearch | 全局挂载 channel | LLM 可主动搜索,无需 hint 点名 |
| 今日提醒 | reminder app 已存在 | LLM 可主动查询 |
| 新消息 | email_nucleus 已存在 | — |
| 在场者 | vision_nucleus + identity channel 已存在 | 远期,牵仲裁/发射器门控 |

hint 不需要、也不应该逐项列举上述通道——channel instruction 已经告诉了大脑
哪些工具可用,额外在 hint 里点名只会把苏醒反应变成固定模板。灵动的前提是
大脑自己判断:有值得说的就随口一提,没有就简单打过招呼。具体用什么工具、
查不查天气、看不看提醒,是大脑在思考时的自主决策,不是 hint 的职责。

### 为什么不做通用 ContextProvider ABC

天气/记忆/日历这些要网络调用、可能失败、非确定——不满足事件情境准入。
塞进核里会让 impulse 创建依赖外部服务、引入 async 污染、单个 provider
失败影响整体。它们走 channel 侧,由 LLM 在思考时自主取用,更符合 MOSS
的 channel 架构,且收益覆盖所有对话而非仅 wake。

**横切观察**:提醒/邮件/在场/记忆这些点都不是 lifecycle 特有的,是大脑的
常驻情境本来就该有它们——lifecycle 只是第一个暴露缺口的场景。

## 3. 裁决二:记忆三层模型

| 层 | 内容 | 现状 |
|---|---|---|
| L1 逐字窗口 | 最近 20 轮原文,"上次聊到哪" | 已落盘已恢复(Lynn),读侧待真机验证(P0-a) |
| L2 摘要/事实 | summary_memory 等分区,"以前聊过什么、关于你我知道什么" | 读侧通(P0-b 验证注入位置),写侧空缺(T3) |
| L3 自传/长期 | autobiographical,跨月尺度自我叙事 | 远期,通道已备 |

## 4. 裁决三:记忆写侧触发,复用 lifecycle 框架自身

什么时候写 L2?**"要入睡了/要关机了"本身就是 LifecycleSignal 的 kind**。
`sleeping` / `shutting_down` 的 hint 写成"跟在场的人道别,并把今天聊的
值得记住的事写进记忆"——LLM 调已有的 `memory.refresh` 命令落盘。零新协议、
零新通道,LifecycleConfig 加行即可;这正是议题9"一个仲裁域一个核"当初
买下的扩展性,框架自洽。另配 idle 定时兜底(拔电关机不走 shutting_down
也不至于丢一整天)。

## 5. 终态端到端图景

```
开机 → on_started hook 发 woke → 核产 impulse(fact: 事件事实(睡了多久/开机异常))
  → 仲裁 → LLM 思考时手里有:人格 + L2 记忆分区(channel instruction)
  + L1 恢复的 20 轮历史 + 事件 fact + 稳态环境事实(EnvironmentChannel 每帧注入)
  → "早上好。昨天睡前那个部署,后来搞定了吗?"
……白天正常对话,L1 逐轮落盘……
入睡/关机 → sleeping kind → 道别 + memory.refresh 写 L2 摘要 → 次日苏醒闭环
```

## 6. 子任务切分(依赖能力 × 改动量)

### P0 验证 ✅ 已完成(2026-07-21)

- ✅ **P0-a**:wake 首思时 Lynn 恢复的 L1 历史确认在 prompt 中(96 轮,9423 input tokens)。
  LLM 自然接上「上次咱们在讲三体来着」——已验证。
- ✅ **P0-b**:memory channel instruction 确认出现在 mindflow 思考上下文。
  L2 六个分区读侧通,但从未有 md 落盘——写侧空缺(T3)。

### T1(小):事件情境补全 ✅ 已落地(2026-07-21, 重构 2026-07-23)

- ✅ 重构 `_build_impulse()` 的 fact 拼装:从单行硬编码 → `_EVENT_FACTS` 函数列表遍历
- ✅ `_now_phrase()` → `_fact_time_of_day()`,逻辑不变
- ✅ 加 `_fact_date_semantic()`:星期几 + 工作日/周末。真机验证:wake moment 正确注入
 「你刚刚苏醒过来。现在是晚上10点多。今天是周二,工作日。」
  > *(2026-07-23 注:此输出为 T1 落地时的历史快照;静态 fact「你刚刚苏醒过来」已移除,时段/日期已拆入 EnvironmentChannel,当前 woke impulse 只含事件事实)*
- ⚠️ **2026-07-23 重构**:`_fact_time_of_day` / `_fact_date_semantic` 从核内移除,
  连同 uptime 一并拆入 `EnvironmentChannel`(`env/` tag per-fact Message)。
  `_EVENT_FACTS` 只留 `_fact_sleep_gap` / `_fact_boot_anomaly`。
  函数在 channel 侧重命名为 `_fetch_time_of_day` / `_fetch_date_semantic` / `_fetch_uptime`。

### T2(小):woke hint 升级 ✅ 已落地(2026-07-21, 修订 2026-07-22)

只改 yml,零代码。P0 已确认 L1 历史在 prompt 里。

- ✅ woke hint 加"如果记得之前聊过什么,可以自然接上"——L1 96 轮历史已在 prompt,白送
- ✅ 2026-07-22 清理:移除 hint 中的性格/语气指令("别客套""放松,不用端着""想到了什么
  就随口一提,不用刻意找话")——那属于 ghost persona 的职责,LifecycleNucleus 只管事件方向。
  yml 和代码默认值同步清理。

### T3(中):L2 写侧 v1

- 新增 `sleeping` / `shutting_down` kind
- LifecycleConfig 加对应 entry:hint 引导道别 + 调 memory.refresh 写 L2
- idle 定时兜底(拔电关机不走 shutting_down 也不至于丢一整天)
- 关机侧同样面临包 hook 空桩问题,首版可先做 idle 触发
- **2026-07-22 设计裁决**:sleep 的触发点不与 `__aexit__` / shutdown 绑定。退出时
  信号管线和 LLM 可能已停止,且异常退出也走 `__aexit__`,语义不对。正确时机是运行时
  检测(空闲超时、用户主动、深夜定时),与进程生命周期解耦。当前 v1 仅 woke。

### T4(中):事件情境深度（部分落地 2026-07-21）

- ✅ last_alive 时间戳落盘 + `_fact_sleep_gap()`:woke 时算间隔,产「你睡了大约X小时」
  /「你只睡了不到X分钟」。`__aexit__` 写时间戳,下次开机读取。2026-07-22 路径改为
  `Workspace.runtime().sub_storage("lifecycle")` 抽象,不再 `Path(__file__).parent...
  ` 硬算。
- ✅ `_fact_boot_anomaly()`:深夜/凌晨(0-5点)开机显式标注异常,产「深夜开机,这个点被
  唤醒挺意外的」。
- ~~节假日 yml 静态表~~ → 不做。LLM 从 `_fact_date_semantic` 拿到日期后,靠自己训练
  数据中的节日知识判断,零维护负担。农历日期可能需要后续验证准确性。
- 🔲 上次异常关机:需心跳机制,未做。

### T5(远期)

- `bored` kind:idle 发射器 + INFO 档,核代码不加一行,只加 config entry
- 天气从 hint 升级为专门 channel(如果 websearch 命中质量不够)
- L3 自传记忆
- 在场感知门控(牵仲裁/发射器层)
- favorability 持久化

### 外部推动(已在清单,不阻塞)

- `on_started` / `on_stopped` hooks 推动 ghoshell_moss 包实现——替换当前的
  `sleep(2)` 过渡延时(lifecycle-nucleus.md §5.3 已记录)
- TTS eager connect 进 wheel PR

## 7. 风险与前置确认

- **session_scope 稳定性**:记忆与对话都按 `session_scope` 隔离,而
  `.moss_ws/runtime/memory/` 下有多个 scope 目录——scope 不稳定,记忆就断线。
  框架落地前必须确认 scope 的生成规则和稳定性。
- lifecycle-nucleus.md §5.2 原文「无持久化恢复」表述与 LynnGhost 现状不符，
  已重写该节委托至本文档(P0 确认 L1 已落盘恢复)。
