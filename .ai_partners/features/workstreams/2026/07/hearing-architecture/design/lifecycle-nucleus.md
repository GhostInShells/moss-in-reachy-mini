# GreetingNucleus 裁决 → 生命周期核(议题 9 定稿, 2026-07-19)

> 本文记录结论**和看懂结论所需的背景**。读完不应该需要再问"为什么"。

## 0. 这个议题在说什么

对齐表 #17:GreetingNucleus 发声直发 shell(`parse_text_to_tasks` +
`push_task`),绕过 mindflow 仲裁,违反"单一发声出口",且自引先例
(macro.commands),旁路在繁殖。另外 FEATURE.md 早前把 greeting 列入
"迁入 hearing 的听觉三核",归属也要裁。

## 1. 背景:现状 GreetingNucleus 为什么长这样

`src/framework/mindflow/greeting_nucleus.py`(173 行):开机延迟 2s 后从
固定词池(我在呢/我醒啦…)随机抽一句,直发 shell 说出。

它的**出身是 TTS 预热 hack**:火山 TTS 懒建连,会话首句 ~9s 冷启动延迟;
wheel 没有"启动即连"开关又不改 wheel,于是开机说句话把冷启动烧在没人等
的时刻。问候是手段不是目的——所以作者选了零依赖、确定性的直发+固定文本,
不产 impulse、不触发 LLM。

## 2. 结论①:greeting 不属听觉域,"听觉三核"更正为两核

GreetingNucleus 不消费任何听觉信号(`signals()` 返回空),它是 ghost 的
**自发发声**,与耳朵无关。不迁入 `hearing/`;迁入 hearing 的 mindflow 核
只有两个:filler、fast_command。

## 3. 结论②:从零设计 = 生命周期核,大脑自己想说什么

**领域正推**:开机问候是"我苏醒了"这个事实的人格反应,与"用户说完话
ghost 接话"同构——事实→意图→仲裁→出声。而"苏醒"只是一族事实中的一个:
无聊了、要入睡了、要关机了……都是**自身生命状态变化**。一个仲裁域一个核
(议题4 判断标准):

```
LifecycleSignal(kind = woke | bored | sleeping | shutting_down | …)
    → LifecycleNucleus → 正常 effort 的 complete impulse(带 hint,如
      "你刚苏醒,跟在场的人打个招呼,一两句")
    → mindflow 仲裁 → LLM 自己想怎么说 → 出声
```

关键裁决(与早先讨论稿的两点差异):

- **过大脑,不用固定词池,也不带 opening_logos**。逐项检验过"不过大脑"
  的理由,在开机场景全不成立:延迟几乎免费(没人刚按开机就掐秒表,且
  首句 TTS 冷启动 ~9s 垫底,LLM 的 1-2s 藏在里面)、无打脸风险(问候没有
  标准答案可矛盾)、成本每机一次可忽略。垫话选"桶+池"是因为延迟军令状,
  greeting 没有这道军令状——**约束不同,结论就该不同**。收益是实质的:
  苏醒问候可带上下文(几点了/上次聊到哪/有没有待办),"早上好,昨天那个
  部署搞定了吗?"和播录音是两个物种。固定池连兜底都不留:不要每次开机
  都"我醒了",就给大脑一个 signal,让它自己想、自己回。
- **走仲裁不是洁癖,有实质收益**:开机瞬间用户已在说话时,直发 shell 会
  踩着用户强行问候(旁路没有让位能力);走仲裁则竞争失败就闭嘴——行为
  变对了。无竞争时照常必胜。
- **WakeSignal 事件驱动,取代 sleep(2.0) 的猜测**:今天延迟 2s 是在赌
  "shell/TTS 管线接好了"。正确形态:装配层/host cell 在管线就绪后发
  woke 信号。首版若无现成就绪事件可暂留延时,信号是终态。
- **未来 kind 的优先级各配各的**:woke 开机无竞争无所谓;bored 的自言自语
  必须低优先级(INFO 档),绝不打断进行中的对话——仲裁天然处理,这正是
  走 impulse 的又一收益。首版只做 woke,其余 kind 是枚举扩展,不加核。

连带退役:固定词池 GREETING_POOL/GREETING_EMOTIONS 及其禁停止热词子串
守卫单测一起删——LLM 生成的问候与 ghost 平时发言是同一风险面(靠 AEC 兜,
议题6),不需要也无法做词面守卫。

## 4. 结论③:TTS 预热与问候解绑

预热本质是 TTS 适配层的基础设施问题,靠"说一句话"暖连接是借用副作用。
终态 = wheel 加"启动即连"(eager connect),进 wheel PR 心愿清单(与
HearingSpeechTopic 字段、pack/unpack_v2 并列),不阻塞。过渡期苏醒问候的
发声照常起到预热作用。

诚实交代的代价:去掉固定池兜底后,**断网/LLM 不可用的开机 = 不问候也
不预热**(现状关闭问候同样牺牲预热,捆绑本来就在)。问候是 nice-to-have,
接受;预热的根治在 wheel PR。

## 5. 落地

独立小改动,不阻塞五阶段任何一步;GreetingNucleus 原文件退役,
LifecycleNucleus 从零写(mindflow 域,普通核,无任何 wheel 内部依赖写法)。

### 5.1 落地备注(2026-07-21, updated 2026-07-22)

**`asyncio.sleep(2)` 已移除。** `__aenter__` 内直接 `add_signal` 自触发 woke,
走正常 signal→impulse 通路。`with_bus` 在 `__aenter__` 之前已绑定,无竞态;
其他核的 `add_signal` 有 `is_running()` 门控,早到也不会误处理。

`ghoshell_moss` 包的 `GhostRuntimeLifecycleHook.on_started`（当前仅 `# todo`
注释）落地后可由 host cell 在管线完全就绪后发 woke 信号,替代核内自触发——
这是锦上添花,当前直接自触发已满足需求。

**`last_alive.txt` 路径改为 Storage 抽象(2026-07-22)。** 原先
`Path(__file__).parent.parent.parent.parent / ".moss_ws" / ...` 硬算路径,
现改为 `LifecycleNucleusMeta.factory` 首次调用时从 container 取 `Workspace`,
走 `ws.runtime().sub_storage("lifecycle").abspath() / "last_alive.txt"`，
与 identity service 同模式。物理路径不变。

**hint 清理性格指令(2026-07-22)。** 移除"别客套""放松,不用端着"等语气/性格
指令——那是 ghost persona 的职责,不是 LifecycleNucleus 的事。hint 只管事件方向。

**sleep kind 暂不实现(2026-07-22)。** `sleep` 的触发点不应绑在 `__aexit__`——退出时
信号管线、LLM 可能已停止,且异常退出也走 `__aexit__`,语义不对。正确时机是运行时
检测到空闲/主动触发(空闲超时、用户"我去睡了"、深夜定时),与 shutdown 解耦。
当前 v1 仅 `woke`,关机时 `_write_last_alive()` 落盘即够。

### 5.2 情境扩展

苏醒问候目前只有"时段"一条情境。跨会话记忆持久化(L1/L2)的现状调研、两路分类框架
(事件情境进核 fact / 常驻情境走 channel)和子任务切分见 `design/lifecycle-context.md`
(2026-07-21 定稿)。
