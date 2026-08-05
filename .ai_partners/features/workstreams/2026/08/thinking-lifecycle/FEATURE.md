---
created: 2026-08-04
depends: []
description: 通用 TaskSignal/TaskNucleus(thinking_effort 默认空, App 可覆盖) + ghost 思考 topic
  + moshi 心核 thinking mood + reachy_mini 思考动作。
milestone: null
priority: P2
status: completed
status_note: >-
  T1-T7 全部完成;T8 已回退(真思考棋力差, 恢复 ai_move 命令化)。T7: ThinkingMove(歪头 roll=-16 + 微低头 pitch=6 + 天线 25 慢波 0.4Hz), IdleMode.thinking, main.py ThinkingTopic 订阅(started→thinking/ended→breathing)
title: Thinking Lifecycle
updated: '2026-08-05'
---

# Thinking Lifecycle

## Motivation

给"思考"建立一条完整的、可观测的生命周期链路,并让 gomoku 的 AI 回合触发走通用 Mindflow 通道。

现状缺口:

- gomoku `_signal_ai()`(`apps/games/gomoku/main.py:79`)用 `matrix.session.add_input_signal(...)`
  通用文本信号,不经专用信号/nucleus 通道;
- orb.js 已定义 thinking mood(`viewkit/layouts/home/orb.js:69`),但 `_eval_mood()`
  (`moss_in_reflex/moss_in_reflex.py`)从未接线,心核永远不会进入 thinking 状态;
- 心智状态无 topic 发布者(`MOSS/manifests/topics.py:23` 注释:thinking 待 ghost/state 自报);
- reachy_mini 头只有 hold/breathing/head_tracking/listening 四种 idle mode,无思考姿态。

## Key Decisions

### 已定(结果)

- **泛化**:不做 app 专属信号(`GomokuSignal` 锁死单 App),做**通用 `TaskSignal` + `TaskNucleus`**,
  任何 App 想把一件事交给 Ghost 处理时都能发。gomoku 是第一个使用者。
- **命名从场景出发**:signal_name=`"task"` —— 场景是"App 把一件需要 Ghost 处理的事交过来",
  不是效果("deep_think" 之类以思考深度命名的被否)。
- **思考强度 = `Impulse.thinking_effort`**,不是 `strength`。`strength`(默认 100,0~1000)
  是 attention 仲裁强度(同优先级抢占),不动。
  `thinking_effort`(wheel `mindflow.py:391`,Literal 含 `'none'`/`'flash'`/`''`/`low`/`medium`/`high`/`max`)
  经 attention → `Articulator.thinking_effort()` → lynn `articulate()` 的 `_thinking_settings()`
  → `effort_model_settings()`(`src/framework/apps/memory/lynn_thinking.py:76`)。
  `'high'` = adaptive + `anthropic_effort='high'`。
- **TaskSignal 字段集**(定稿):
  `task_id`(App 侧关联,空则回落 signal.id)/ `title` / `content` / `source`(发起域)/
  `thinking_effort`(**默认 `""` = 不指定, Articulator 决定档位**,App 可覆盖;
  `effort_model_settings()` 中空串返回 None 走模型默认, 只有显式 high/max 才强制)。`priority()` 默认 `NOTICE`。
- **scheduled_at/repeat 不进信号**:调度是 reminder app 引擎的内部状态,触发事件不携带;
  经确认除 app 外无消费方。**reminder 本轮不迁移**(方案 B),维持 `ReminderSignal`/`ReminderNucleus`。
- **核行为**:`TaskNucleus` 复用 `InputSignalNucleus` 的 FIFO 聚合(多条 task 不丢),
  覆写 `_rebuild_impulse` 把 `thinking_effort` 从 TaskSignal meta 转发进 Impulse。
- **思考 topic 新建 `ThinkingTopic`,不复用 GhostStateTopic**:GhostStateTopic 的
  `articulating/waiting/idle` 轴描述输出过程状态;thinking 是 articulate 内认知子阶段,
  与 speaking 同流交织(lynn `_stream_thinking_to_session` 里 ThinkingPart 与说话 part 混流),
  塞进该轴无法区分思考与说话,也无 started/ended 生命周期事件语义;且其在 wheel,扩展要改
  site-packages。故新建。全仓库核实 GhostStateTopic 零发布零订阅,原 manifests/topics.py
  注释"待 ghost/state 自报"仅为计划,已更新。
- **thinking 心核优先级(已定)**:`deliberate listening > speaking > thinking > ambient listening > idle`。
  deliberate 可打断 speaking;thinking 不抢 speaking;ambient 不抢 thinking。(T6)

## Task Breakdown

> 顺序即依赖。末尾"需要探索"是尚未定死、实现时要先弄清的细节。

### T1. TaskSignal + TaskNucleus(framework 侧)

- **目标**:新建 `src/framework/mindflow/task_nucleus.py`:
  - `TaskSignal(SignalMeta)` — `signal_name()="task"`,字段:
    `task_id: str` / `title: str` / `content: str` / `source: str` /
    `thinking_effort: ThinkingEffort = ""`(默认空 = 不指定);`priority()` 返回 `NOTICE`。
  - `TaskNucleus(Nucleus)` + `TaskNucleusMeta(NucleusMeta)` — 消费 task 信号,
    产出 Impulse:`thinking_effort` 从 meta 转发(默认空, Articulator 决定档位)、
    `id=task_id or signal.id`、messages/description/hint 透传(description 可拼 `source: title`)。
- **实现参照**:`src/framework/mindflow/reminder_nucleus.py`(简洁形态)+
  wheel `input_signal_nucleus.py`(FIFO 聚合)。
- **已实现 (2026-08-04)**: `src/framework/mindflow/task_nucleus.py` 建成,
  `tests/mindflow/test_task_nucleus.py` 18 用例通过。
  - 多条 task 的 thinking_effort 取**最新**一条 — 与 base 用 latest 取
    id/description/hint 的语义一致, 最新提交的任务是当前焦点。
  - `_rebuild_impulse` 覆写: priority/strength 取 max、messages 全量 FIFO 透传、
    hint 取 latest、description 优先 latest.description 否则拼 `source: title`、
    id 取 `task_id or signal.id`、thinking_effort 取 latest_task。
  - thinking_effort 默认**空串**(非 high): 空 = 不指定, Articulator 决定档位;
    gomoku 等需要深度思考的 App 显式设 high/max。
  - **无 enum 可用**: wheel `ThinkingEffort` 是 `Literal` 不是 Enum,
    已确认代码库无思考强度 enum → 保持 Literal 字面值, 不做魔法值封装。

### T2. gomoku 改用 TaskSignal

- **目标**:`.moss_ws/apps/games/gomoku/main.py` `_signal_ai()` 从
  `matrix.session.add_input_signal(...)` 改为构造 `TaskSignal` 并
  `matrix.session.add_signal(signal)`;保留 `_ai_signaled` 防重入。
  **显式** `thinking_effort="high"`(TaskSignal 默认空串,不指定则 Articulator 自由决定;
  gomoku 需要深度思考必须显式设),hint 带 `<apps.games_gomoku:ai_move />`。
- **参照**:`.moss_ws/apps/utility/reminder/main.py:129` `_build_signal()`。
- **需要探索**:content 用完整棋盘(`board_to_text()`)还是局面摘要;description/hint 文案。
- **已实现 (2026-08-04)**: `_signal_ai()` 改为构造 `TaskSignal`
  (`source="gomoku"`、`title="AI turn"`、`thinking_effort="high"`) + `matrix.session.add_signal(signal)`;
  保留 `_ai_signaled` 防重入。description 仍 `gomoku: AI turn`。
  - **message/hint 干净切分**:message 只描述情况
    (`Your turn to play White on the Gomoku board.`),**hint 带完整指令**
    (`Play White's move using <apps.games_gomoku:ai_move />.`)。
    原因:hint 是 wheel 的本帧临时指令(`memento.py:236` 渲染为 `tag='hint'`,
    只在 `as_request_messages()` 出现、**不进 `as_history_messages()`**),命令放 hint
    不会沉淀进多轮历史;若同时留在 message 里则该指令仍会污染上下文(最初实现
    命令两处都写,是冗余,已改干净切分)。
  - **content 定稿 = 局面摘要**(`White (AI) to move. Last black move: (r,c)`),**非完整棋盘**:
    棋盘权威源是 channel `context_messages`(既有流程已证明),重复整盘会冗余且有发散风险。
  - **thinking_effort 确认 high,非 max**:两者同路径(adaptive + `anthropic_effort`),
    但 max 档实测思考吃到 ~27k tokens(`lynn_thinking.py:23`),每步棋都这么深不划算;
    gomoku 落子计算由内置 alpha-beta 完成,ghost 的 thinking 是策略层面,high 已够。
  - 验证:gomoku app venv 完整 import OK;TaskSignal → TaskNucleus 端到端
    Impulse `thinking_effort="high"` / `priority=NOTICE` / hint / description 全正确;
    T1 测试 18 用例回归通过。
  - **hint 走 ai_move(定稿)**:委托内置 alpha-beta 落子;T8 曾实验改真思考
    (`think_move`),棋力差已回退,恢复本流程(见 T8)。

### T3. TaskNucleus 登记 manifest

- **目标**:`.moss_ws/src/MOSS/manifests/nuclei.py` 加
  `task_nucleus_factory = TaskNucleusMeta()`,注释说明消费方是任意 App 的 task 信号。
- **已实现 (2026-08-04)**: `MOSS/manifests/nuclei.py` 登记
  `task_nucleus_factory = TaskNucleusMeta()`(import + 模块级工厂实例)。
  探索结论:**只全局,不进 mode 级** — task 跨 mode 常驻,
  与 reminder/email 等跨 mode 核同款处理(mode 级 nuclei.py 仅 `from MOSS.manifests.nuclei import *`
  拉全量全局核,再追加 mode 专属核)。
  验证:import 无循环依赖;isinstance 扫描发现 7 个工厂含 task_nucleus_factory;
  `name()="task_nucleus"`、`signals()=['task']`;T1 测试 18 用例回归通过。

### T4. ThinkingTopic 建模

- **目标**:新建 `src/framework/topics/thinking.py`:
  `ThinkingTopic(TopicModel)`,kind 生命周期(`Literal["started","ended"]`,或含更多阶段),
  `topic_type()="thinking"`、`default_topic_name()="thinking"`。
- **已实现 (2026-08-04)**: `src/framework/topics/thinking.py` 建成,
  `framework/topics/__init__.py` 导出;`MOSS/manifests/topics.py` 过时注释同步更新。
  - **新建,不复用 GhostStateTopic**(Key Decision 1 定稿):理由见 Key Decisions 已定。
  - **字段最小化**(逐字段过消费方后砍掉):`kind`(核心生命周期事件)+ `ghost`(谁的思考,
    跨进程身份,与 wheel GhostStateTopic 同名字段一致)+ `thinking_effort`(ThinkingEffort,
    默认空串,域事实)+ `summary`(ended 可选摘要,FEATURE.md 探索点)。
    **砍掉**:`source`(无消费方;TaskSignal.source 讲任务来源,思考事件不携带)、
    `thinking_id`(当前无 interleaved 配对需求,T5 自管)、`ts_start`/`ts`(`TopicModel.meta`
    自带 `created_at`)。
  - **kind 两态**:started/ended。interleaved 思考输出交织用多次 started/ended 表达,
    不引入中间态;打断/异常也必发 ended(不悬挂)。
  - **验证**:`kind`/`thinking_effort` 非法值 pydantic ValidationError 拒绝;
    `topic_type()`/`default_topic_name()`/`topic_schema()` 均 `thinking`;导出无循环依赖。
  - **topics manifest 探索结论**:本仓库 topic 注册 manifest 对运行**非必需**——
    `moss manifests topics` 显示 0 个(HearingTopic 也未注册);pub/sub 按
    `default_topic_name()` 做总线 key,类直接 import 即可工作。故 ThinkingTopic 与
    HearingTopic 同款处理:**只定义 + __init__ 导出,不进 MOSS/manifests/topics.py**。

### T5. ghost 发布 thinking topic

- **目标**:`MOSS/ghosts/lynn.py` 在思考流生命周期发布 `ThinkingTopic`:
  started — 首个 `ThinkingPart` 到达(或 articulate 思考开始);ended — 最后思考 part 结束 / `finally` flush 后。
  发布 API:`matrix.session.topics.pub(ThinkingTopic(...))`。
- **已实现 (2026-08-04)**: `_stream_thinking_to_session` 按 ThinkingPart 生命周期发布,
  新增 `_publish_thinking`(发布 + 失败旁路)与 `_thinking_digest`(摘要截断)。
  - **精确起止点定稿**: 段开始 (pending 0→非空, 首个 `PartStartEvent(ThinkingPart)`) → `started`;
    段结束 (pending 非空→0, 最后 `PartEndEvent`) → `ended`;`finally` 残余 flush 后必补发 ended。
    interleaved 多段思考 = 多对 started/ended(每段连续思考一对);重叠开着的 thinking part
    (pending 2→1→0) 归并为一对。
  - **off 档零发布(自洽)**: 挂钩在 ThinkingPart 到达上, off 时模型不产生 ThinkingPart → 零事件,
    无需额外分支。
  - **ended 带截断摘要**: `summary` = 本次思考内容 digest 前 200 字符(跨段累计);完整思考仍走
    `session.output("thinking")`。截断防 high/max 档大段思考全文上总线。
  - **打断/异常不悬挂**: `finally` 无条件执行, started 已发则 ended 必达(CancelledError 也走
    finally; 残余 thinking part 收不到 PartEndEvent 时 flush 后补发 ended)。
  - **effort 域事实**: event_stream_handler 签名为 `(ctx, events)`, 在 articulate 内用闭包
    `_thinking_handler` 把本次 `effort` 带给发布事件(ThinkingTopic.thinking_effort)。
  - **API 核实**: `matrix.session.topics.pub(topic)` 对 TopicModel 走 `to_topic()` → 空 name 回落
    `default_topic_name()`(="thinking");服务未运行是安全 no-op(仅 log)。pydantic-ai 的
    event_stream_handler 先 probe(返回 coroutine 则 close 不执行)再 observer re-invoke,
    无重复副作用。
  - **验证**: 新增 `tests/ghosts/test_thinking_topic_publish.py` 7 用例(单段/零事件/interleaved
    多对/重叠归并/残余 flush 补发/started 无 ended 不悬挂/摘要截断);T1 测试 18 用例回归通过;
    lynn 模块 import 无循环依赖。

### T6. moshi orb thinking mood 接线

- **目标**:`moss_in_reflex.py` 增加 `ThinkingTopic` window 订阅,`_eval_mood()` 加 thinking 分支;
  orb.js thinking mood 打磨定稿。状态切换走既有 `SetEvent(field="orb_mood", data=mood)`。
- **已实现 (2026-08-04)**:接线 + thinking 动效均完成。
  - **优先级(定稿)**:`deliberate listening > speaking > thinking > ambient listening > idle`,
    已写进 `_eval_mood()` 注释。deliberate 可打断 speaking;thinking 不抢 speaking;
    ambient 不抢 thinking。
  - **thinking 分支**:`_thinking_window = create_window_for(ThinkingTopic, max_size=5)`。
    遍历 `values()`,最新是 started → 记 `_last_thinking_at`(monotonic)返回 `"thinking"`;
    最新是 ended → 释放优先级往下看,但 **holdoff 2.0s**(`_THINKING_HOLDOFF=2.0`,
    参照 `_SPEAKING_HOLDOFF`)内仍维持 thinking —— 防 interleaved 段间 / 回复生成间隙闪断,
    等 speaking 起来接管或段间隙里续上 started。三路(thinking/hearing/runtime)任一变化统一
    `_eval_mood`,避免竞争覆盖;`_thinking_window.on_change(_on_mood_change)` 注册。
  - **orb.js thinking 动效定稿**(VER 44):电紫配色(`a=[180,84,250]` / `b=[96,32,180]` /
    `c=[255,185,255]`,与 idle 拉开距离)+ **内部旋涡**(能量丝 2.2x 环绕,思绪在转)+
    **核心神经式闪烁**(双频拍频明暗)。视觉语言:**speaking = 向外**(bias +0.7、火花)、
    **thinking = 向内**(bias -0.35)且内部忙碌、外壳沉稳(breath 4.2 / wobble 0.32)。
    迭代过程否掉的方案:向外扩散波(读起来像说话)、彗星拖尾(头部畸形/不流畅)。
  - **验证**:`framework.topics.thinking` 在 reflex venv import OK(无循环依赖);
    `moss_in_reflex` 全模块 import OK(6 个 layout 全部加载);`py_compile` SYNTAX OK。

### T7. reachy_mini 思考动作

- **目标**:`.moss_ws/apps/bodies/reachy_mini/`:
  - `src/components/head.py` `IdleMode` 加 `thinking`;
  - `src/moves/head_move.py` 加 `ThinkingMove`(Move 接口:`duration` + `evaluate(t)` → 三元组);
  - `_run_idle_mode` 加 `thinking` 分支;
  - `main.py` 订阅 `ThinkingTopic`:started → `switch_idle_mode("thinking")`,ended → 回 breathing。
- **参照**:`ListeningMove`(attentive pose + 触角微颤)与 `_watch_hearing()`(main.py:157)。
- **需要探索**:思考姿态设计——头部轻微下沉/偏转、触角幅度与频率;与 listening 姿态的区分度。
- **已实现 (2026-08-05)**: `ThinkingMove`(歪头 roll=-16° + 微低头 pitch=6° + 天线 25° 慢波 0.4Hz),
  `IdleMode.thinking`, `Head._thinking()`, `_run_idle_mode` thinking 分支,
  `main.py` `_watch_thinking()` 订阅 `ThinkingTopic`(started→thinking / ended→breathing)。
  `tests/state/test_head_thinking.py` 4 用例通过。
  与 ListeningMove 区分:listening 头微抬(z>0,pitch=-8°)+ 天线 40° 竖起高频 1.2Hz 微颤(向外专注);
  thinking 歪头(roll≠0)+ 天线 25° 中角慢波 0.4Hz(向内沉思);无 z 轴起伏与 breathing 拉开。

### T8. gomoku 真思考实验 → 已回退 ai_move

- **背景**:T2 定稿时 hint 走 `ai_move`(委托内置 alpha-beta 落子),lynn 以
  `thinking_effort="high"` 思考后再调 `ai_move`,实测"接思考有点呆"。曾实验把落子
  交给 ghost 真思考:新增 `think_move(row,col,reason)` 命令、`ai_move` 撤命令化、
  hint/context 改引导读盘推理。
- **结果(已回退 2026-08-04)**:真思考棋力明显更差,用户判定"效果比较差",回退到
  `ai_move` 命令化。命令面恢复:
  - `ai_move()` 恢复 `@channel.build.command()` 对外暴露(alpha-beta 落子);
    `ai_best_move()` 内部纯函数不动。
  - `move(row,col)` 保留(place white stone,voice/CTML 用)。
  - `_signal_ai()` hint 与 `context_messages` 恢复引导
    `<apps.games_gomoku:ai_move />`;`thinking_effort="high"` 保留(ghost 仍深度
    理解局面,落子计算委托 solver)。
  - 文档(gomoku CLAUDE.md、APP.md、本 FEATURE.md)同步回退。
- **结论沉淀**:落子可穷举 solver 化的任务型对弈不走 ghost 真思考路径——LLM 推理
  在可求解动作上是表演不是算力。thinking 链路(ThinkingTopic / orb thinking mood /
  reachy 思考动作)仍服务于真实认知型思考,不退。
- **验证**:py_compile SYNTAX OK;`think_move` 引用清零;`ai_move` 命令引用恢复;
  TaskSignal / `thinking_effort` 链路不变(T1-T6 不受影响)。

## Implementation Notes

### 已确认的架构事实

- **Signal/Nucleus/Impulse 范式**:信号发布 → 核消费 → 翻译为 wheel Impulse 进仲裁。
  核在 ghost/host 进程,经 manifests 注册;**无核消费的信号被静默丢弃**。
- **session 信号 API**(wheel `core/blueprint/session.py`):
  `add_signal(signal)`(原始入口)、`add_input_signal(...)`(InputSignal 便捷封装)。
  `SignalMeta.to_signal()`(wheel `mindflow.py:242`)把字段序列化进 metadata,`from_signal()` 还原。
- **topic 服务**(wheel `core/concepts/topic.py`):`topics.pub(topic)`、
  `topics.subscribe_model(Topic)`、`topics.create_window_for(Topic, max_size=N)`、
  `window.on_change(cb)`、`subscriber.poll_model()`。
- **moshi 心核**:`moss_in_reflex.py` `_eval_mood()`,优先级(T6 定稿)
  deliberate listening > speaking(含 2s holdoff)> thinking(含 2s holdoff)> ambient listening > idle。
  `_runtime_window`(AudioRuntimeTopic)、`_hearing_window`(HearingTopic)与
  `_thinking_window`(ThinkingTopic)三窗驱动。
- **reachy_mini 听感动作**:`main.py` `_watch_hearing()` 订阅 HearingTopic →
  `head.switch_idle_mode("listening"|"breathing")`;`IdleMode` 枚举在 `src/components/head.py`,
  动作类(`BreathingMove`/`ListeningMove`)在 `src/moves/head_move.py`。
- **ghost 思考流**:`lynn.py articulate()`(378)→ `run_stream(event_stream_handler=
  _stream_thinking_to_session)`(514)→ `_output_thinking()`(535)。思考 topic 发布点在此流程。