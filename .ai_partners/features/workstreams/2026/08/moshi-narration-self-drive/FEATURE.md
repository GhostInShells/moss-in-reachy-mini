---
created: 2026-08-12
depends:
- chapter-structure-protocol
- moshi-watchdog-debt
description: moshi 讲课 loop 的目标状态：切 narrating + load_course 后，从准备动作到整课讲完全程自驱—— 读知识指针、排完整章、next_chapter
  推进、最后一章收束卸载，只有"整课讲完"才交付。现状是 model-discipline 依赖、无系统保证。本 feature 记录机械根因（observe 链断）、三档从简到难的
  推进路径，以及 2026-08-12 用户提出的"低优续推 impulse + 反射脑"机制设想与客观把关结论。 2026-08-12 定案：修法就是改讲课纪律（prompt），不碰系统、也不把知识文件内容塞给模型。
  核心规则：模型每一轮都以"会返回结果"的命令收尾（读知识文件 / 进下一章），讲课链条自动续。 代价：每章读外部知识文件多一次模型调用，用户接受。 规划（团队
  M1/M2）：M1 只做档位1（纯 prompt）；档位2 设计已定稿（事件驱动 Logos + 反思脑 + 小纸条，见"档位2"节），落 M2 实现。
milestone: null
priority: P1
status: in-progress
status_note: 档位1 prompt 改动全部就绪（T1/T2/规则3/T3 复盘），待 T3 真机复测 happy path
title: Moshi Narration Self-Drive —— 讲课 loop 从课程加载到课程讲完全程自驱
updated: '2026-08-12'
---

# Moshi Narration Self-Drive

> Use `moss features set-status moshi-narration-self-drive <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

moshi 讲课模式（narrating 态）的目标行为（用户原话意图）：

> 从切到 AI 讲 + 加载课程 → 完成课程准备动作 → 进第一章 → 每章先读所需知识（md 内联或文本指针
> `knowledges/xxx.md` 进章先读）→ 排完整章 → `next_chapter` 推进 → 一路到整课讲完 → 收束卸载。
> 全程自驱，只有到整课讲完才算交付；被打断响应人、完了继续。

当前自驱不稳定，四个症状（2026-08-11/12 真机观察）：
1. 准备动作做完卡住，不进第一章
2. 不读知识指针文件（纪律说"进章时读取"，模型不执行）
3. 讲一个节点就停
4. 讲完一章不自动 `next_chapter`

要回答的问题：**为什么这个 loop 不自己转？怎么让它从课程加载到课程讲完都系统保证地自驱？**

## 机械根因（已逐条验证到源码层）

Mindflow 是 **impulse 驱动**的。注意力循环 `base_attention._loop()` 每轮生成完 articulate+action 后只做一次检查：

```python
# .venv/.../ghoshell_moss/core/mindflow/base_attention.py:702-706
if self._ctx.get_observe_messages() is None:
    break  # 没有任何一方要求继续看，注意力自然结束
```

要继续下一轮模型生成，**这一帧里必须有至少一条命令产生 observe=True**。产生 observe 只有三种途径：

| 途径 | 来源 |
|---|---|
| 返回 `Observe` | moshi 的 `load_course`/`create_course`/`create_chapter`/`next_chapter`/`jump_chapter` |
| 返回 `CommandTaskResult(observe=True)` | moshi 的 `switch_state`（真正切态时） |
| 注册 `always_observe=True` | 目前没有任何讲课相关命令这么做 |

**叙述/协调命令全不产生 observe**：
- `speech:say` → 返回 None，默认 `always_observe=False`
- `gomoku:move/ai_move/human_move/reset_board/undo_move` → 返回 str，默认 False
- `ai_eye:blink/speaking/thinking/idle/...` → 返回 None/str|None，默认 False
- `reachy_mini` 肢体、viewkit 上屏/强调/清场 → 同理

`channel_builder.py:455,471` 写得明确：`always_observe=False` 时 `# return Any # 返回讯息反馈给上下文，但不需要触发 Re-Act`。

**结论**：只要某一帧里模型只发了叙述 + 身体/眼睛/屏幕协调命令，这帧结束就 `break`，回到等人类输入。今天的 loop 唯一能自驱的路径是——模型在**同一条回复帧里**把 `next_chapter`（Observe）跟叙述 CTML 一起发出来。这是"纪律依赖"而非"系统保证"，一断就停。

**换个角度看（关键）**：框架其实是支持"链式 observe 自驱"的——只要模型每帧末尾发一个 observe 命令（`next_chapter` 或读文件类命令如 `file_editor:view`），loop 就持续转，可以在**同一次注意力内**讲完整门课。所以：
- **档位1 的本质 = "帧末必 observe"**：让模型每帧以 observe 命令收尾，链就不会断。
- **档位2 的本质 = "链断了拉回来"**：链一旦断（observe=None 触发 break），由系统唤醒叙述者续上。

四个症状 ↔ 机械原因：

| 症状 | 机械原因 |
|---|---|
| 准备动作做完后卡住，不进第一章 | 模型在准备帧停下，同帧没发 `next_chapter`，frame 结束 loop 断 |
| 不读知识指针文件 | 纪律写明"进章时读取"，但模型没执行——纯 prompt 依赖 |
| 讲一个节点就停 | 模型提前结束，叙述命令不 observe → loop 断 |
| 讲完一章不自动进下一章 | 同上，帧里没带 `next_chapter` |

## 关键机制发现（支撑"低优续推"设想，2026-08-12 验证）

用户的设想核心是：一个**低优先级**的续推信号，只在**没有其他介入**时才占据主脑注意力。这个语义在框架里是现成的：

- **Priority 枚举**（`mindflow.py:63-74`）：`BACKGROUND = -1`（"永远不能挑战成功任何当前注意力"）… `FATAL = 5`（恒抢占）。
- **仲裁逻辑**（`base_mindflow.py:513-559`）：
  - 有活跃注意力时：`impulse.priority == Priority.BACKGROUND.value → done = False` → **被压制**，永不抢占（518-519, 547）。
  - **无活跃注意力时**（550-559）：任何优先级（含 BACKGROUND）都 `_create_attention_from_impulse` 创建新注意力。
- **结论**：BACKGROUND 信号 = "无人在场才动"——正是续推信号的语义落点。叙述帧结束 loop break 后无活跃注意力，BACKGROUND 续推能唤醒；人一说话，hearing WARNING 抢占。**"低优抢占注意力"的设想架构上成立。**
- **现成先例**：`reminder_nucleus`（`src/framework/mindflow/reminder_nucleus.py`）——App（utility/reminder）定时发 `ReminderSignal` 到总线，nucleus 消费转 impulse。续推机制可完全复用此模式（信号发布方在 moshi app 进程，消费核在 Ghost 进程）。

## 档位设计（从简到难，用户已拍板此顺序）

### 档位1 · 纪律硬化（纯 prompt，零机制）
把 narrating.md 硬化成**帧契约**：
- 进章先 `next_chapter` 认章 + 读知识指针（文本指针进章读取）
- 排完整章，帧末必发一个 observe 命令续链（`next_chapter` / `file_editor:view`）
- 最后一章 → `switch_state(default)` 收束
- 无打断不交还回合
instruction.md 补推进契约。直接治四个症状，但仍模型依赖——**happy path**。

### 档位2 · 课程会话作用域观察者（系统保证，safety net）【M2 落地，M1 不做】
> **规划（2026-08-12）：按团队 M1/M2 阶段，档位2 短期不做、落到 M2 实现。M1 只做档位1（纯 prompt）。**
> 本节是档位2 的设计定稿（供 M2 拾起），不是 M1 工作。

叙述者停住时由系统唤醒，不靠模型自觉。**生命周期 = `[load_course, 课程卸载)`**——装载课程时启动、卸载时退出，
不是"检测到停顿才触发"。触发是**事件驱动**的：监听 Logos topic，一轮对话落进 Logos 即检查点（**不做轮询**）。

观察者流程（2026-08-12 用户定案形态：**事件驱动 + 反思脑 + 小纸条**）：

```
轮落进 Logos → 把这一轮对话交给反思脑，判"是否符合预期"
    └─ 不达标（例：讲完这章内容却没用 next_chapter 推进）
         → 给主脑发一条定向"小纸条"（提醒该去推进下一章了）
         → 投递 = BACKGROUND impulse 带提醒文本
```

要点：
- **反思脑**：读这一轮对话，判主脑交互是否符合预期（预期标准见 Open Questions）。它读内容，能区分
  "讲完忘了推进"（提醒）vs"讲一半在等人/门控"（合法停顿，不动）——机械状态区分不了（KD 草案 E），
  这是它存在的理由；判的是**已完成的一轮**，快照稳定，无流式误判风险。
- **小纸条**：定向提醒（"你讲完第 N 章了，该 next_chapter"），比无脑"三选一"精准（读了内容）。
  投递用 BACKGROUND impulse：无活跃注意力时主脑醒来看到；人说话/主脑生成中被仲裁压制不抢（低优语义）。
- **保成本切法（AI 建议，未拍板）**：机械谓词先过滤合规轮（①发了 next_chapter/jump_chapter ②发了
  switch_state ③是对用户消息的响应 → 跳过），反思脑只处理"可疑轮"——判断力不丢，多数轮零 LLM。见 Open Questions。

**反思脑的"预期标准"（草案，待定——用户说"标准可以再聊怎么定"）**：判据住 narrating.md 帧契约，反思脑拿同一份判：

| 该做的事 | 反思脑查 | 不达标 → 小纸条 |
|---|---|---|
| 讲完一章 → 该推进 | 是否发了 `next_chapter`？ | 提醒 next_chapter |
| 最后一章讲完 → 该收束 | 是否 `switch_state(default)`？ | 提醒收束 |
| 答完用户/门控结束 → 该回讲 | 是否回到叙述？ | 提醒继续讲 |
| 合法停顿（等人/等门控/待响应） | —— | 不动 |

### 档位3 · 章末交互 + 定时推进（高阶）
章末 `say` 问"这章有问题吗？" → 等 3-5s → 自动 `next_chapter`。在 1/2 稳定后再做。

## 讨论轨迹

1. **起点（2026-08-11）**：用户描述 moshi 讲课 loop 应自驱（从加载课程到讲完才算交付），列出四个失败症状，问怎么让它自驱。原会话做了全量诊断：读 base_attention/mindflow/moshi.py/narrating.md/instruction.md/各协调 channel，锁定 observe 断链根因，提出三档路径。
2. **用户拍板"先只诊断不复改"（2026-08-12 凌晨）**：明确本 feature 当前阶段只诊断、不改码；诊断定稿（本文 Motivation/机械根因 即定稿内容）。
3. **用户独立想到"反思脑 + 低优续推"（2026-08-12 凌晨）**：在档位2 基础上往下想：Ghost 层判断"模型这一轮回答是否到位"需要反思脑（成本可能过高）；回到讲课场景——是否 load_course 时起一个 Agent/定时产 impulse 的东西，能看主脑上下文（Logos Topic；人 moment 有则用、无则加），自己用模型判断是否通知主脑继续讲；impulse 低优先级，无其他介入才占注意力。**本 feature 创建，用于维护此讨论并承接此前所有代码上下文。**
4. **客观把关（2026-08-12，本文档）**：肯定三条、推回三条、补两个关键缺口。详见下方 Key Decision 草案与 Open Questions。
5. **档位1 T1 实施（2026-08-12）**：narrating.md 硬化落地——做法1 装载精简（进章 `next_chapter`、跳段 `jump_chapter`、知识文件进章一并读）；做法3 删掉"一轮回复=排完一整章"，改为"每一轮都以「会返回结果」的命令收尾——读知识文件、讲完一章 `next_chapter`、最后一章 `switch_state(default)`"；`next_chapter` docstring 重写（见 KD 3）。实施中新增两条原则：**① 读文件只描述动作、不指名 channel**（moshi 不应知道其他 channel 存在，换读取通道模型自选，KD 2 修正）；**② 命令语义下沉 docstring 自描述**（narrating.md 不重复命令语义）。
6. **T2 验证即关闭（2026-08-12）**：instruction.md 对齐核对后确认无需改动——narrating 时 instruction.md（`channel.build.instruction` 常驻注入，moshi.py:75）与 narrating.md（状态 context，moshi.py:91）同时在场，帧契约已完整住 narrating.md；instruction.md 现有 4 条纪律与帧契约无矛盾，补全复制反而违反 KD 2/3"语义下沉不重复"。T2 以"验证无矛盾"关闭，文件不动。（注：此判断针对"帧契约"，不影响后来新增的全局选课纪律，见第8条。）
7. **两相结构硬化（2026-08-12）**：T3 真机测试遇到 bad case——用户只让进讲课模式未点名课程，模型列完课程列表后下一帧擅自 `load_course("新的眼睛")` 开讲。现有纪律（narrating.md 边界"人没点名就不开讲"、default.md"绝不自选 course"）都没拦住。根因：做法3 帧契约"不把回合交还"在"未点名"的门控处错误生效，把模型往"续链"推、越过了"等人点名"。修法：narrating.md 两相分离——课程未加载相只做选课引导（绝不自选开讲、等点名），课程已加载相才承载使命/做法/边界/出口。选课门控不再被讲课帧契约污染。
8. **instruction.md 加全局选课纪律（2026-08-12）**：bad case 复盘确认"course 未加载 → 引导点名、不自选不编造"是四个状态（default/narrating/following/authoring）共有的统一不变量（authoring.md 为空、无 prompt 层）；且已在多处复制带漂移。故 instruction.md 新增规则3「course 未加载时只引导选课」（不自选、不编造、只呈现列表引导点名、名逐字取），原规则3/4 顺延为4/5。定位是**共享底板/兜底**，不取代 narrating 两相结构（那是防污染修法）；各状态文件未加载句保留不瘦身。
9. **T3 复盘重写讲课纪律（2026-08-12，快照 #32 逐条验证）**：snapshot analyzer 定位两个根因——①读知识命令不可达：ghost 按纪律自创 `read_knowledge` 命令不存在 → INTERPRET_ERROR → 推断"内容已在正文里"跳过（KD 2"不指名 channel"假设被证伪）；②做法3"每一轮以 observe 命令收尾"太弱：模型按对话本能"演一个节点 + say 收尾"（output=303、interrupted=False 主动停），且 mid-chapter 无合法 observe 命令可续（next_chapter 跳章 / switch_state 退出 / 读文件只该进章一次）。修法三处（纯 prompt）：做法3 终态"一条回复=演完一整章"（明确执行单元 + 后果句"以说话/上屏收尾就停在这一步"）；做法1 指名 `file_editor:view`（KD 2 修订，保"换通道可换"）；「帧/observe/续链」行话全部去除——用户拍板不引入"帧"概念给模型，用系统提示已有的 `@observe` 语义 + 后果表述。用户拍板**不加 `read_knowledge` 命令**，保持档位1 纯 prompt。

## 结论（2026-08-12 定案）

> 本节回答两个问题：为什么章节不像 Skill 那样零内联自驱？怎么做到？结论先行：

**一句话定案：模型每一轮都以"会返回结果"的命令收尾（读知识文件 / 进下一章），讲课链条自动续。**

### 用户的三个原则（拍板，不可回退）

1. **不要 loader 内联。** 任何"系统层面设计结构、提前给模型注入"的做法都会压低模型自驱力上限——每做一件新东西都要预先设计 schema。reject。
2. **不要内部循环。** 把 narrating 从"一次发射"改成"harness 拿每个命令结果再调一次模型"的回合内循环，与 MOSS 的时序哲学（emission order = schedule、时间是头等公民）冲突。reject。
3. **接受代价。** 零内联的价 = 外部知识章多一次 LLM 调用 + 一次用户可见的短暂停顿。用户明确"这是值得的"。

### 概念解析：Skill 为什么能零内联，章节为什么不行

- Claude Code 的 Skill 能零内联自驱，靠的是**循环在回合内**：harness 拿每个工具结果再调一次模型，一轮用户请求 = 多次 LLM 调用；读文件免费且同回合。
- MOSS 的循环**在回合外**：命令结果（observe）触发下一轮 articulator（`base_attention.py` `observe=None → break`；`ghost_runtime.py:399-400` `action.outcome(observe=True)` → attention → 下一轮 articulator）。observe 单独就能续轮——真机已实证：无用户语音、仅含 observe 的 request 照样被响应。
- **两者都是循环。** 章节要 skill 化，不是给章节加内联，而是让 ghost 驱动 MOSS 的外循环：**每帧以 observe 命令收尾（`next_chapter` / 读文件类命令如 `file_editor:view`），链就不断。**
- 现有 narrating.md 做法 3"一轮回复=排完一整章"是**元凶**——它逼 ghost 在"读（要一回合）"和"演（一回合）"里二选一，选了演、丢了读。这条规则才是"必须内联"的错觉源头。

### 四症状的统一根因

进章不读知识指引 / 只演一个节点 / 不自动推进——三者同根：**narrating 纪律把"读"和"演"对立，模型选了"少做少取"。** 修正方向不是补内联，而是让"读"成为帧契约里自然的一环——读文件命令既是读、又是续链（当前实例 `file_editor:view`），一举两得。

## Key Decisions

> 以下为**草案/把关结论**，待用户确认后才转正。未实现任何机制改动。

### KD 草案 A. 续推核是 nucleus，不是 Agent
"load_course 时起一个 Agent"过重。nucleus 是"给 mindflow 的周期性输入信号"的原生原语（mode 的 `nuclei.py` 声明，Ghost 进程内）。Agent 是独立进程，为资源隔离/独立依赖而设——续推不需要进程边界。
**Why**：nucleus 在 Ghost 进程内，直接产 impulse 进仲裁；Agent 要过 Matrix 进程通讯，成本高且无必要。用户自己也在"也不一定是 Agent"之间摇摆。
**How to apply**：后续实现放 `show_moshi/modes/nuclei.py` 新增 ContinuationNucleusMeta。

### KD 草案 B. 判断放叙述者，不另起反射脑（核心把关）【已被用户档位2 定案推翻，2026-08-12】
> 推翻说明：用户选择事件驱动 + 反思脑（见"档位2"节）。改判的诚实理由——AI 此前的反对
> 打在稻草人上：反射脑不是判"章讲完没"（那叙述者知道），是抓"**讲完了却没推进**"的合规漏洞（叙述者恰好
> 会犯），且它能区分 KD 草案 E 的两种停顿；判的是已完成的一轮，快照稳定。保成本靠机械预过滤（见 Open Questions）。
> 以下原论证保留作历史。原始把关结论：**MVP 不做反射脑**。理由：
1. **重复**：叙述者已持有全部上下文（课程正文/知识在它 context 或可 view），反射脑读的是同一份信息的**流式快照**，还更旧。
2. **成本**：每轮检查多一次 LLM 推理，且要拉/拼 transcript。
3. **脆弱**：流式上下文快照时机敏感——读到一半帧就误判。
4. **不需要**：续推的信号不需要"替叙述者判断"——只需要"重新唤醒它，让它用纪律契约自己判断"。唤醒 payload 只带最小提示（"你在 narrating 且课程未自动推进：没讲完继续讲/讲完的 next_chapter/最后一章 switch_state(default)"），三选一是叙述者用自己的上下文做的廉价判断。
**Why**：判断"本章讲完没"本质上依赖课程内容+已讲内容的对照——这个对照只有持有全文的叙述者做得到，反射脑做就是重复且更贵。
**How to apply**：档位2 先做"窄条件检查触发唤醒"，反射脑列为档位3+ 的后置升级（当状态式唤醒被证伪——例如叙述者被唤醒后仍反复不动——才考虑）。

### KD 草案 C. 触发源用真实状态，不用 transcript 【触发方式已被用户推翻，2026-08-12】
> 推翻说明：用户明确触发是**监听 Logos topic**（轮落进 Logos 即检查点），不是 channel 轮询冷却。
> 原论证中"人介入由 BACKGROUND 优先级自动化解决"依然成立（小纸条投递用它）；"读哪当判据"改为反思脑
> 读这一轮对话。保留原始论证：续推信号的判定用 **moshi channel 的真实状态**（narrating？current_course 非空？上轮是否 next_chapter/jump_chapter/switch_state 推进过？+ 冷却计时），**不读 Logos Topic / 人 moment**。
**Why**：channel 在自家进程就知道这些状态，零 transcript 读取；"读人 moment 判断是否有人介入"在仲裁层已由 BACKGROUND 优先级解决（人说话→WARNING 抢占），不需要信号源自己判断"有没有人"。两个"要不要读 context"的问题，一个被重复性否掉（见 B），一个被优先级机制自动化掉（见机制发现）。
**How to apply**：`NarrationContinueSignal` 由 moshi app 进程按冷却发出（复用 reminder_nucleus 的 App→nucleus 模式），ContinuationNucleus 只做信号→BACKGROUND impulse 的 dumb 翻译。Logos Topic / 人 moment 的可用性留到实现后期、确有必要再验证。

### KD 草案 D. 有界唤醒，防 ping-pong
必须防"唤醒→模型不动→再唤醒"的无限循环。护栏：**每轮无进展最多唤醒 K 次、冷却 N 秒**，仍无进展则 yield 给人（叙述者大概在等人：门控/提问）。"进展" = 帧内出现 observe 命令或 switch_state。
**Why**：BACKGROUND 唤醒在"无活跃注意力"时一定会创建注意力；若模型被唤醒后仍不 act，裸定时器会无限唤醒。K 上限是保底逃生舱。
**How to apply**：channel 侧维护 `last_progress_ts` + `consecutive_nudge` 计数，超 K 停发信号。

### KD 草案 E. "讲完最后一章但忘了 switch_state" vs "讲一半停"的区分
纯状态无法区分（channel 看不到 say 内容、不知道正文讲到哪）。把关结论：**MVP 不区分**——唤醒后把三选一交给叙述者（KD 草案 B），payload 显式列出。区分留给反射脑（档位3+）。
**Why**：试图在 channel 侧精确判定课程是否讲完 = 把叙述者的正文对照问题搬回状态层，又贵又脆。
**How to apply**：唤醒 payload 就是"三选一"指令，叙述者拿它+自己上下文自判。

### KD 转正（用户已拍板）

- **KD 1 · 档位1 是本 feature 主路径（确认）。** 用户原则（不内联、不内部循环、接受 LLM 代价）恰好就是档位1"帧末必 observe"的语义。档位2（续推核）/档位3（章末交互）降为后置升级，不做 MVP。
  **Why**：用户要的是零内联自驱——档位1 是纯 prompt、零机制、不冲突任何原则，先验证它够不够，不够再上档位2。
  **How to apply**：分身按"档位1 任务清单"执行，档位2/3 只在 T5 的升级条件触发时才做。
- **KD 2 · "读知识指针"落地为"读文件"动作，不指名 channel（修正，2026-08-12）。** narrating.md 只描述"读文件"这个动作语义，不指名 `file_editor:view` 或任何具体 channel——moshi 不应知道其他 channel 存在。模型按可用命令自选读取方式（当前读文件命令 `file_editor:view` 是 `always_observe=True`，读必续链；未来有 bash 等可换）。
  **Why**：channel 间解耦。prompt 一旦指名 `file_editor:view`，就把 moshi 和 editor channel 焊死，换读取通道要跟着改 prompt；skill 类比——skill 不约束文件放哪个目录、用哪个工具读。读文件仍是"会返回结果"的命令，续链语义不丢。
  **How to apply**：narrating.md 做法1 写"进章时一并读"（不指名命令）；做法3 续链命令列举里，"读知识文件"不带命令名，只有 moshi 自己的命令（`next_chapter`/`switch_state`）才指名。
  > **修订（2026-08-12 T3 复盘，快照 #32）**：KD 2"不指名 channel"被证伪——真机 ghost 自创 `read_knowledge` 失败后推断"内容已在正文里"跳过读知识（turn 10 response）。不加新命令（用户拍板不加 `read_knowledge`）的前提下，"读知识"可达的唯一方式就是指名现有读文件命令。narrating.md 做法1 现已指名 `file_editor:view`（路径 = course 目录 + 相对路径拼全），保留"换通道可换"逃逸口不焊死。原假设仅在"模型能自选读取通道"上成立，快照证明它做不到。
- **KD 3 · "已装入不要再调 `next_chapter`"升格 red line（确认）。** 当前章正文已在上下文后，重演用已装正文、跳回用 `jump_chapter`，**绝不能** `next_chapter`（它只推进章指针）。
  **Why**：真机观察到"想重演当前章、action 却误调 `next_chapter`"而跳过整章剩余节点的失败——thinking 与 action 分裂时，`next_chapter` 的推进语义无歧义、破坏力大。把这条从"提示"升为 red line 成本为零。
  **How to apply**：语义下沉到 `next_chapter` 的 docstring（命令自描述 = prompt，所有使用场景共享），narrating.md 不重复命令语义。档位1 任务 T1 落实。

## 档位1 任务清单（交给分身执行，做完收尾本 feature）

> 范围：只改 prompt 纪律（narrating.md + instruction.md），零系统机制。按序执行：T1→T2 是改动，T3→T5 是验证与收尾。

- **T1 · 硬化 narrating.md 成帧契约（✅ 已实施，2026-08-12）。** 目标文件 `.moss_ws/apps/ui/moshi/states/narrating.md`。改动详情见讨论轨迹第5条：
  - 进章先 `next_chapter` 认章；正文「知识」段指向的知识文件，进章后先读再演。
  - 每条回复结尾必须带「会返回结果」的命令（读知识文件、讲完一章用 `next_chapter`、最后一章用 `switch_state(default)`）；不读完、不推进，就不交还回合。
  - 升 red line 下沉为 `next_chapter` docstring 自描述（它只推进、不重演），narrating.md 不解释命令语义。
  - 做法 3 终态（T3 复盘修订）："一条回复=演完一整章"，删除"读"与"演"的对立；说话/上屏/表情不续链、以它们收尾就停在这一步。见讨论轨迹第9条。
  - **两相结构硬化（2026-08-12，T3 测试发现 auto-pick bad case 后补）**：narrating.md 按【当前 course】是否在场分两相——「课程未加载 · 选课引导」与「课程已加载 · 讲课」，修选课门控被讲课帧契约污染，见讨论轨迹第7条。
  - **instruction.md 规则3（2026-08-12）**：全局选课纪律「course 未加载时只引导选课」，跨状态统一不变量落全局，见讨论轨迹第8条。
- **T2 · 对齐 instruction.md（✅ 已关闭，2026-08-12，验证即关闭、不改文件）。** 目标文件 `.moss_ws/apps/ui/moshi/config/instruction.md`。核对结论：narrating 时 instruction.md（`channel.build.instruction` 常驻注入，moshi.py:75）与 narrating.md（状态 context，moshi.py:91）同时在场，帧契约已完整住 narrating.md；instruction.md 现有 4 条纪律与帧契约无矛盾，全文复制反而违反 KD 2/3"语义下沉不重复"。故不做内容改动，T2 以验证收尾。
- **T3 · 真机验证 happy path。** 切 narrating + 加载含外部知识章的课程（如 `新的眼睛切分`），逐项确认：进章后自动读知识指针文件 / 一章完整演完不中断 / 讲完自动 `next_chapter` / 不误跳章 / 最后一章 `switch_state(default)` 收束。
- **T4 · 边界验证。** 讲一半被打断（人说话）→ 停下响应、恢复后从断点续；`jump_chapter` 跳段后按目标章继续；外部知识章读取失败/文件缺失时的行为（不应卡死或乱编内容）。
- **T5 · 收尾。** 若 T3/T4 表明纪律硬化足以自驱（happy path 稳定）→ 标记 feature completed、归档。若纪律失效（叙述者被唤醒后仍反复不动）→ **不在本 feature 实施档位2**——按团队规划档位2 落 M2（新 workstream 承接本节设计），本 feature 以档位1 结论收尾。

## Open Questions

**M1（档位1，当前）**
- ✅ **"帧契约"措辞（已定，2026-08-12）**：narrating.md 做法3 显式"每一轮都以会返回结果的命令收尾"，不用"帧""铁律"等约束词或新概念；读文件只描述动作、不指名 channel（KD 2）。T1 已实施。
- ✅ **T2 instruction.md 对齐（已关闭，2026-08-12）**：验证即关闭、不改文件——narrating 时两文件同在上下文，帧契约已完整住 narrating.md，instruction.md 无矛盾。

**M2（档位2，已决议项标注 ✅）**
- ✅ **触发源**（已决议）：监听 Logos topic，轮落进 Logos 即检查点，事件驱动、非轮询、非 channel 冷却。
- ✅ **判断形态**（已决议）：反思脑读这一轮对话判"是否符合预期"，不达标发定向小纸条。机械预过滤是 AI 保成本建议，未拍板。
- **反思脑的"预期标准"定义**：草案见"档位2"节四行表（推进/收束/回讲/合法停顿），待定稿。
- **机械预过滤是否保留**：合规轮（next_chapter/switch_state/回用户消息）零 LLM 放行 vs 每轮都喂反思脑——成本与判断力的取舍。
- **Logos Topic 的可用性与订阅面**：本轮对话如何取到（topic 结构、是否含 say/命令结果、人消息是否在场）——现在是档位2 的核心依赖，需实现前验证。
- **唤醒 payload 会不会占上下文**：小纸条（impulse messages）进 moment 的路径、token 成本——需验证（silent/notify ChallengeMode 已有 buffered 先例可参考）。
- **BACKGROUND 唤醒的时序竞争**：hearing WARNING 与续推 BACKGROUND 在"叙述者停→人同时开口"的竞争——需真机验证仲裁结果符合预期。
- **档位3（章末 say 交互 + 定时推进）**：仍在档位2 之后，M2 范围的最末。

## Design Index

- 前序（定下 next_chapter/jump_chapter 与知识三元素）：`chapter-structure-protocol`（2026-08，in-progress）——KD #3/#4/#9-#13 与本 feature 直接相关
- 前序（看门狗教训）：`moshi-watchdog-debt`（2026-07，completed）——**续推条件必须用真实状态（narrating + current_course + 课程未讲完），不用代理条件**；用代数/元数据做守卫已在看门狗上翻车
- 前序（next_chapter 曾被删又反转）：`moshi-course-context-on-demand`（2026-08，in-progress）——D7 曾删 next_chapter/jump_chapter 称"影状态"，被 chapter-structure-protocol #9 反转为资源注入机制重新引入；"章指针"在两 feature 间摆动过一次，本 feature 依赖当前态（指针存在）
- 同源核体系：`hearing-architecture`（2026-07，arbitration-nucleus 设计）、`src/framework/mindflow/reminder_nucleus.py`（App→nucleus 定时信号先例）

## 代码坐标

- 根因：`.venv/lib/python3.12/site-packages/ghoshell_moss/core/mindflow/base_attention.py:702-706`（observe=None → break）
- observe 语义：`.venv/.../ghoshell_moss/core/blueprint/channel_builder.py:455,471`（always_observe=False 时 return Any 不触发 Re-Act）
- 优先级与仲裁：`.venv/.../ghoshell_moss/core/blueprint/mindflow.py:63-74`（Priority 枚举）；`.venv/.../ghoshell_moss/core/mindflow/base_mindflow.py:513-559`（BACKGROUND 永不抢占 / 无注意力时创建新注意力）
- 定时信号先例：`src/framework/mindflow/reminder_nucleus.py`（ReminderSignal → ReminderNucleus → impulse）
- moshi 命令注册与 observe 命令：`.moss_ws/apps/ui/moshi/moshi.py:95-119`（注册）、`:314/:391/:415`（Observe 命令）、`:443-473`（switch_state 补丁，observe=True 切态回调）
- 现有纪律：`.moss_ws/apps/ui/moshi/states/narrating.md`、`.moss_ws/apps/ui/moshi/config/instruction.md`
- 核声明处：`.moss_ws/src/MOSS/modes/show_moshi/nuclei.py`（现 hearing/lifecycle/command 三核，新增处）
- 叙述/协调命令全不 observe（已逐一确认）：`speech:say`、`games/gomoku/main.py:443-511`、`games/ai_eye/main.py:177-271`、`bodies/reachy_mini/main.py`

## 探索路径（分身重建上下文的入口）

> 本 feature 的证据全部来自**版本化来源**（随仓库分发的文件）。运行时快照（`.moss_ws/runtime/debug_snapshots/`）是临时产物、不分发、可能被删，**不作判断依据**。分身要还原完整上下文，按此路径重走调研即可——不必重读全部结论（已在上方），重点是验证这些来源的现状：

1. **课程素材（外部知识章唯一一例）**：`.moss_ws/assets/moshi_courses/新的眼睛切分/01-无眼到有眼.md`（`## 知识` 标文本指针 `knowledges/无眼到有眼.md` 的写法，即"进章先读"的目标场景）+ `knowledges/无眼到有眼.md`。
2. **现有讲课纪律（待改）**：`.moss_ws/apps/ui/moshi/states/narrating.md`、`.moss_ws/apps/ui/moshi/config/instruction.md`。
3. **observe 链机制（机械根因）**：`.venv/.../ghoshell_moss/core/mindflow/base_attention.py:702-706`（observe=None → break）；`ghost_runtime.py:399-400`（`action.outcome(observe=True)` → attention → 下一轮 articulator）；`channel_builder.py:455,471`（always_observe=False 语义）。
4. **帧末续链命令（已确认可用）**：读文件命令 `file_editor:view`（`src/framework/editor/channel.py:131`，`always_observe=True`）；moshi 的 `next_chapter`/`jump_chapter`（`.moss_ws/apps/ui/moshi/moshi.py:391/:415`，返回 Observe）、`switch_state`（`:443-473`，切态 observe=True）。**prompt 不指名读文件命令（KD 2）**；`next_chapter` docstring 已重写（`:391-397`）。
5. **Skill 对比基准**：`skills/lynn-snapshot-analyzer/SKILL.md`——本项目 Skill 的写法（纯说明、零内联、模型自读自用），是"章节应长成的样子"的参照。

## Implementation Notes

- 当前阶段（2026-08-12）：**档位1 实施推进——T1 完成**（narrating.md 帧契约 + `next_chapter` docstring 重写，见讨论轨迹第5条）；**T1 补两相结构硬化**（narrating.md 按课程是否已加载分两相，修 auto-pick bad case，见讨论轨迹第7条）；**T2 验证即关闭**（instruction.md 帧契约无矛盾、不改文件，见讨论轨迹第6条）；**instruction.md 新增规则3 全局选课纪律**（跨状态统一不变量，见讨论轨迹第8条）；**T3 复盘重写讲课纪律**（做法3 终态"一条回复=演完一整章" + 做法1 指名 `file_editor:view`，去"帧"行话，见讨论轨迹第9条）——**待 T3 真机复测**（快照 #32 之后的净新状态）。档位1 是主路径（纯 prompt），档位2/3 只在 T5 升级条件触发时才做。
- 历史教训（moshi-watchdog-debt）：任何续推/守卫条件必须 check **真实 course 状态**（narrating + current_course set + 课程未讲完），不可用 channel 代数/元数据等代理条件。
- 章指针在 next_chapter/jump_chapter 上摆过一次（on-demand D7 删 → chapter-structure-protocol #9 重引入），本 feature 讨论的自驱推进依赖当前态（指针存在且返回 Observe）。