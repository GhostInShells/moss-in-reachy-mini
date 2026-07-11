---
created: 2026-07-11
depends: []
description: 为 Lynn 系 ghost 接入 thinking / interleaved thinking：思考期伴随表达 tool（dry_run
  门 + fire-and-forget）；LYNN_DEFAULT_THINKING 档位变量决定 ''
  的默认投影（非总闸），LYNN_ENABLE_INTERLEAVED_THINKING 独立开关，LYNN_FLASH_MODEL
  路由 flash 档到快模型。
milestone: null
priority: P1
status: in-progress
status_note: lynn.py 改造 + env 开关 + 测试完成,待实机验证
title: Lynn Interleaved Thinking
updated: '2026-07-11'
---

# Lynn Interleaved Thinking

> Use `moss features set-status lynn-interleaved-thinking <status> -m "note"` to update state.

## Motivation

当前 Lynn（`.moss_ws/src/MOSS/ghosts/lynn.py`）基于安装版 ghoshell-moss 0.1.0b0
的 Atom，thinking 默认关闭、没有任何 tool。上游 Atom 原型已经验证了一套
interleaved thinking 设计：

- 模型 thinking 期间可以通过 `moss_execute_ctml` tool 做**伴随表达**
  （说"让我想想"、表情、姿态）——即发即忘（fire-and-forget），无结果可等；
- 一切驱动世界/改变上下文的命令仍走**正文流式 CTML**，结果以 Observe 形式在
  下一个 Moment 回流（Mindflow 外循环）；
- 关键洞察：返回 Observe 的命令，其结果回流通道只存在于外循环。在 thinking
  tool 里提交它们，返回通道悬空，模型只能幻觉完成或轮询。所以 tool 内部用
  **dry_run 门**硬性拒绝这类命令（按命令自身 CommandMeta 声明判断，无中心化
  白名单，与 channel 可插拔兼容）。

本 feature 把这套逻辑落到 Lynn 层，并加环境变量做开关，便于在真机演出
（reachy mini）场景随时切换。

## 依赖可行性（已验证 2026-07-11）

本项目安装的 ghoshell-moss 0.1.0b0 **内核能力齐全**，只有 atom ghost 层是旧版。
因此全部改动落在本项目 `.moss_ws/src/MOSS/ghosts/lynn.py`，不需要升级/patch 包：

| 依赖 | 状态 |
|---|---|
| `shell.interpreter(kind='dry_run')`（容器 key `MOSShell`） | ✅ ctml_shell.py:383 |
| `CommandMeta.always_observe` / `meta.interface` | ✅ concepts/command.py:303 |
| `ThinkingEffort` + `articulator.thinking_effort()` | ✅ blueprint/mindflow.py:320,725 |
| pydantic-ai 2.0.0：`ToolReturn`、`run_stream(event_stream_handler=...)` | ✅ |
| anthropic 0.112.0：`BetaThinkingConfigEnabledParam`、beta headers | ✅ |

依赖接线：从 IoC 容器取**窄依赖**——`MOSShell`（dry_run 解析 + append 提交）
和 `Matrix`（`matrix.session` 就是 TUI 订阅的 session，做 thinking / tool
提交外显）。两个 key 在已安装的 0.1.0b0 里都已绑定。

注意：qinghan、tietou 直接复用 `LynnMeta`，本改动对它们同样生效。

## Key Decisions

### 1. 三个环境变量：默认档位 + interleaved 开关 + flash 路由

- `LYNN_DEFAULT_THINKING`（默认 `off`）：nucleus 无意见（thinking_effort=`''`）
  时这一轮的默认思考档位。`off` = `''` 不思考；`low/medium/high/max` = `''`
  投影到对应 budget（1024/4096/8192/16384）。**它不是总闸**——nucleus 显式
  声明的 `low`~`max` 在任何配置下都按声明思考，`none/flash` 在任何配置下都
  不思考。"出厂行为零变化"的保证来自：出厂值 off + 当前没有任何 nucleus
  声明 effort，而非开关拦截。`flash` 不是合法取值：它是供给侧路由（换快
  模型）的需求语义，作为 `''` 的默认投影与 off 行为重复。非法值 warning
  后按 off 处理。
  - 演进备注：最初设计是布尔总闸 `LYNN_ENABLE_THINKING` + build_agent 写死
    默认 budget 4096。改为档位变量的原因：(a) 消灭双份政策——4096 魔法数字
    与 `_EFFORT_BUDGET` 阶梯靠约定对齐，脆弱；(b) 默认深度是当前最主要的
    行为旋钮（所有 nucleus 都发 `''`），值得配置化且应以档位为单位而非裸
    token 数；(c) "总闸"语义被否决——ENV 管政策（`''` 怎么办），nucleus
    声明管需求，两者不该互相覆盖。
- `LYNN_ENABLE_INTERLEAVED_THINKING`（默认关）：控制是否加
  `anthropic_betas=["interleaved-thinking-2025-05-14"]` header **并注册**
  `moss_execute_ctml` tool。tool 的全部意义就是 thinking 期表达，没有
  interleaved 时注册它只会诱导旧式 tool-loop，所以两者绑定在同一开关。
  仅在 `LYNN_DEFAULT_THINKING` 非 off 时生效（off + interleaved 开 = 无效
  组合，按关处理，启动时打日志提醒）。已知限制：default=off 时即使 nucleus
  声明 high 触发了 thinking，那一轮也没有伴随表达——等 nucleus 分层真正
  用起来后再评估是否放开这个绑定。
- `LYNN_FLASH_MODEL`（默认空）：flash 档的供给侧路由——快模型名（如
  deepseek-v4-flash），与主模型共用 `ANTHROPIC_BASE_URL`/`API_KEY` 同一
  anthropic 兼容端点。这是 effort → (model, settings) 路由表的第一格：
  配置后 `effort='flash'` 的回合整轮 per-call 换到快模型（thinking 关）；
  未配置则退化为主模型关 thinking。它不是 `LYNN_DEFAULT_THINKING` 的取值
  ——flash 是需求语义（"快比好重要"），由 nucleus 声明触发，快模型是
  Ghost 层对它的供给侧兑现。

interleaved 开关取值 truthy 判断（`1/true/yes/on`，大小写不敏感）。三个变量
写入 `.moss_ws/.env.example` 并注释默认值。

### 2. 改动全部落在 LynnMeta / LynnGhost，不动安装包

安装版 `AtomMeta.build_agent` 写死 thinking disabled 且无 tools，无法参数化。
`LynnMeta` 覆写 `build_agent`（模型构造 + settings + tools 按 env 决定）；
`LynnGhost` 在自己的 `articulate()` 里加 per-call `model_settings` 与
`event_stream_handler`。上游 MOSShell 发新版后，这些覆写可以退役——在代码
注释里标记这一点。

### 3. moss_execute_ctml：dry_run 门 + fire-and-forget（照搬 Atom 原型语义）

依赖接线：tool 内 `ctx.deps.get(MOSShell)` 取 shell、`ctx.deps.get(Matrix)`
取 session 做外显（窄依赖，见"依赖可行性"节）。

1. 先 `shell.interpreter(kind='dry_run')` 纯解析（零副作用），
   `feed` + `wait_compiled(timeout=5.0, throw=False)` 后取 `compiled_tasks()`；
2. 任一 task 满足 `meta.always_observe == True` 或 interface 返回值含
   `Observe` → 拒绝提交，返回引导语（"结果以观察形式回流，thinking 中收不到
   ——写进正文"）；dry_run 自身失败不拦截，交给真实提交路径统一反馈；
3. 干净 → `shell.interpreter(kind='append')` + feed + `wait_compiled()`
   （保留 compile 等待，不等运行结束；`InterpretError` 以
   `compile error: ...` 反馈）；提交前用 `matrix.session.output('tool:exec',
   ...)` 外显到 TUI；
4. 成功只返回 `"submitted"`——**不回传 ongoing 状态**。未完成感是等待/轮询的
   诱饵：上游实验（蓝月审判 case）证明返回 ongoing 会诱导模型用
   `<wait/>`+`<noop/>` 重新发明轮询。
5. **不暴露 moss_observe**：thinking 内循环没有接收观察的通道，暴露它只会
   制造无限轮询。

docstring 即契约：fire-and-forget、无结果可等、正式动作必须写进正文。

### 4. 保留 Lynn 的打断安全 articulate，不照抄 Atom 新版

Lynn 现有的 queue + producer task 模式（隔离 run_stream，外层取消时显式
cancel + await producer）是为 mindflow 打断路径做的修复，Atom 新版没有这个。
迁移时在 producer 内部加 `model_settings=settings` 和
`event_stream_handler=self._stream_thinking_to_session`，队列结构不变。

thinking 事件经 `_stream_thinking_to_session` 缓冲后用
`matrix.session.output("thinking", ...)` 输出到 session（TUI 可见）。注意
run_stream 在 final result 出现后不再派发事件，末尾 thinking part 可能收不到
PartEndEvent，需在 finally 里 flush 残余缓冲。

### 5. 持久化维持 text-only，接受 thinking/tool 消息不跨轮

Lynn 的 ConversationStore 只存 moment_json + logos 文本，`model_history()`
重建的是纯文本历史。interleaved 的 tool-loop 由 pydantic-ai 在**单次
articulate 内部**闭环（thinking + tool-call + tool-return 都在同一次
run_stream 里），跨轮不需要回放 thinking 块。因此：

- 持久化保持现状（`save_model_request` 仍从最终 response 提取 logos）；
- 代价：`inspect` 历史里看不到往轮的 thinking/tool 轨迹——可接受，日志里有
  （`_log_round` 记录 tool_calls / thinking_parts / usage）。

被否决的替代：把 `stream.new_messages()` 序列化进 ConversationRecord——需要
改 framework/apps/conversation 的存储 schema，收益（跨轮 thinking 回放）
Anthropic 端点本身也不支持，不做。

### 6. 测试策略

- dry_run 门行为测试：真实 ctml shell + 窄依赖 fake（`_FakeCtx` 映射
  `{MOSShell: shell, Matrix: fake_matrix}`），覆盖拒绝 / 放行 / 混合三种
  情况；放行 case 在 channel 命令实现里打点，等命令真正执行到；
- env 开关矩阵测试：mock model，断言 settings / betas / tools 随环境变量
  正确变化（monkeypatch 环境变量，不联网）；flash 路由测试断言
  `LYNN_FLASH_MODEL` 未配置返回 None、配置后构造 thinking 关的快模型；
- 放 `tests/ghosts/test_lynn_thinking.py`，保持纯/快/离线。

## ThinkingEffort 使用姿势与原理（写给后续开发者）

### 决定链（谁说了算）

1. **源头**：`Impulse.thinking_effort`（mindflow.py:391），由产生 impulse 的
   nucleus 声明"这件事值得多少思考"。字段语义是**建议**，不是强制。
2. **内核预设**：command_logos 反射弧、interrupt_nucleus、command_nucleus、
   silent/notify 工厂组合都固定 `'none'`——反射不思考。
3. **attention 仲裁**：attention 持有的 effort 由**最后一个 complete impulse**
   决定（base_attention.py:531）；incomplete impulse 不改它。注意这意味着
   混合信号场景可能被后到的低 effort 降级（如复杂提问后紧跟 reminder）——
   ghost 层必要时可自保：看 moment percepts 组成取最大值。
4. **ghost 执行**：`articulator.thinking_effort()` 交给 ghost，
   `LynnGhost._thinking_settings` 是 lynn 对建议的执行策略。

### 各档位的设计（阶梯只管深度，不管外化）

| effort | 语义 | 行为（Lynn 已按此实现） |
|---|---|---|
| `none` | 不思考，甚至不该进大模型 | 内核对 `'none'` 走提前返回路径 |
| `flash` | **快比好重要**——寒暄、附和、条件反射式应答，用户在等的是响应本身 | 路由到快模型（配置 `LYNN_FLASH_MODEL`，整轮 per-call 换模型、thinking 关）；未配置退化为主模型关 thinking |
| `low` | **值得思考，但浅想即可**——问题简单但答案要对 | thinking 开，effort=low（DeepSeek 服务端折叠到 high） |
| `''` | 无意见，**用开发者配置的默认** | 投影到 `LYNN_DEFAULT_THINKING` 档位（见下）；协议不承诺思考与否，默认权在配置 |
| `medium` | 常规深思 | thinking 开，effort=medium（DeepSeek 服务端折叠到 high） |
| `high` | 深思 | thinking 开，effort=high |
| `max` | 极限深思 | thinking 开，effort=max |

- **演进备注（2026-07-11 实测后）**：档位实现从 budget_tokens 阶梯
  （1024/4096/8192/16384）改为 adaptive + 直传 anthropic effort——实测
  DeepSeek 端点忽略 budget、pydantic-ai 对新 Claude 模型客户端禁用
  enabled+budget，effort 才是两条链路都真实生效的深度旋钮（见"模型/端点
  验证"节）。表中行为列已按新实现更新；下方两条关于 budget 的 bullet
  是原设计的记录，保留供追溯。

- **`low`~`max` 全部带 thinking，单调递增**。曾有提案让 low 也关 thinking
  （省首包延迟），最终否决：那样在路由表落地前 low 与 flash 行为完全重合，
  协议定义的序关系在行为上塌缩一档。思考阶梯从 low 起步，flash/low 的区别
  是本质的——flash 换供给（快模型），low 浅想（同模型小 budget）。
- **budget 是上限不是配额**：模型想清楚了会提前停，`low` 不会强制烧满 1024。
  档位间的真实差异是"允许想多深"，不是"必须想多久"。语音场景 low 的首包
  延迟是已知 tradeoff，靠实机打磨政策数字，不改协议语义。
- **interleaved 不在这个阶梯里**——它是正交的模式开关，见下节。

`''`（默认情况）由 `LYNN_DEFAULT_THINKING` 决定——默认是什么由开发者配，
不由协议规定：

- `off`（出厂默认）：`''` 不思考（如 DeepSeek V4 Pro 裸跑，现状）；
- `low`~`max`：`''` 投影到对应档位，budget 烘焙进模型默认 settings；
- 叠加 `LYNN_ENABLE_INTERLEAVED_THINKING=1`（且档位非 off）：thinking 期
  获得 moss_execute_ctml 伴随表达 + tool 循环间保留思考。

该变量**只管 `''` 的投影，不是总闸**：nucleus 显式声明的 `low`~`max` 在任何
配置下都生效（per-call settings 覆盖），`none/flash` 在任何配置下都不思考。
出厂行为零变化的保证来自"出厂 off + 当前所有 nucleus 都发 `''`"，而非开关
拦截。

### interleaved 与思考强度正交（最终结论，勿绑成阶梯）

设计讨论中曾有提案把 interleaved 绑进强度阶梯（"high 起才开伴随表达"），
最终结论是**不绑**——它们是正交的两个维度：

- **思考强度（effort → budget）**：这个刺激值得多少认知资源，是**深度**维度；
- **interleaved + moss_execute_ctml**：思考过程要不要对外呈现，是**通道/模式**
  维度。它解决的是"思考期死寂"：复用 MOSS 的对外交互能力，让人不是干等，
  而是能感到"它在想"（填充语、表情、姿态）。

一个想 16384 但一言不发的 ghost，和一个只想 2048 但边想边说"让我捋一下"的
ghost，是四象限里的不同格子。把 interleaved 塞进阶梯 = 把两个维度硬压成
一维，与下节批评的"供给侧污染协议"是同一种维度错误。

两者之间真实存在的关系只有两条：

1. **前置依赖（不是强度关系）**：interleaved 的机制（tool 循环间保留 thinking）
   只有 thinking 开启才有意义——这正是两个 ENV 的绑定逻辑，当前实现天然
   就是正交开关设计，不需要改。
2. **激活策略可以参考 effort**：伴随表达的价值随思考时长增长（想 1 秒不用
   填充，想 10 秒死寂是灾难）。"effort 越高越需要伴随表达"成立——但这是
   Ghost 层的激活时机策略（effort 只是思考时长的便宜代理信号），不是语义
   从属。正确读法：**高强度时伴随表达从"可选"变成"必须"**，而非"高强度
   才配拥有身体"。

落地约束也印证正交：pydantic-ai 的 tool 注册在 Agent 构建期（ghost 级），
无法按 effort per-call 增删——interleaved 天然只能是模式开关，不是档位。

### 协议是一维的，其余维度在 Ghost 层（重要设计思想）

"聪明模型关 thinking" 和 "天然快的模型（DeepSeek Flash / Haiku）" 在 effort
这一维上投影相同，但确实是两回事——场景里其实不止一个维度：**推理深度
（deliberation）× 模型能力（capability）× 思考外化（interleaved，见上节）**。
设计结论：协议只承载深度这一维，其余维度**不进协议**。

- ThinkingEffort 表达的是**刺激侧的需求**（"这个刺激值得多少认知资源"），
  不是供给侧的实现。nucleus 产生 impulse 时只知道"这是寒暄"，它不应该、
  也没能力知道 Ghost 手里有哪些模型。
- 若把模型档位塞进枚举（flash_smart / flash_cheap），协议就被供给侧污染——
  枚举永远追不上模型市场。与 dry_run 门拒绝中心化白名单是同一个纪律：
  **需求声明进协议，供给策略留在使用点**。
- 供给侧的自由度在 Ghost 层承载：effort → **(model, settings) 路由表**。
  pydantic-ai 的 `run_stream` 支持 per-call `model=` 覆盖，所以 `flash` 可以
  路由到快模型（延迟优先，机器人上甚至可路由到本地小模型做断网兜底），
  `low` 路由到主模型关 thinking（质量优先）。同一协议，不同身体，不同策略。
- 路由表的第一格已落地：`LYNN_FLASH_MODEL` 配置后 flash 回合 per-call 换
  快模型，未配置退化为主模型关 thinking。其余档位仍只调 settings（模型
  同一个）——更细的路由（如按档位换模型）等 effort 分层真正用起来再做，
  原型阶段宁缺勿滥。

### _EFFORT_BUDGET 的设计思想

> **已退役（2026-07-11）**：实测 budget 在 DeepSeek 端点被忽略、在新 Claude
> 模型上被 pydantic-ai 客户端禁用，档位改为 adaptive + 直传 effort（见
> "模型/端点验证"结论节），代码中 `_EFFORT_BUDGET` 已由
> `_THINKING_EFFORTS` + `_THINKING_MAX_TOKENS` 取代。本节保留为历史设计
> 记录——其核心思想（"多少 token 是 Ghost 层政策，不进协议"）由 effort
> 直传映射继承。

```python
_EFFORT_BUDGET = {"low": 1024, "medium": 4096, "high": 8192, "max": 16384}
```

- **这是 lynn 层的政策，不是协议**：协议只定义 low~max 的序关系，多少 token
  是每个 Ghost 自己对"深度"的解释——和路由表同理，供给侧策略留在使用点。
- 数字取 2 的幂阶梯，`low=1024` 恰好也是 Anthropic budget_tokens 的下限。
- build_agent 烘焙的模型默认就是 `LYNN_DEFAULT_THINKING` 档位查这张表的结果
  （不写死任何数字）——`''`（用默认）和显式声明同档位行为一致，阶梯是唯一
  事实源。
- **interleaved beta 下 budget 是整回合总预算**（跨 tool 循环累计，允许超过
  单次 max_tokens），不是单次调用上限——评估 max=16384 是否够用时要按
  整回合算。
- 当前数值是初始值，未经实机打磨。调整时注意语音场景的 TTS 首包延迟约束，
  以及 Anthropic 对 budget_tokens 的下限要求（1024）。

### 当前现状与全局生效的含义

**目前所有 nucleus 都没有设置 thinking_effort（全是 `''`）**——
filler_audio_nucleus 还特意注释"只动 interrupt，不碰 thinking_effort"。
所以 `LYNN_DEFAULT_THINKING` 设成哪一档，约等于**每一轮普通对话都用那一档
思考**——它是当前最主要的行为旋钮，语音场景 medium 以上会明显推迟 TTS
首包。这是出厂值设 off 的原因。

### 下一步意图（未实施，记录方向）

**Lynn 层（供给侧执行策略）已按上述设计就绪**——档位映射、正交开关、伴随
表达管道都在。往后的工作全部在需求侧：上层 nucleus 产 impulse 时**遵循上面
的档位语义声明 effort**（只声明"这个刺激值得多少思考"，不关心 Ghost 用什么
模型/多少 budget 兑现）。

effort 分层的整体思路：**静态默认值打底（信号本性）→ 小模型补模糊地带
（廉价智能）→ 模型自我升级封顶（反身性）**：

1. 大部分信号的思考需求由类型天然决定，nucleus 静态写死即可：视觉社交事件
   （人脸/手势）→ `none/flash`；reminder → `none`；ASR 日常对话 → `low`；
   辩论/会议总结 → `high`。
2. 真正模糊的只有语音输入。参照 filler_audio_nucleus 的模式，让 fast-filler
   小模型顺便输出 effort 标签贴到 impulse 上——filler 和 effort 是同一个
   问题的两面（"这句话需要多少思考"），边际成本近零。
3. 更远：模型自我升级——soul 约定模型意识到问题超出当前深度时输出特定命令，
   nucleus 收到后重注入 `high` effort impulse，先快答占住对话再深思跟进。
4. 配套：命令失败后的重试 impulse 抬一级 effort；interleaved 开启时，
   `high/max` 档伴随表达从"可选"变成"必须"（思考期死寂在实体机器人上是
   灾难，恰是 moss_execute_ctml 的主场），soul 可约定深想前先口头声明
   （"这个我得认真想想"）占住对话。注意这是激活策略，不改变 interleaved
   与强度正交的定位。

这是一个粒度非常细、需要长期打磨的方向，本 feature 只交付开关与管道，
分层策略留给后续 feature。

## 模型/端点验证（2026-07-11，进行中——DeepSeek 实测未做）

供给侧路由表的政策数字必须按真实端点行为校准。验证工具：
`scripts/benchmarks/thinking_probe.py`——对齐 lynn 调用姿势（AnthropicModel +
per-call settings + `run_stream(event_stream_handler=...)`），在当前
`ANTHROPIC_*` 环境指向的端点上对照 lynn 现行 budget 方案与 effort 候选方案
（disabled / budget=1024 / budget=16384 / budget+effort=max / adaptive+effort=max），
观测 output_tokens / ThinkingPart 事件 / 耗时。**跑之前先
`echo $ANTHROPIC_MODEL $ANTHROPIC_BASE_URL` 确认链路**——Claude Code 会话
shell 与开发者终端的 env 可能不同（前者 claude-fable-5/clawfeeder，后者
deepseek-v4-pro 官方端点），曾因此得出互相矛盾的结论。

### 文档依据（DeepSeek 官方文档，未经探针实测）

- Anthropic 兼容端点：`thinking` "Supported (**budget_tokens is ignored**)"，
  `output_config` "Only effort is supported"，`anthropic-beta` header Ignored。
- Thinking Mode：effort 实档只有 high/max（low/medium 映射到 high，默认
  high；复杂 agent 请求自动 max）。
- 若文档属实，含义是：`_EFFORT_BUDGET` 四档在 DeepSeek 上行为塌缩为
  Think-High 一档，`max` 档够不着 Think-Max——正是本文档忌讳的"序关系
  塌缩"，只是发生在服务端而非协议层。**以探针实测为准。**

### 他链路实测（claude-fable-5 / clawfeeder 代理，2026-07-11，N=4/组）

- **pydantic-ai 2.0 对新 Anthropic 模型客户端禁用 budget**：claude-fable-5 /
  claude-mythos-5 / claude-opus-4-7 / 4-8 的 profile 标记
  `anthropic_disallows_budget_thinking`，发 enabled+budget 直接抛 UserError
  （不出网络），要求 `anthropic_thinking={"type":"adaptive"}` +
  `anthropic_effort`（low/medium/high/xhigh/max，wire 上即
  `output_config.effort`）。把 lynn 指到这类模型名会运行时崩溃（这条与
  端点无关，是客户端行为，确定）。
- effort 在该链路是真实深度旋钮：low vs max 的 output_tokens median
  3596 vs 16320，耗时 40s vs 135-317s；disabled 拦不住思考（照样 ~2600
  字符）。
- ThinkingPart 事件经 pydantic-ai（beta 路径）可达 handler；裸 SDK 非 beta
  路径在该代理上收不到 thinking 块。
- 该代理对 `AnthropicProvider()` 自建 client 返回 401，注入
  `AsyncAnthropic()` 可通。
- **以上仅证明该代理链路的行为，不能外推到 DeepSeek。**

### DeepSeek 官方端点实测（deepseek-v4-pro，2026-07-11，探针第一轮 N=3/组）

- **budget_tokens 被忽略——文档说法证实**：budget=1024 组 thinking_chars
  中位数 11854（远超 1024 token），与 budget=16384 组（15982）分布重叠。
  **lynn 现行 low~max 四档 budget 阶梯在 DeepSeek 上塌缩为一档**（约
  Think-High，out_tokens 中位 9k-12k，耗时 100-150s/hard prompt）。
- **disabled 真关思考**（0 thinking events，~1k tokens，18s）——none/flash
  档语义正确。注意这与 clawfeeder 链路相反（那边 disabled 拦不住）。
- **`adaptive` 类型被接受**，`effort=max` 真实解锁更深思考（thinking
  ~21k chars vs budget 组 ~15k）；enabled+budget+effort 与 adaptive+effort
  行为一致（budget 反正被忽略）。
- **thinking 事件正常回传** handler（每组数千 events）——
  `_stream_thinking_to_session` 外显在 DeepSeek 上有效。
- **max_tokens 是 thinking+正文的总上限**：effort=max 三次把 20000
  max_tokens 全部吃光、正文零字（pydantic-ai 报 token limit exceeded）。
  lynn 将来开 effort=max 时 max_tokens 必须给足，否则"想了三分钟一个字
  没说"。

### DeepSeek 官方端点实测第二轮：effort 扫档（deepseek-v4-pro，2026-07-11，N=3/组）

统一 adaptive+effort 姿势扫 `low/medium/high/xhigh/max`，max_tokens=32000，
跨组轮转派发（同题 hard prompt，5×5 骑士题）：

| 组 | out_tokens 中位 | thinking_chars 中位 | 1st_text 中位 | elapsed 中位 |
|---|---|---|---|---|
| disabled | 1748 | 0 | **0.9s** | 28s |
| effort:low | 12086 | 15829 | 167s | 179s |
| effort:medium | 11257 | 14429 | 136s | 148s |
| effort:high | 9418 | 12255 | 121s | 131s |
| effort:xhigh | 19862 | 25811 | 283s | 298s |
| effort:max | 23421 | 31539 | 339s | 348s |

- **文档属实：effort 实档只有 high / max 两级**。low/medium/high 三组分布
  完全重叠（low 中位甚至高于 high，纯噪声），证实 low/medium 折叠到 high；
  xhigh/max 明显分离出第二档（thinking 约 2 倍），xhigh 折叠到 max。
  **DeepSeek 上 lynn 的有效阶梯 = {off, high, max} 三级**，协议的
  low~max 序关系在服务端塌缩成两级（单调不减，序不逆转，可接受）。
- **1st_think 0.1~0.5s**：thinking 立即开始流出——thinking 外显 / 伴随
  表达有实时素材。
- **1st_text 量级**（hard prompt）：high 档开口前静默 ~2 分钟，max 档
  ~5.5 分钟，disabled 0.9s。日常对话会短很多，但量级关系不变——语音
  场景 `LYNN_DEFAULT_THINKING=off` 出厂值被数据强力支持；nucleus 声明
  低~max 档应留给"用户预期等待"的回合。
- max_tokens=32000 本轮零截断（max 档最高 27k）。

### 结论：`_thinking_settings` 最终改法（已实施 2026-07-11）

- wire 姿势换成 `anthropic_thinking={"type": "adaptive"}` +
  `anthropic_effort=<effort>`（low→low、medium→medium、high→high、
  max→max 直传）：DeepSeek 接受且真实生效；同时兼容 pydantic-ai 对
  claude-fable-5/opus-4-7+ 的客户端限制（enabled+budget 会 UserError），
  开发链路（clawfeeder）与实机链路（DeepSeek）同一份代码都能跑。
  代价：enabled+budget 的老 Claude 兼容路径放弃——本项目两条链路都不需要。
- `_EFFORT_BUDGET` 退役（budget 在两条链路上都无效/被禁）。
- `LYNN_DEFAULT_THINKING` 语义不变（投影到 effort 档位而非 budget）。
- max_tokens 给足：开 thinking 的回合建议 ≥32000（max 档实测吃到 27k）。
- `.env` 配 `LYNN_FLASH_MODEL=deepseek-v4-flash` 让 flash 档路由生效。

## Implementation Notes

- 落点：`.moss_ws/src/MOSS/ghosts/lynn.py`（LynnMeta.build_agent 覆写、
  LynnGhost.articulate 增强、_build_moss_tools、_thinking_settings、
  _THINKING_EFFORTS / _THINKING_MAX_TOKENS（原 _EFFORT_BUDGET，已退役）、
  _stream_thinking_to_session、_output_thinking、_log_round）。
- `stream.usage` 在 pydantic-ai 2.0 是属性不是方法，别写 `stream.usage()`。
- anthropic 兼容端点（如 DeepSeek）会忽略陌生 beta header，interleaved 开关
  打开对它们无害；`anthropic_thinking` settings 对非 anthropic model 自动忽略。
- 历史保存：Lynn 用 ConversationStore 而非内存 `_history`，`_log_round` 的
  `history=%d` 统计要改成基于 conversation turns。
- ~~已知风险（上游未决）：wait_done=False 疑似卡死~~ 已在上游解决
  （2026-07-11 人类确认），实机验证不再需要特别盯这个。
- 实现时发现：原 `save_model_request` 用 `hasattr(part, "content")` 提取 logos，
  thinking 开启后 `ThinkingPart` 也有 content 属性，会把思考文本泄漏进持久化的
  logos → 已改为 `isinstance(part, TextPart)` 精确过滤。

## 状态

- [x] LynnMeta.build_agent 覆写（env 开关 + settings + tools）
- [x] moss_execute_ctml（dry_run 门 + fire-and-forget）
- [x] LynnGhost.articulate 接入 effort settings + thinking 外显
- [x] .env.example 更新
- [x] 测试（dry_run 门 + env 矩阵 + flash 路由，`tests/ghosts/test_lynn_thinking.py` 26 passed）
- [x] DeepSeek 官方端点 thinking 行为实测（`scripts/benchmarks/thinking_probe.py` 两轮：budget 被忽略、effort 实档 high/max 两级）
- [x] `_thinking_settings` 按实测结论改为 adaptive+effort（见"结论"节）
- [ ] 实机验证（reachy mini）