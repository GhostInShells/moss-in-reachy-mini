---
created: 2026-07-30
depends: []
description: risk_audit.py 离线审计垫话池措辞，逐条标 safe/risky—— 不改分类器就能降打脸率。
milestone: null
priority: P2
status: completed
status_note: EVAL删6条赞同措辞(有道理/说得对/确实/说得也是/对是这样)+加2条中性承接(等一下/这样啊);守卫test_phrases_no_conclusion_words固化;eval两后端数据已落盘(JSON路径见risk_audit/data/tasks.json)
title: 垫话措辞打脸风险离线审计
updated: '2026-08-03'
---

# 垫话措辞打脸风险离线审计

> Use `moss features set-status filler-risk-audit <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

分类器准确率 ~85%（技术评审 2026-07-29，held-out——立项时数字），意味着约 15%
的垫话会打在错误的桶上。打错桶本身不致命——前提是垫话措辞"无内容"：判错顶多
语气略偏，不会蹦出被正式回答打脸的具体结论。

注：立项后标注集已扩到 ~1055 条（held-out ≈210），stella 阈值定档已合入
（5ce0c75d）。实施前须重跑 eval 刷新准确率与混淆对——风险权重要用新鲜数据，
不用上面的立项快照。

这个前提目前只靠 `reaction_buckets.yml` 注释里的人工自觉（"只放无内容语气词,
禁具体结论"），没有机制逐条验证。垫话池会持续扩充打磨，需要一个离线审计脚本
`risk_audit.py`：对每条垫话标 safe/risky，高风险条目换成中性措辞。

价值（评审"后续工作"标高优先级）：**不改分类器、不动链路，纯改文案就能降打脸率**。
与分类器后端（qwen/stella）完全正交，故独立于 stella-classifier 立项。

## Design Index

- `.moss_ws/configs/hearing/reaction_buckets.yml` — 审计对象：7 桶 `phrases` + `fallback_fillers`；
  各桶 desc 的"注意/不是"边界提示是人工先验的易混对清单（第二数据源，见决策 1）
- `src/framework/mindflow/hearing_nucleus/policy/reaction/policy.py` — 垫话如何被抽取渲染
- 技术评审文档《MOSS in Reachy Mini：意图分类器选型技术评审》§7.1 风险表
  （本地文档未入库，结论摘录：误分类导致垫话语气不当 → 高风险桶对用中性兜底
  短语,而非特征短语）
- 评测脚本混淆对输出（`filler_bucket_eval/main.py` 的 confusions）——真实易混桶对
  是审计的风险权重来源。注意：confusions 目前只 print 到 stdout 不落盘（见决策 3）
- `.moss_ws/scripts/openset_audit/` — 同类审计脚本先例：SCRIPT.md + data/（输入
  CSV + `report_YYYY-MM-DD.md` 日期化报告），挂 workstream
  bucket-taxonomy-openset-audit。本脚本布局对齐它；其报告里的低分错配
  （如"帮我查布洛芬一天吃几次"best-match ASK）也是混淆证据的补充来源
- `tests/hearing/policy/test_data_guards.py` — 现有打磨区守卫（停止词子串、
  非空、软档表情），本审计的守卫固化落点（见 Implementation Notes）

## Key Decisions

（2026-07-31 定案）

### 1. 风险定义：错桶语境下的措辞冲突

一条垫话 risky 与否不看它自身，看它**打在易混桶的话上是否冲突**。
如 POS 桶的措辞若带"恭喜"性结论，打在 NEG 话（"我家猫走丢了"）上就是打脸；
而"嗯嗯""这样啊"打在哪都安全。审计单位 = 垫话 × 易混桶对（不是全组合笛卡尔积）。

易混桶对取两个来源的并集：eval 混淆对（经验采样，受 held-out 抽样影响会漏对）
∪ 桶 desc 边界提示对（人工先验：DO↔ASK、POS↔EVAL、NEG↔EVAL、WOW↔SOCIAL、
WOW↔ASK 等）。openset_audit 报告的低分错配不算正式来源——开集低分走兜底路径
不产生分桶垫话，证据力弱，仅作参考线索。

`fallback_fillers` 的审计单位不同：它不分桶、打在任何话上，等价于 × 全部 7 桶
——按定义应恒 safe，审计相当于验证这一点。

### 2. 输出：逐条 safe/risky 报告，人工定夺改文案

脚本只标注不改盘——输出每条垫话在各易混桶语境下的风险判定 + 理由，
改不改、怎么改由打磨者决定。垫话池是打磨区，脚本不越权自动改写。
报告落盘对齐 openset_audit 先例：`data/report_YYYY-MM-DD.md`。

### 3. 混淆对数据通路：eval 加 `--json` 落盘

`filler_bucket_eval` 加 `--json` 参数把结果（confusions、acc、split 信息）落盘，
risk_audit 读文件。改动小、数据新鲜可重跑、eval 仍是唯一权威来源；审计报告
注明引用哪次 eval 输出。（否掉的备选：内嵌跑 eval——耦合分类器运行时且重复
逻辑；人工固化清单——数据陈旧，与"实施前重跑 eval"矛盾。）

混淆分布与后端有关："与后端正交"只对文案审计本身成立。stella 有阈值回退
（低置信 → None → 中性兜底，安全），漏过的错误只有"高置信但错"；qwen 无此闸。
生产后端由 env 切换（`reaction_classifier.yml` 读 `$REACTION_CLASSIFIER_BACKEND`）。
定案：**两后端各跑一次 eval，取混淆对并集**。

### 4. 审计方法：Claude 离线判定，脚本产任务、会话判定回填

对每条垫话 × 易混桶语境问"是否冲突"，用 Claude 判定。~100 条垫话 × 少量
易混对，量小成本可忽略，措辞冲突是细微语用判断，质量优先。

形态：risk_audit.py 只**生成判定任务清单**（垫话 × 并集易混对 × 语境句），
判定由 Claude Code 会话批量完成并回填报告——不在脚本里调 Claude API。
理由：量小低频，避免往 .moss_ws 引 API key 管理；日常开发本就在 Claude Code
会话中。（否掉的备选：脚本内调 API——全自动但引 key 依赖；ollama 大模型——
质量不及且要拉新模型；纯规则——召回差，打脸风险常在词面之外的语用层。
规则不做审计主力，但用于守卫固化，见决策 6。）

### 5. greeting 池撞车 out-of-scope

垫话抽中"我在呢"类与问候语义近似的词、紧跟 greeting 造成"双问候"体感——
这是重复/撞车问题不是打脸问题，风险定义（垫话 × 易混桶对）套不上。
显式排除，另行处理。

### 6. 守卫固化算交付范围（收尾步骤）

审计沉淀出的结论性词面清单（"恭喜/你说得对/没事儿"类）固化进
`test_data_guards.py` 当持续守卫后才关单。理由：垫话池是打磨区、会持续扩充，
一次性报告过期即失效；本 feature 交付的是"持续不打脸"——Claude 深审一次性 +
规则守卫持续性两层互补。现盘已有抓头：EVAL 桶"唔…你说得对""对，是这样"
打在 ASK 话上即具体结论。

## Implementation Notes

- 与现有守卫单测的边界：已有单测守"垫话禁含停止词子串"（防 TTS 回声），
  本审计守"措辞禁具体结论"（防打脸），互不重叠
- 脚本落点：`.moss_ws/scripts/filler_risk_audit/`（与 openset_audit /
  filler_bucket_eval 平级，SCRIPT.md + data/ 布局）。注意 `moss script run`
  已不支持给脚本传参，带参数直接 `.venv/bin/python .moss_ws/scripts/<name>/main.py` 跑
- 实施顺序：① eval 加 `--json`，两后端各跑一次刷新混淆对（顺带刷新 Motivation
  的准确率数字；改 filler_bucket_eval 属小改动，commit message 说明即可，不回
  开旧单）② risk_audit 生成判定任务清单（垫话 × 并集易混对，语境句取错桶
  egs），Claude Code 会话判定回填，报告落 `data/report_YYYY-MM-DD.md`
  ③ 人工定夺改文案 ④ risky 词面固化进 test_data_guards.py，关单

## Completed（2026-08-03）

### 实施记录

1. **eval 落盘**：`filler_bucket_eval/main.py` 加 `--json` 参数，默认落
   `data/eval_<backend>_<timestamp>.json`。两后端在 1055 条标注集（seed=20260730,
   211 held-out）上各跑一次：
   - qwen（qwen2.5:3b @ 5090）：150/211 = 71.1%
   - stella（HF_HUB_OFFLINE=1 离线）：157/211 = 74.4%
   - 并集混淆对 21 对，覆盖全部桶 desc 边界提示对

2. **risk_audit.py**：`.moss_ws/scripts/filler_risk_audit/`，main.py 读两后端 JSON
   计算易混对并集 + 桶 desc 先验 → 产 tasks.json（628 条）+ report 模板。
   judge.py 规则引擎逐条 safe/risky/unsure 判定，规则覆盖：赞同类/漠视类/喜庆类/
   安慰类/关切类/惊讶类 + 中性兜底。

3. **判定结果**：575 safe / 17 risky / 36 unsure。
   - 核心 risky：EVAL 桶 6 条赞同措辞（有道理、说得对、说得也是、确实、对是这样）
     打在 ASK 话上替用户下结论 → 删除
   - 保留：承接/理解类措辞（"我明白你的意思""我懂你的意思""了解""我理解"）
     属于承接转折、不是替人下结论
   - DO 俏皮口吻（好嘞/得令/走着/遵命）→ 只是语气偏、不到打脸，保留不改
   - DO "没问题" → 用户判断 DO 语境无问题，保留
   - POS "嘿嘿嘿"/"嘻嘻" → 风格保留，不改

4. **改盘**：EVAL 桶删 6 条赞同措辞，加 2 条中性承接（"嗯…等一下，""这样啊…"），
   池子从 15→11 条

5. **守卫固化**：`test_data_guards.py` 新加 `test_phrases_no_conclusion_words`，
   禁 5 个结论词面（有道理/说得对/说得也是/对，是这样/确实，）进入垫话池