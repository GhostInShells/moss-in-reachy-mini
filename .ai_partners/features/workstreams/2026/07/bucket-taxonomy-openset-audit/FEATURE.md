---
created: 2026-07-31
depends: []
description: 收一批不带桶预设的日常开集语料,用 stella embedding 对现有 1012 条库做 盲区诊断+聚类,反推 7 桶该增该减——用数据回答桶数问题,不靠拍脑袋。
milestone: null
priority: P2
status: completed
status_note: 审计结论:7桶不增不减;回填44条,开集coverage 98.3%,held-out 74.4%
title: 反应桶分类体系开集审计
updated: '2026-07-31'
---

# 反应桶分类体系开集审计

> Use `moss features set-status bucket-taxonomy-openset-audit <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

当前反应分类是 7 桶(DO/ASK/POS/NEG/EVAL/WOW/SOCIAL,`reaction_buckets.yml`),
标注集 `reaction_entries.csv` 1011 条(2026-07-31 盘点,139–155 条/桶)。
**这些条目是从 7 桶反推生成的**——先有桶,再往每桶里手工标核心表达 + LLM
同义改写。

方法论缺口:闭集数据只能验证"7 桶内部分得准不准"(stella 70.9% / qwen 77.0%,
见 stella-classifier),验证不了"7 桶够不够/多不多"。闭集数据永远不会告诉你
开集里缺什么——0.55 阈值 / coverage 98% 是 2026-07-30 在 981 条集快照上扫出的
闭集数字(见 `reaction_classifier_stella.yml` 头注,库随后已长到 1011 条),
真实日常语料灌进来会掉,掉多少就是盲区多大。

历史上桶数一直在凭观察调(23 细桶→5→6→7,见 `reaction_buckets.yml` 头注),
每次都是"发现某类话没处放"的被动响应。本 feature 用一批**不带桶预设的真实
日常语料**主动做一次开集审计:量化盲区大小,对盲区聚类看自然成几团,
反推桶该增、该减还是该并——用数据回答桶数问题。

## Design Index

- `.moss_ws/configs/hearing/reaction_entries.csv` — 现有 1011 条闭集标注
  (`user_text,fine_code,bucket_code`,fine_code 可空),既是 stella 匹配库也是评测集
- `.moss_ws/configs/hearing/reaction_buckets.yml` — 7 桶定义,头注含桶数演化史
  与两条硬约束(垫话无内容、表情 ≤4s)
- `src/framework/mindflow/hearing_nucleus/policy/reaction/stella.py` — stella
  分类器,本审计复用其 embedding 基建(`infgrad/stella-base-zh-v3-1792d`,
  normalize + cosine)
- `.moss_ws/scripts/filler_bucket_eval/` — 现有评测脚本(--backend/--sweep-threshold),
  开集诊断脚本预计与其同级放置
- `.ai_partners/features/workstreams/2026/07/stella-classifier/FEATURE.md` —
  前置上下文:分类器双后端选型、1012 条集的来历、A/B 数字、恶性错向治理
- `.ai_partners/features/workstreams/2026/07/filler-risk-audit/FEATURE.md` —
  正交工作:垫话措辞打脸风险审计工具(见 Key Decision 5 的分工与衔接)

## Key Decisions

(draft——立项时定下的方向,实施中可修正)

### 1. 开集语料三源混合,互补分布偏差

单一来源各有死角,三源都收:

- **实机真实日志**(lynn snapshot / ASR 日志捞真实用户说过的话):零分布偏差,
  最真实,但积累量可能小——量有多少先盘点再定权重
- **LLM 模拟日常场景**:按生活场景(做饭/带娃/加班回家/看剧/闲聊…)生成对
  家用机器人说的话,**明确指示不参考 7 桶**——量大可控,但有生成偏差
- **公开中文对话数据集**(LCCC / 智能音箱 query 类):分布最野,但大量语料
  不符合"对家用机器人说话"的语境,需过滤

三条语料纪律:

- 开集语料在诊断阶段**不标桶**——先标桶就又把 7 桶的框套上去了,审计就失效了
- 三源合并后**去重**(LLM 生成语料内部重复率高),否则盲区占比和聚类团大小
  双双失真
- 每条带 `source` 列(test/llm/public),coverage **分源统计**——public 源
  分布最野,混成一个总数会被它拖偏

### 2. 诊断方法:复用 stella embedding,低分筛候选 + 聚类人工审

零新模型、零新依赖:embedding 复用 stella-classifier 基建,聚类用环境已有的
sklearn 层次聚类(hdbscan 不在环境里,不为此引新依赖):

1. 每条开集语料对现有库算最高 cosine 相似度(与生产 classify 同构)
2. 低分区(低于/接近 0.55 阈值)= 盲区**候选**。注意低分 ≠ 全是缺陷:生产
   链路低于阈值本就回退中性兜底,低分话要三分——(a) 兜底就是合理第一反应
   (b) 该归现有桶、补 CSV 条目 (c) 新桶候选。只有 (b)(c) 是真盲区,报告
   不许把低分占比直接当盲区大小报
3. 对低分句子聚类看自然成几团,逐团人工按上述三分审
4. 高分区也抽查:命中的桶是否合理——开集语料可能"相似度高但反应不对",
  这类是"桶该拆"的信号,纯看低分抓不到

### 3. 桶数判据:垫话反应类型数,不是语义团数

这套系统里桶的唯一职能是**选垫话+表情**(只选格子不生成内容)。所以聚类出
N 个语义团 ≠ 需要 N 个桶:

- 两个语义团如果配同一句"嗯嗯,我在听"就不该拆桶
- 反过来,一个桶内如果有的句子该"哈哈"有的该"抱抱",才是真的要拆
- 每个候选新桶必须回答:"它需要一套现有 7 桶给不了的第一反应吗?"

判据落到操作上:对每个盲区聚类团,人工问"这团话的合理第一反应是什么"——
若现有某桶垫话池已覆盖,归入该桶补 CSV 条目即可(不动桶);若都不合适,
才是新桶候选。

### 4. 产出:审计报告先行,动桶是独立后续

本 feature 的验收物是**审计结论**(盲区大小、聚类团清单、每团的归属建议、
桶数增删建议),不是改后的桶。理由:

- 动桶是高影响操作(desc/egs/垫话池/表情池/CSV 条目/eval 基线全联动,
  `reaction_buckets.yml` 头注明言"改桶数前先跑 eval")
- 审计结论可能是"7 桶够,补条目即可"——那就不存在动桶工作
- 若结论是增/减桶,按结论另立实施工作,继承本 feature 的数据资产

### 5. 与 filler-risk-audit 的分工:排序衔接,不合并

曾考虑合并:若审计导致动桶,新桶垫话池反正要重新定义,措辞风险审计似乎可以
一起做。否决合并,理由:

- filler-risk-audit 的交付物本质是**可复用工具**(`risk_audit.py`,对任意桶
  集合的垫话池 × 易混桶对跑审计),不是对当前 7 桶的一次性标注。桶数变了
  它不作废,反而更有价值——新桶垫话池是全新文案,恰恰最需要过风险审计
- 两者节奏不同:risk_audit.py 短平快、无论本审计结论如何都立刻有用
  (7 桶不变也能降打脸率);开集审计是探索性数据研究,周期长。揉进一个
  workstream,status 说不清,反向索引也糊

衔接方式:两 feature 独立推进;若本审计结论是增/减桶,后续实施工作
`depends` 两者,并把 `risk_audit.py` 作为**新垫话池的验收关卡**。

## Implementation Notes

- 立项背景数字(2026-07-31,来自 stella-classifier 定评):qwen2.5:3b 77.0% /
  stella 70.9%(held-out 196),stella 阈值 0.55 闭集 coverage 98%(981 条
  快照上的扫阈数)。开集 coverage 掉到多少是本审计第一个要量的数
- 实机日志盘点结论(2026-07-31):lynn debug snapshots 捞出 51 条去重语句,
  但**全部来自开发测试期,非正式使用**——说话内容本身带测试意图(探停止词/
  讲课/开灯等),不是零偏差真实分布。source 标为 `test` 不标 `real`,只作
  弱校准;开集主体靠 LLM 模拟 + 公开集,真正的 real 源等正式使用积累后再补
- 开集语料落 `.moss_ws/scripts/openset_audit/data/openset.csv`(`text,source`
  两列,入 git)——Key Decision 4 要求后续工作继承数据资产,资产必须有定所。
  与 `reaction_entries.csv` 物理隔离,审计期间不混入——CSV 是生产匹配库,
  混入未定桶的条目会直接改变线上分类行为
- 审计后的条目回填(归入现有桶的那部分)才进 CSV,走 stella-classifier 已有
  的 held-out 隔离纪律重跑 eval

## Audit Findings(2026-07-31,报告全文见 `.moss_ws/scripts/openset_audit/data/report_2026-07-31.md`)

- **结论:7 桶不增不减。** 开集 coverage 96.1%(闭集 98% → 开集只掉 2pp),
  低分+近阈 44 条(10.6%)逐条三分后新桶候选 0 团——没有一类话需要现有
  7 桶给不了的第一反应
- 最大系统性缺口是**生活知识/实用查询**(降压药几次/菜谱第三步/换算/运势…
  ~24 条):第一反应 ASK/DO 已覆盖,纯属库内条目密度不足,补条目即可
- 恶性错向 2 例均为词面陷阱非结构问题:「朋友结婚就剩我单身」→POS「我脱单了」
  (自嘲被打脸)、「小孩误吞了东西怎么办」→WOW(紧急求助配惊叹垫话)。
  紧急求助**不立新桶**,归 ASK 补条目根治错向
- 后续实施(另立工作或直接做):回填 ~40–60 条(ASK 生活查询/DO 讲解与
  继续类指令/NEG 自嘲丧话/紧急求助),held-out 纪律重跑 eval,垫话风险交
  filler-risk-audit 验收
- **回填已做(2026-07-31)**:+44 条(ASK 生活查询 17 + ASK 紧急求助 6 +
  DO 讲解/继续类 13 + NEG 自嘲丧话 8),CSV 1011→1055。关键纪律:回填用
  **改写句**不用开集原句——原句进库会让复跑审计命中 1.0,量不出泛化。
  效果:开集 coverage 96.1%→98.3%(llm 99.2%),恶性错向全根治
  (单身自嘲→NEG 0.838、误吞→ASK、继续讲→DO、真的假的→靠新增 WOW 条目);
  held-out eval 70.9%(196)→74.4%(211),p50 43ms
- 语料资产 414 条已定所(`openset_audit/data/openset.csv`,test 51/llm 237/
  public 126);public 源自 LCCC base test 分片(hf-mirror silver/lccc),
  规则过滤后再人工语境筛(删 74 条追星/指名/社媒专属)