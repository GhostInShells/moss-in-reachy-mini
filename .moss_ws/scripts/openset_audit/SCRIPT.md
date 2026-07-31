---
description: 开集语料 → stella 最高 cosine → 分源 coverage + 低分聚类 + 高分抽查(bucket-taxonomy-openset-audit)
---

反应桶开集审计诊断(workstream `bucket-taxonomy-openset-audit`):

- 语料 `data/openset.csv`(`text,source`,source ∈ test/llm/public;test 是开发
  测试期实机语句,非正式使用,只作弱校准),诊断阶段**不标桶**;
- 匹配库读实盘 `configs/hearing/reaction_entries.csv` 全量(与生产 classify 同构,
  不做 held-out split——开集语料与库天然不相交);
- 模型/阈值读 `reaction_classifier_stella.yml`(ConfigStore),与生产同一份配置。

输出三块:

1. **分源 coverage** — 每源低于阈值占比 + 分数分布。低分 ≠ 全是缺陷
   (兜底可能就是合理反应),报告只给数字,三分判定(兜底合理/补条目/新桶候选)人工做;
2. **低分聚类** — 低于 near-band 上界的句子做 sklearn 层次聚类(cosine 距离),
   逐团列成员+最近条目,供人工审"这团话的合理第一反应是什么";
3. **高分抽查** — 高分区随机抽样列"句子→命中桶→最近条目",人工审
   "相似度高但反应不对"的拆桶信号。

用法:

    moss script run openset_audit
    moss script run openset_audit -- --near 0.60 --cluster-distance 0.45 --out report.md
