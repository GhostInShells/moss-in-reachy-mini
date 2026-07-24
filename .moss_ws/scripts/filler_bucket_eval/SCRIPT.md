---
description: 反应桶评测: 带标注测试集 → 活 policy 层分类 → 准确率/混淆对/延迟报告
---

评的永远是**活代码**(design/reaction-policy.md §5 结论④):

- 桶定义读实盘 `configs/hearing/reaction_buckets.yml`(经 ConfigStore,不碰绝对路径);
- 分类器用 framework 里的 `QwenReactionClassifier`(与生产同一实现/prompt/参数);
- 标注集(`dataset.py`)口语化、无标点,模拟 ASR final 文本;部分样本刻意落易混桶边界暴露混淆对。

标注按 23 细桶打标,跑分时按 `C7_MAP` 归一到当前生产桶再比对——生产桶若改粒度,只同步 `dataset.py` 里的映射,标注集本身不动。裁决标准 = 准确率 × p50/p90 延迟,改桶/换模型前先跑,别凭感觉。

eval 给足超时(20s),量的是分类器质量本身,不是 0.6s 生产超时闸;延迟单独成轴报。

用法: `moss script run filler_bucket_eval`
通过 ConfigStore 读取 reaction_classifier.yml(model/timeout/url),--model 可覆盖。只需本地 Ollama 在跑。
