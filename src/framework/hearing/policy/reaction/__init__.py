"""第一反应分类 + 垫话渲染(design/reaction-policy.md §6.1)。

classifier.ReactionClassifier(ABC): text → 桶 CODE(可空);
qwen_ollama.QwenReactionClassifier: 现实现平移(本地 Qwen,0.6s 硬超时);
policy.BucketReactionPolicy: 分类→查 buckets.yml→渲染 opening_logos CTML。
桶数据在 buckets.yml,经 ConfigStore 读取并缓存。
"""
