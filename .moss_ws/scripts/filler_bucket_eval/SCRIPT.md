---
description: 垫话意图桶评测: 用带标注测试集直连 Ollama 跑 FILLER_BUCKETS 分类, 输出准确率/混淆对/延迟
---

评测的是 filler_audio_nucleus 的**活 prompt**(直接 import `_build_classify_system`),
改桶定义/few-shot 后重跑即可看效果。不需要 matrix 网络, 只需本地 Ollama 在跑。

用法: `moss script run filler_bucket_eval`
环境变量与 nucleus 一致: FILLER_OLLAMA_URL / FILLER_QWEN_MODEL。
