"""listener app 策略区——本 app 内部 ASR 热词配置。

2026-07-20 hearing-app-migration 步骤4 收编:
- asr_hotwords.py:从 hearing 框架 policy/config.py 抽出的 AsrHotwordsConfig

MergedHotwordProvider 原 plan 也迁此,实施时评估为 Phase 5 后孤儿(生产零消费,
listener main.py 不再并入 StopWordsConfig),删除不迁。

ghost policy(stop_words/interject/reaction)随步骤5 迁 framework/mindflow/hearing_nucleus/policy/。
"""
from policy.asr_hotwords import AsrHotwordsConfig

__all__ = [
    "AsrHotwordsConfig",
]
