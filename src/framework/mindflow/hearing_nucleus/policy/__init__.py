"""听觉策略层【ghost 进程内】—— 人格与交互决策。★打磨区★

reaction 反应桶 · interject 应和 · stop_words 停止词。数据驱动(yml,落
configs/hearing/),经 MOSS ConfigStore 读取;缓存语义随 store。

2026-07-20 hearing-app-migration 步骤5:
- 从 hearing 框架的 ``contracts/policy.py`` + ``policy/`` 合并迁入本子包。
- ``contracts.py`` 原是 contracts/ 一员(跨层契约),现并入 policy/ 子包——
  HotwordProvider/InterjectPolicy/ReactionPolicy/StopWordMatcher/InterjectDecision
  全部 re-export 自本 __init__。
- AsrHotwordsConfig + MergedHotwordProvider 已在步骤4 迁入 listener app,不在此。
"""
from framework.mindflow.hearing_nucleus.policy.config import (
    InterjectWordsConfig,
    ReactionBuckets2DConfig,
    ReactionBuckets23Config,
    ReactionBucketsConfig,
    ReactionClassifierConfig,
    StopWordsConfig,
)
from framework.mindflow.hearing_nucleus.policy.contracts import (
    HotwordProvider,
    InterjectDecision,
    InterjectPolicy,
    ReactionPolicy,
    StopWordMatcher,
)
from framework.mindflow.hearing_nucleus.policy.interject.policy import WordPoolInterjectPolicy
from framework.mindflow.hearing_nucleus.policy.reaction.policy import BucketReactionPolicy
from framework.mindflow.hearing_nucleus.policy.stop_words import SubstringStopWordMatcher

__all__ = [
    "ReactionBucketsConfig",
    "ReactionBuckets2DConfig",
    "ReactionBuckets23Config",
    "InterjectWordsConfig",
    "StopWordsConfig",
    "ReactionClassifierConfig",
    "BucketReactionPolicy",
    "WordPoolInterjectPolicy",
    "SubstringStopWordMatcher",
    "HotwordProvider",
    "InterjectDecision",
    "InterjectPolicy",
    "ReactionPolicy",
    "StopWordMatcher",
]
