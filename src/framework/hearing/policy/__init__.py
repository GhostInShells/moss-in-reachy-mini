"""策略层【ghost 进程内】—— 人格与交互决策。★打磨区★

reaction 反应桶 · interject 应和 · stop_words 停止词 · asr_hotwords 热词。
数据驱动(yml,落 configs/hearing/),经 MOSS ConfigStore 读取;缓存语义随 store。
落地于阶段4。详见 design/reaction-policy.md。
"""
from framework.hearing.policy.config import (
    AsrHotwordsConfig,
    InterjectWordsConfig,
    ReactionBucketsConfig,
    ReactionClassifierConfig,
    StopWordsConfig,
)
from framework.hearing.policy.hotwords import MergedHotwordProvider
from framework.hearing.policy.interject.policy import WordPoolInterjectPolicy
from framework.hearing.policy.reaction.policy import BucketReactionPolicy
from framework.hearing.policy.stop_words import SubstringStopWordMatcher

__all__ = [
    "ReactionBucketsConfig",
    "InterjectWordsConfig",
    "StopWordsConfig",
    "AsrHotwordsConfig",
    "ReactionClassifierConfig",
    "BucketReactionPolicy",
    "WordPoolInterjectPolicy",
    "SubstringStopWordMatcher",
    "MergedHotwordProvider",
]
