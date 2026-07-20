"""策略层【ghost 进程内】—— 人格与交互决策。★打磨区★

reaction 反应桶 · interject 应和 · stop_words 停止词。数据驱动(yml,落
configs/hearing/),经 MOSS ConfigStore 读取;缓存语义随 store。落地于阶段4。
详见 design/reaction-policy.md。

2026-07-20 hearing-app-migration 步骤4:
- AsrHotwordsConfig + asr_hotwords.yml 迁入 listener app(本 app 自管,见
  ``.moss_ws/apps/sensors/listener/policy/asr_hotwords.py``)。
- MergedHotwordProvider 迁入 listener app(``.moss_ws/apps/sensors/listener/policy/hotwords.py``),
  原因:listener main.py 直接读 AsrHotwordsConfig.words 与 PersonRegistry 合并,
  MergedHotwordProvider 在 ghost 侧 hearing_nucleus.py:311 是死 import(已清),
  唯一活消费在 listener 侧测试。
"""
from framework.hearing.policy.config import (
    InterjectWordsConfig,
    ReactionBucketsConfig,
    ReactionClassifierConfig,
    StopWordsConfig,
)
from framework.hearing.policy.interject.policy import WordPoolInterjectPolicy
from framework.hearing.policy.reaction.policy import BucketReactionPolicy
from framework.hearing.policy.stop_words import SubstringStopWordMatcher

__all__ = [
    "ReactionBucketsConfig",
    "InterjectWordsConfig",
    "StopWordsConfig",
    "ReactionClassifierConfig",
    "BucketReactionPolicy",
    "WordPoolInterjectPolicy",
    "SubstringStopWordMatcher",
]
