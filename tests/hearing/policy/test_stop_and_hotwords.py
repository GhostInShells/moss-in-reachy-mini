"""停止词匹配——SubstringStopWordMatcher。

真链路:真 ConfigStore 读实盘 stop_words.yml。

2026-07-20 hearing-app-migration 步骤4:TestHotwordMerge(MergedHotwordProvider)
随 AsrHotwordsConfig + asr_hotwords.yml 迁入 listener app tests/test_hotwords.py。
本文件只剩 SubstringStopWordMatcher 测试(StopWordsConfig 随步骤5 迁 framework/mindflow/hearing_nucleus/policy/)。
"""
from __future__ import annotations

from framework.mindflow.hearing_nucleus.policy import StopWordsConfig
from framework.mindflow.hearing_nucleus.policy.stop_words import SubstringStopWordMatcher, normalize


class TestStopWordMatch:
    def test_matches_each_configured_word(self, configs):
        matcher = SubstringStopWordMatcher(configs)
        for word in configs.get(StopWordsConfig).words:
            assert matcher.match(word), f"停止词 {word!r} 自身应命中"

    def test_matches_when_embedded_and_punctuated(self, configs):
        """归一化去标点空白后子串命中:口令埋在句中、带标点也算。"""
        matcher = SubstringStopWordMatcher(configs)
        word = configs.get(StopWordsConfig).words[0]
        assert matcher.match(f"那个……{word}，好吗？")

    def test_non_command_text_misses(self, configs):
        matcher = SubstringStopWordMatcher(configs)
        assert matcher.match("今天天气不错我们出去玩吧") is False

    def test_empty_text_misses(self, configs):
        matcher = SubstringStopWordMatcher(configs)
        assert matcher.match("") is False
        assert matcher.match("，。！") is False
