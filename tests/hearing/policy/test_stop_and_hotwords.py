"""停止词匹配 + 热词单向并入——SubstringStopWordMatcher / MergedHotwordProvider。

真链路:真 ConfigStore 读实盘 stop_words.yml / asr_hotwords.yml。
"""
from __future__ import annotations

from framework.hearing.policy.config import (
    AsrHotwordsConfig,
    StopWordsConfig,
)
from framework.hearing.policy.hotwords import MergedHotwordProvider
from framework.hearing.policy.stop_words import SubstringStopWordMatcher, normalize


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


class TestHotwordMerge:
    def test_contains_all_asr_hints(self, configs):
        provider = MergedHotwordProvider(configs)
        merged = provider.hotwords()
        for w in configs.get(AsrHotwordsConfig).words:
            assert w in merged

    def test_stop_words_merged_one_way(self, configs):
        """停止词单向并入热词提示(治同音误字);单一来源仍是 stop_words.yml。"""
        provider = MergedHotwordProvider(configs)
        merged = provider.hotwords()
        for w in configs.get(StopWordsConfig).words:
            assert w in merged

    def test_deduped_preserving_order(self, configs):
        provider = MergedHotwordProvider(configs)
        merged = provider.hotwords()
        assert len(merged) == len(set(merged)), "热词表应去重"
        hints = configs.get(AsrHotwordsConfig).words
        # 提示词整体排在停止词并入之前(保序)。
        assert merged[: len(hints)] == hints
