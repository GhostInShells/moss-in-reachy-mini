"""打磨区数据守卫——校验随仓库发布的 configs/hearing/*.yml 本身。

这些不变式每条有事故背书(见 design §6.1/§6.3),打磨者改盘时若踩线,
测试即刻拦下。真链路:读实盘 yml,不 mock。

2026-07-20 hearing-app-migration 步骤4:AsrHotwordsConfig 守卫随 yml 迁入
listener app tests/test_asr_hotwords_data.py。本文件只剩 ghost policy 三表
(应和词/反应桶/停止词)的守卫。
"""
from __future__ import annotations

from framework.mindflow.hearing_nucleus.policy import (
    InterjectWordsConfig,
    ReactionBucketsConfig,
    StopWordsConfig,
)
from framework.mindflow.hearing_nucleus.policy.stop_words import normalize

# 情感软档禁区:应和/垫话只取专注倾听者的柔和档,禁过火情绪。
_FORBIDDEN_EMOTIONS = {"excited", "angry", "surprised", "fear", "hate", "tension"}


def _stop_norms(configs) -> list[str]:
    return [normalize(w) for w in configs.get(StopWordsConfig).words if w]


class TestInterjectWordsData:
    def test_word_pool_nonempty_and_no_stop_substring(self, configs):
        """应和词非空,且归一化后不含任何停止词子串——TTS 回声漏进麦时,
        机器人自己的应和命中停止词会自触发打断(§6.3 最易踩的坑:"等等")。"""
        words = configs.get(InterjectWordsConfig).words
        stop_norms = _stop_norms(configs)
        assert words
        assert stop_norms
        for word in words:
            assert word
            norm = normalize(word)
            for stop in stop_norms:
                assert stop not in norm, f"应和词 {word!r} 含停止词 {stop!r}"

    def test_emotion_pool_is_soft(self, configs):
        emotions = configs.get(InterjectWordsConfig).emotions
        assert emotions
        assert not (set(emotions) & _FORBIDDEN_EMOTIONS)

    def test_emoji_pool_valid(self, configs):
        """应和表情池若配了则每个 emoji 非空。"""
        emojis = configs.get(InterjectWordsConfig).emojis
        for emoji in emojis:
            assert len(emoji) >= 1, f"表情池元素不可为空:{emoji!r}"

    def test_windows_are_ordered_pairs(self, configs):
        conf = configs.get(InterjectWordsConfig)
        for window in (conf.first_window, conf.repeat_window):
            assert len(window) == 2
            assert 0 < window[0] <= window[1]


class TestReactionBucketsData:
    def test_buckets_present_with_required_fields(self, configs):
        buckets = configs.get(ReactionBucketsConfig).buckets
        assert buckets
        for code, b in buckets.items():
            assert code == code.upper(), f"桶名须全大写(分类器按大写匹配):{code}"
            assert b.get("desc"), f"{code} 缺 desc(分类 prompt 要用)"
            assert b.get("phrases"), f"{code} 缺 phrases(垫话池不得空)"

    def test_phrases_no_stop_substring(self, configs):
        """垫话禁含停止词子串(防 TTS 回声自触发打断),兜底池同理。"""
        conf = configs.get(ReactionBucketsConfig)
        stop_norms = _stop_norms(configs)
        pools = [b.get("phrases", []) for b in conf.buckets.values()]
        pools.append(conf.fallback_fillers)
        for pool in pools:
            for phrase in pool:
                norm = normalize(phrase)
                for stop in stop_norms:
                    assert stop not in norm, f"垫话 {phrase!r} 含停止词 {stop!r}"

    def test_phrases_no_conclusion_words(self, configs):
        """垫话禁具体结论措辞(防错桶打脸)。

        审计(filler-risk-audit, 2026-08-03)沉淀: 赞同/确认类措辞打在
        ASK 话上替用户下定论。只禁"替人下结论"的词面,不禁承接/理解
        类措辞(如"我明白你的意思""我理解")。
        """
        forbidden = [
            "有道理",
            "说得对",
            "说得也是",
            "对，是这样",
            "确实，",
        ]
        conf = configs.get(ReactionBucketsConfig)
        pools: list[list[str]] = [b.get("phrases", []) for b in conf.buckets.values()]
        pools.append(conf.fallback_fillers)
        for pool in pools:
            for phrase in pool:
                for fw in forbidden:
                    assert fw not in phrase, (
                        f"垫话 {phrase!r} 含结论性词面 {fw!r}——"
                        f"错桶语境下会打脸,换中性承接措辞"
                    )

    def test_fallback_fillers_nonempty(self, configs):
        """分类失败/超时必回退,兜底池空了就没话可说。"""
        assert configs.get(ReactionBucketsConfig).fallback_fillers


class TestStopWordsData:
    def test_stop_words_nonempty(self, configs):
        assert configs.get(StopWordsConfig).words
