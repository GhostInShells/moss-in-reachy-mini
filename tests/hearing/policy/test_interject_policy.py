"""WordPoolInterjectPolicy 行为——节奏窗、渲染形状、防连抽。

真链路:真 ConfigStore 读实盘 interject_words.yml。
"""
from __future__ import annotations

from framework.mindflow.hearing_nucleus.policy import InterjectWordsConfig, WordPoolInterjectPolicy


class TestPacing:
    def test_silence_before_first_window_stays_quiet(self, configs):
        """首窗下限 3.0s:0.5s 时必不应和(安静里不应和由时长天然保证)。"""
        policy = WordPoolInterjectPolicy(configs)
        d = policy.decide(speaking_seconds=0.5)
        assert d.interject is False

    def test_fires_past_first_window_then_backs_off(self, configs):
        """越过首窗上限必触发一次;紧接着的同刻再问不得连发(due 已推到重触发窗)。"""
        configs.get(InterjectWordsConfig).enabled = True
        policy = WordPoolInterjectPolicy(configs)
        first = policy.decide(speaking_seconds=99.0)
        assert first.interject is True
        again = policy.decide(speaking_seconds=99.0)
        assert again.interject is False

    def test_reset_clears_pacing(self, configs):
        policy = WordPoolInterjectPolicy(configs)
        policy.decide(speaking_seconds=99.0)
        policy.reset()
        # reset 后从零起窗:极小时长不触发。
        assert policy.decide(speaking_seconds=0.1).interject is False


class TestRenderShape:
    def test_logos_wraps_pool_word_with_emotion(self, configs):
        configs.get(InterjectWordsConfig).enabled = True
        policy = WordPoolInterjectPolicy(configs)
        conf = configs.get(InterjectWordsConfig)
        d = policy.decide(speaking_seconds=99.0)
        # 语音部分仍在
        assert "<say voice:dict=" in d.logos
        assert d.logos.endswith("</say>")
        word = d.logos.split("<say", 1)[1].split(">", 1)[1].rsplit("</say>", 1)[0]
        assert word in conf.words
        assert any(f"'{emo}'" in d.logos for emo in conf.emotions)
        # 动作部分:有 emoji 池时前置 emotion 标签
        if conf.emojis:
            assert d.logos.startswith('<apps.bodies_reachy_mini:emotion emoji="')

    def test_no_consecutive_repeat(self, configs):
        """防连抽:相邻两次抽到的应和词/表情均不重复(池 >1 时)。"""
        policy = WordPoolInterjectPolicy(configs)
        conf = configs.get(InterjectWordsConfig)
        picks = []
        for _ in range(200):
            logos = policy._render()
            word = logos.split("<say", 1)[1].split(">", 1)[1].rsplit("</say>", 1)[0]
            picks.append(word)
        if len(conf.words) >= 2:
            assert all(a != b for a, b in zip(picks, picks[1:]))
