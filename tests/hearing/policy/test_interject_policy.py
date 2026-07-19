"""WordPoolInterjectPolicy 行为——节奏窗、非聆听态不触发、渲染形状、防连抽。

真链路:真 ConfigStore 读实盘 interject_words.yml。
"""
from __future__ import annotations

from framework.hearing.policy.config import InterjectWordsConfig
from framework.hearing.policy.interject.policy import WordPoolInterjectPolicy


class TestNonListeningState:
    def test_never_interjects_off_listening(self, configs):
        policy = WordPoolInterjectPolicy(configs)
        for state in ("thinking", "speaking", "interrupted", "idle"):
            d = policy.decide(speaking_seconds=999.0, ghost_state=state)
            assert d.interject is False
            assert d.logos == ""

    def test_leaving_listening_rearms_window(self, configs):
        """离开聆听态清 due:下次进聆听重新起首窗,不会一进来就爆发一串。"""
        policy = WordPoolInterjectPolicy(configs)
        policy.decide(speaking_seconds=100.0, ghost_state="listening")  # 起首窗
        policy.decide(speaking_seconds=100.0, ghost_state="thinking")   # 清 due
        # 刚回聆听、时长很小:不应立即触发(说明 due 已重置到新首窗)。
        d = policy.decide(speaking_seconds=0.1, ghost_state="listening")
        assert d.interject is False


class TestPacing:
    def test_silence_before_first_window_stays_quiet(self, configs):
        """首窗下限 3.0s:0.5s 时必不应和(安静里不应和由时长天然保证)。"""
        policy = WordPoolInterjectPolicy(configs)
        d = policy.decide(speaking_seconds=0.5, ghost_state="listening")
        assert d.interject is False

    def test_fires_past_first_window_then_backs_off(self, configs):
        """越过首窗上限必触发一次;紧接着的同刻再问不得连发(due 已推到重触发窗)。"""
        policy = WordPoolInterjectPolicy(configs)
        first = policy.decide(speaking_seconds=99.0, ghost_state="listening")
        assert first.interject is True
        again = policy.decide(speaking_seconds=99.0, ghost_state="listening")
        assert again.interject is False

    def test_reset_clears_pacing(self, configs):
        policy = WordPoolInterjectPolicy(configs)
        policy.decide(speaking_seconds=99.0, ghost_state="listening")
        policy.reset()
        # reset 后从零起窗:极小时长不触发。
        assert policy.decide(speaking_seconds=0.1, ghost_state="listening").interject is False


class TestRenderShape:
    def test_logos_wraps_pool_word_with_emotion(self, configs):
        policy = WordPoolInterjectPolicy(configs)
        conf = configs.get(InterjectWordsConfig)
        d = policy.decide(speaking_seconds=99.0, ghost_state="listening")
        assert d.logos.startswith("<say voice:dict=")
        assert d.logos.endswith("</say>")
        word = d.logos.split(">", 1)[1].rsplit("</say>", 1)[0]
        assert word in conf.words
        assert any(f"'{emo}'" in d.logos for emo in conf.emotions)

    def test_no_consecutive_repeat(self, configs):
        """防连抽:相邻两次抽到的应和词不重复(词池 >1 时)。"""
        policy = WordPoolInterjectPolicy(configs)
        if len(configs.get(InterjectWordsConfig).words) < 2:
            return
        picks = []
        for _ in range(200):
            logos = policy._render()
            picks.append(logos.split(">", 1)[1].rsplit("</say>", 1)[0])
        assert all(a != b for a, b in zip(picks, picks[1:]))
