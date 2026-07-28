"""句中应和策略——InterjectPolicy 的词池实现(design §6.3)。

decide(speaking_seconds) → 是否应和 + 渲染好的 say CTML。
节奏:本句有声 first_window 秒随机首触发,之后 repeat_window 秒随机重触发;
词池与节奏参数经 ConfigStore 读取(configs/hearing/interject_words.yml),
缓存语义随 store。deliberate 流走到这里时 ghost 必然在聆听态,无需额外守卫。
"""
from __future__ import annotations

import random

from ghoshell_moss.contracts.configs import ConfigStore

from framework.mindflow.hearing_nucleus.policy.contracts import InterjectDecision, InterjectPolicy
from framework.mindflow.hearing_nucleus.policy.config import InterjectWordsConfig

__all__ = ["WordPoolInterjectPolicy"]


class WordPoolInterjectPolicy(InterjectPolicy):
    """从软情感词池随机抽超短应和词,按 first/repeat 窗定节奏。

    节奏状态(_next_due)只在单一决策线程上读写,无需锁。

    :param configs: ConfigStore(容器注入)。词池/节奏经
        store.get(InterjectWordsConfig) 读取,本类不碰绝对路径。
    """

    def __init__(self, configs: ConfigStore):
        self._configs = configs
        self._last_word: str | None = None
        self._last_emoji: str | None = None
        # 本轮已应和到哪个时长阈值:None=本轮还没首触发。
        self._next_due: float | None = None

    def _conf(self) -> InterjectWordsConfig:
        return self._configs.get(InterjectWordsConfig)

    def decide(self, *, speaking_seconds: float) -> InterjectDecision:
        if not self._conf().enabled:
            return InterjectDecision(interject=False)

        if self._next_due is None:
            self._next_due = self._roll(self._window("first_window", (3.0, 5.0)))

        if speaking_seconds < self._next_due:
            return InterjectDecision(interject=False)

        # 到点:应和一声,并把 due 推到下一个重触发窗。
        self._next_due = speaking_seconds + self._roll(
            self._window("repeat_window", (6.0, 10.0))
        )
        return InterjectDecision(interject=True, logos=self._render())

    def reset(self) -> None:
        """话轮结束/作废时清节奏状态,下一轮从零起窗。"""
        self._next_due = None

    def _render(self) -> str:
        conf = self._conf()
        word = self._pick(conf.words, self._last_word)
        self._last_word = word
        emotions = conf.emotions or ["neutral"]
        emotion = random.choice(emotions)
        rates = conf.speech_rates or [0]
        rate = random.choice(rates)

        parts: list[str] = []
        emoji = self._pick(conf.emojis, self._last_emoji)
        if emoji:
            self._last_emoji = emoji
            parts.append(f'<apps.bodies_reachy_mini:emotion emoji="{emoji}"/>')
        parts.append(
            f"<say voice:dict=\"{{'emotion': '{emotion}', 'speech_rate': {rate}}}\">{word}</say>"
        )
        return "".join(parts)

    def _pick(self, pool: list, last: str | None) -> str:
        """从池中随机抽一项,相邻不重复。"""
        if not pool:
            return ""
        candidates = [x for x in pool if x != last] or pool
        return random.choice(candidates)

    def _window(self, key: str, default: tuple) -> tuple:
        w = getattr(self._conf(), key, None)
        if isinstance(w, (list, tuple)) and len(w) == 2:
            return float(w[0]), float(w[1])
        return default

    @staticmethod
    def _roll(window: tuple) -> float:
        return random.uniform(window[0], window[1])
