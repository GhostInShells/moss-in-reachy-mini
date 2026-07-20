"""句中应和策略——InterjectPolicy 的词池实现(design §6.3)。

decide(speaking_seconds, ghost_state) → 是否应和 + 渲染好的 say CTML。
节奏:本句有声 first_window 秒随机首触发,之后 repeat_window 秒随机重触发;
非聆听态不触发也不推进 due。词池与节奏参数经 ConfigStore 读取
(configs/hearing/interject_words.yml),缓存语义随 store。
"""
from __future__ import annotations

import random

from ghoshell_moss.contracts.configs import ConfigStore

from framework.mindflow.hearing_nucleus.policy.contracts import InterjectDecision, InterjectPolicy
from framework.mindflow.hearing_nucleus.policy.config import InterjectWordsConfig

__all__ = ["WordPoolInterjectPolicy"]

# 聆听态才应和:thinking/speaking/interrupted 时用户长说话不该被"嗯"打断节奏。
_LISTENING = "listening"


class WordPoolInterjectPolicy(InterjectPolicy):
    """从软情感词池随机抽超短应和词,按 first/repeat 窗定节奏。

    节奏状态(_next_due)只在单一决策线程上读写,无需锁。

    :param configs: ConfigStore(容器注入)。词池/节奏经
        store.get(InterjectWordsConfig) 读取,本类不碰绝对路径。
    """

    def __init__(self, configs: ConfigStore):
        self._configs = configs
        self._last_pick: str | None = None
        # 本轮已应和到哪个时长阈值:None=本轮还没首触发。
        self._next_due: float | None = None

    def _conf(self) -> InterjectWordsConfig:
        return self._configs.get(InterjectWordsConfig)

    def decide(self, *, speaking_seconds: float, ghost_state: str) -> InterjectDecision:
        if ghost_state != _LISTENING:
            # 非聆听态:不触发,也不推进 due(重置到未武装,下次进聆听重新起窗)。
            self._next_due = None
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
        word = self._pick_no_repeat(conf.words)
        emotions = conf.emotions or ["neutral"]
        emotion = random.choice(emotions)
        return f"<say voice:dict=\"{{'emotion': '{emotion}'}}\">{word}</say>"

    def _pick_no_repeat(self, pool: list) -> str:
        if not pool:
            return ""
        candidates = [x for x in pool if x != self._last_pick] or pool
        choice = random.choice(candidates)
        self._last_pick = choice
        return choice

    def _window(self, key: str, default: tuple) -> tuple:
        w = getattr(self._conf(), key, None)
        if isinstance(w, (list, tuple)) and len(w) == 2:
            return float(w[0]), float(w[1])
        return default

    @staticmethod
    def _roll(window: tuple) -> float:
        return random.uniform(window[0], window[1])
