"""ASR 识别提示热词——HotwordProvider 实现(design §6.2)。

hotwords() = asr_hotwords 表 + 停止词表单向并入(单一来源仍是 stop_words.yml,
运行时并入让 ASR 把"停下"转写对,治同音误字)。去重保序。
人名不进本表——PersonRegistry 有独立注册来源,消费方另行运行时合并。
两表经 ConfigStore 读取(configs/hearing/{asr_hotwords,stop_words}.yml)。
"""
from __future__ import annotations

from ghoshell_moss.contracts.configs import ConfigStore

from framework.hearing.contracts.policy import HotwordProvider
from framework.hearing.policy.config import AsrHotwordsConfig, StopWordsConfig

__all__ = ["MergedHotwordProvider"]


class MergedHotwordProvider(HotwordProvider):
    """ASR 热词 + 停止词单向并入,去重保序。

    :param configs: ConfigStore(容器注入)。两表经 store.get(...) 读取,
        本类不碰绝对路径。
    """

    def __init__(self, configs: ConfigStore):
        self._configs = configs

    def hotwords(self) -> list[str]:
        hints = self._configs.get(AsrHotwordsConfig).words
        stops = self._configs.get(StopWordsConfig).words
        seen: set[str] = set()
        merged: list[str] = []
        for w in [*hints, *stops]:
            if w and w not in seen:
                seen.add(w)
                merged.append(w)
        return merged
