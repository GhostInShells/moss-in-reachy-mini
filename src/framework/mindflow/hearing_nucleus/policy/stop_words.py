"""硬停口令匹配——StopWordMatcher 的归一化子串实现(design §6.2)。

耳核在 partial 流上调 match(text);命中即 port.meta_command 硬停 ghost。
首版沿用归一化子串匹配(零延迟、真机验证过):去标点空白后子串 in。
匹配方式长期未定稿——以真机误停率/停不下来率/延迟为最终裁决。
词表经 ConfigStore 读取(configs/hearing/stop_words.yml)。
"""
from __future__ import annotations

import re

from ghoshell_moss.contracts.configs import ConfigStore

from framework.mindflow.hearing_nucleus.policy.contracts import StopWordMatcher
from framework.mindflow.hearing_nucleus.policy.config import StopWordsConfig

__all__ = ["SubstringStopWordMatcher", "normalize"]

# 归一化:去掉所有非字母数字(含中英文标点、空白、下划线),统一大小写。
_STRIP_RE = re.compile(r"[\W_]+", re.UNICODE)


def normalize(text: str) -> str:
    """去标点空白 + 转小写,供停止词/热词共用的归一化。"""
    return _STRIP_RE.sub("", text or "").lower()


class SubstringStopWordMatcher(StopWordMatcher):
    """归一化后任一停止词是文本子串即命中。

    :param configs: ConfigStore(容器注入)。词表经
        store.get(StopWordsConfig) 读取,本类不碰绝对路径。
    """

    def __init__(self, configs: ConfigStore):
        self._configs = configs

    def match(self, text: str) -> bool:
        norm = normalize(text)
        if not norm:
            return False
        words = self._configs.get(StopWordsConfig).words
        return any(normalize(w) in norm for w in words if w)
