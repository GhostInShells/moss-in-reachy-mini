"""二维反应分类器契约——一次调用吐双标签(type, emotion)。

换模型只换本层实现,ReactionPolicy.render 签名不变。
"""
from __future__ import annotations

from abc import ABC, abstractmethod

__all__ = ["TwoDimReactionClassifier"]


class TwoDimReactionClassifier(ABC):
    """text → (type_code, emotion_code)。一次模型调用,两个标签。"""

    @abstractmethod
    async def classify_2d(
        self, text: str, type_buckets: dict, emotion_buckets: dict
    ) -> tuple[str | None, str | None]:
        """把用户话分到 type 和 emotion 维度各一个 CODE。

        :param type_buckets: 类型维桶定义 {CODE: {desc, egs}}
        :param emotion_buckets: 情绪维桶定义 {CODE: {desc, egs}}
        :return: (type_code, emotion_code);超时/出错/未命中返回 (None, None)。
        """
