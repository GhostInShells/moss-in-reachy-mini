"""反应分类器契约——policy 内部可替换点(design/reaction-policy.md §6.1)。

只把用户话分到一个桶 CODE,**永不生成文本**——这是方案A 对生成式(方案B)的
根本安全优势(判错顶多语气略偏,不会蹦出被大模型打脸的具体结论),换实现
不得破坏。二维桶未定稿:改成吐 (类型,情绪) 双标签也只换本层实现,
ReactionPolicy.render 签名不变。
"""
from __future__ import annotations

from abc import ABC, abstractmethod

__all__ = ["ReactionClassifier"]


class ReactionClassifier(ABC):
    """text → 桶 CODE(命中桶名之一;失败/未命中返回 None)。"""

    @abstractmethod
    async def classify(self, text: str, buckets: dict) -> str | None:
        """把用户话分到 ``buckets`` 的一个 CODE。

        :param buckets: 当前桶定义(由上层经 ConfigStore 从 buckets.yml 读取后传入),
            每桶含 desc/egs。理解型后端(如 Qwen)据 desc/egs 构建判别 prompt;
            匹配型后端(如 Stella)只消费键集合作候选集过滤,desc/egs 不参与匹配。
            两者都须满足:桶改了分类目标随之改,不缓存过期的桶集,
            且返回值必是 buckets 的键之一。
        :return: 命中的桶 CODE(buckets 的键之一);超时/出错/未命中返回 None,
            由上层回退中性模板。
        """
