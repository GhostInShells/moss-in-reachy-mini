"""StellaClassifier 匹配逻辑——候选集过滤、max-pooling、阈值回退。

不加载真模型:注入假 encode + 手造归一化向量,只测 _match 的判定逻辑。
真模型链路(下载/编码/延迟)走 filler_bucket_eval --backend stella 冒烟。
"""
from __future__ import annotations

import numpy as np
import pytest

from framework.mindflow.hearing_nucleus.policy.reaction.stella import StellaClassifier


class _FakeModel:
    """text → 预置单位向量;未知 text 给零向量(与谁都不像)。"""

    def __init__(self, mapping: dict[str, list[float]]):
        self._mapping = mapping

    def encode(self, texts, normalize_embeddings=True):
        dim = len(next(iter(self._mapping.values())))
        return np.array([self._mapping.get(t, [0.0] * dim) for t in texts])


def _stella(configs, entries: list[tuple[str, str]], mapping, threshold=0.5):
    clf = StellaClassifier(configs, entries=entries, threshold=threshold)
    model = _FakeModel(mapping)
    clf._model = model
    clf._entry_texts = [t for t, _ in entries]
    clf._entry_codes = [c for _, c in entries]
    clf._entry_vecs = model.encode(clf._entry_texts)
    return clf


class TestMatch:
    @pytest.mark.asyncio
    async def test_max_pooling_picks_best_bucket(self, configs):
        clf = _stella(
            configs,
            entries=[("开心", "POS"), ("难过", "NEG")],
            mapping={"开心": [1.0, 0.0], "难过": [0.0, 1.0], "超开心": [0.9, 0.1]},
        )
        got = await clf.classify("超开心", {"POS": {}, "NEG": {}})
        assert got == "POS"

    @pytest.mark.asyncio
    async def test_below_threshold_returns_none(self, configs):
        clf = _stella(
            configs,
            entries=[("开心", "POS")],
            mapping={"开心": [1.0, 0.0], "无关": [0.2, 0.9]},
            threshold=0.5,
        )
        got = await clf.classify("无关", {"POS": {}})
        assert got is None

    @pytest.mark.asyncio
    async def test_codes_outside_buckets_are_filtered(self, configs):
        """CSV 里过期的 code 即使离得最近也不参与竞争——返回值必是 buckets 键之一。"""
        clf = _stella(
            configs,
            entries=[("旧桶句", "OLDCODE"), ("开心", "POS")],
            mapping={"旧桶句": [1.0, 0.0], "开心": [0.6, 0.8], "测试句": [1.0, 0.0]},
        )
        got = await clf.classify("测试句", {"POS": {}, "NEG": {}})
        assert got == "POS"

    @pytest.mark.asyncio
    async def test_empty_buckets_returns_none(self, configs):
        clf = _stella(
            configs,
            entries=[("开心", "POS")],
            mapping={"开心": [1.0, 0.0]},
        )
        assert await clf.classify("开心", {}) is None
