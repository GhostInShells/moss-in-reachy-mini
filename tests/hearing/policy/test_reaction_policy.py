"""BucketReactionPolicy 行为——桶命中渲染、pin 前置、无机体 mode、分类失败回退。

分类器用 stub(不依赖 Ollama);桶数据走真 ConfigStore 读实盘 reaction_buckets.yml。
分类器只选桶、永不生成文本——本测锁死这条安全性质(方案A 对生成式的根本优势)。
"""
from __future__ import annotations

import pytest

from framework.mindflow.hearing_nucleus.policy import ReactionBucketsConfig, BucketReactionPolicy
from framework.mindflow.hearing_nucleus.policy.reaction.classifier import ReactionClassifier
from tests.hearing.helpers import FakeCache

_ONLINE_CACHE = FakeCache({"apps/bodies/reachy_mini/online": "1"})
_OFFLINE_CACHE = FakeCache({})


class _StubClassifier(ReactionClassifier):
    """固定返回给定桶 CODE(或 None 模拟未命中/超时)。"""

    def __init__(self, code: str | None):
        self._code = code

    async def classify(self, text: str, buckets: dict) -> str | None:
        return self._code


def _a_bucket(configs) -> str:
    return next(iter(configs.get(ReactionBucketsConfig).buckets))


class TestBucketHit:
    @pytest.mark.asyncio
    async def test_render_emits_phrase_from_bucket(self, configs):
        code = _a_bucket(configs)
        bucket = configs.get(ReactionBucketsConfig).buckets[code]
        policy = BucketReactionPolicy(_StubClassifier(code), configs, cache=_ONLINE_CACHE)
        out = await policy.render("随便一句")
        assert any(p in out for p in bucket["phrases"])

    @pytest.mark.asyncio
    async def test_speaker_pins_before_emotion(self, configs):
        code = _a_bucket(configs)
        policy = BucketReactionPolicy(_StubClassifier(code), configs, cache=_ONLINE_CACHE)
        out = await policy.render("帮我", speaker="小王")
        assert out.startswith('<identity:pin name="小王"/>')

    @pytest.mark.asyncio
    async def test_blank_speaker_no_pin(self, configs):
        code = _a_bucket(configs)
        policy = BucketReactionPolicy(_StubClassifier(code), configs, cache=_ONLINE_CACHE)
        out = await policy.render("帮我", speaker="   ")
        assert "identity:pin" not in out


class TestNoBodyMode:
    @pytest.mark.asyncio
    async def test_offline_cache_omits_emotion_tag(self, configs):
        """无机体 mode(cache 无在线 key):只发垫话文本,不发 emotion 标签——
        避免未知通道命令在 ghost 执行通路上打断反射发声。"""
        code = _a_bucket(configs)
        policy = BucketReactionPolicy(_StubClassifier(code), configs, cache=_OFFLINE_CACHE)
        out = await policy.render("帮我", speaker="小王")
        assert "emotion" not in out
        # pin 仍前置(pin 通道独立于 emotion 通道)。
        assert out.startswith('<identity:pin name="小王"/>')


class TestFallback:
    @pytest.mark.asyncio
    async def test_none_code_falls_back_to_filler(self, configs):
        """分类未命中/超时(None)→ 中性兜底池,绝不空手。"""
        fillers = configs.get(ReactionBucketsConfig).fallback_fillers
        policy = BucketReactionPolicy(_StubClassifier(None), configs, cache=_ONLINE_CACHE)
        out = await policy.render("语义模糊的一句")
        assert any(f in out for f in fillers)

    @pytest.mark.asyncio
    async def test_unknown_code_falls_back(self, configs):
        """分类器吐了个不在桶表里的 CODE → 同样回退,不炸。"""
        policy = BucketReactionPolicy(_StubClassifier("NOSUCHBUCKET"), configs, cache=_ONLINE_CACHE)
        fillers = configs.get(ReactionBucketsConfig).fallback_fillers
        out = await policy.render("x")
        assert any(f in out for f in fillers)
