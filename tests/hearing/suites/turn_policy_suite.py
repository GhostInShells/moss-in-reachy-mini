"""TurnPolicy 契约套件——任何判停策略(S0/S1/S2)必须满足的不变式。"""
from __future__ import annotations

import pytest

from framework.hearing.contracts.asr import TurnPolicy


class TurnPolicyContractSuite:
    """子类实现 make_policy() 即挂上全部用例。"""

    def make_policy(self) -> TurnPolicy:
        raise NotImplementedError

    def long_silence_seconds(self) -> float:
        """必然触发放行/兜底的静音时长,实现可按自身参数调小以加速。"""
        return 60.0

    async def _drain(self, policy: TurnPolicy, text: str, ts: float = 0.0) -> str:
        """喂一个 segment 并推进到放行,返回整轮文本。"""
        decision = await policy.on_segment(text, ts)
        if decision.complete:
            return decision.text
        decision = await policy.on_silence(self.long_silence_seconds())
        assert decision.complete, "防丢失兜底失效:持有 segment 且长静音仍未放行"
        return decision.text

    # —— 不变式 ——

    @pytest.mark.asyncio
    async def test_incomplete_decision_carries_no_text(self):
        """判"未完"时 text 必须为空串(文本被持住,不外泄半成品)。"""
        policy = self.make_policy()
        decision = await policy.on_segment("我想要那个", 0.0)
        if not decision.complete:
            assert decision.text == ""

    @pytest.mark.asyncio
    async def test_no_text_is_ever_lost(self):
        """防丢失不变式(2026-07-17 故障):已收 segment 的文本必须出现在放行文本中。"""
        policy = self.make_policy()
        released = await self._drain(policy, "你好")
        assert "你好" in released

    @pytest.mark.asyncio
    async def test_segments_join_in_order(self):
        """多 segment 拼装:放行文本按输入顺序包含所有 segment(volc 强切无害化)。"""
        policy = self.make_policy()
        first = await policy.on_segment("今天天气", 0.0)
        if first.complete:
            # 该策略立即放行首段,则两段各自成轮,分别不丢文本即可。
            assert "今天天气" in first.text
            released = await self._drain(policy, "怎么样", 1.0)
            assert "怎么样" in released
            return
        released = await self._drain(policy, "怎么样", 1.0)
        assert "今天天气" in released and "怎么样" in released
        assert released.index("今天天气") < released.index("怎么样")

    @pytest.mark.asyncio
    async def test_silence_without_segments_releases_nothing(self):
        """没收到任何 segment 时,静音不得无中生有放行文本。"""
        policy = self.make_policy()
        decision = await policy.on_silence(self.long_silence_seconds())
        assert decision.text == ""

    @pytest.mark.asyncio
    async def test_reset_discards_held_segments(self):
        """reset 后旧 segment 不得复活。"""
        policy = self.make_policy()
        decision = await policy.on_segment("残句", 0.0)
        if decision.complete:
            pytest.skip("该策略立即放行,无持住状态可测")
        policy.reset()
        decision = await policy.on_silence(self.long_silence_seconds())
        assert "残句" not in decision.text
