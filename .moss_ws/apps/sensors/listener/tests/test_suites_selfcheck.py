"""TurnPolicy 契约套件自检——最小参考实现 + 真 S0 实现过套件。

2026-07-20 hearing-app-migration 步骤4 从 tests/hearing/test_suites_selfcheck.py 拆出。
TurnPolicy 契约随 recognize 迁入 listener app contracts/asr.py,
套件随之迁入 listener app tests/suites/。
"""
from __future__ import annotations

from contracts.asr import TurnDecision, TurnPolicy
from recognize.turn_policy import SilenceThresholdPolicy
from suites.turn_policy_suite import TurnPolicyContractSuite


# —— TurnPolicy:最小静音阈值参考(即 S0 的骨架形态)——

class _MinimalSilencePolicy(TurnPolicy):
    def __init__(self, silence_threshold: float = 1.0):
        self._threshold = silence_threshold
        self._held: list[str] = []

    async def on_segment(self, text: str, ts: float) -> TurnDecision:
        self._held.append(text)
        return TurnDecision(complete=False)

    async def on_silence(self, seconds: float) -> TurnDecision:
        if self._held and seconds >= self._threshold:
            text = "".join(self._held)
            self._held.clear()
            return TurnDecision(complete=True, text=text)
        return TurnDecision(complete=False)

    def reset(self) -> None:
        self._held.clear()


class TestTurnPolicySuiteSelfCheck(TurnPolicyContractSuite):
    def make_policy(self) -> TurnPolicy:
        return _MinimalSilencePolicy()


# -- 真 S0 实现过契约套件(非替身,是产品代码) --

class TestSilenceThresholdPolicy(TurnPolicyContractSuite):
    """S0 判停策略通过契约套件——证明基线实现满足全部不变式。"""

    def make_policy(self) -> TurnPolicy:
        return SilenceThresholdPolicy(silence_threshold=0.1)

    def long_silence_seconds(self) -> float:
        return 0.2  # 加速测试
