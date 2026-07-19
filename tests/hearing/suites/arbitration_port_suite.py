"""ArbitrationPort 契约套件——发言权端口实现必须满足的不变式。

adapter(阶段5)的行为等价性靠四个打断场景真机复测把关(migration-plan §3);
本套件只钉接口层承诺:全生命周期调用序对任何实现都必须安全可达。
"""
from __future__ import annotations

import pytest

from framework.hearing.contracts.arbitration import ArbitrationPort
from framework.hearing.contracts.utterance import UtteranceTopic


def _final(utterance_id: str, text: str) -> UtteranceTopic:
    return UtteranceTopic(utterance_id=utterance_id, kind="final", text=text, channel="primary")


class ArbitrationPortContractSuite:
    """子类实现 make_port() 即挂上全部用例。"""

    def make_port(self) -> ArbitrationPort:
        raise NotImplementedError

    # —— 不变式 ——

    @pytest.mark.asyncio
    async def test_normal_turn_lifecycle(self):
        """开口 → 说完移交:最普通的一轮必须走通。"""
        port = self.make_port()
        await port.user_turn_opened("u1")
        await port.user_turn_closed(_final("u1", "今天天气怎么样"), opening_logos="嗯,")

    @pytest.mark.asyncio
    async def test_abandoned_turn_lifecycle(self):
        """假开口 → 归还:abandoned 首版允许空操作,但调用必须安全。"""
        port = self.make_port()
        await port.user_turn_opened("u2")
        await port.user_turn_abandoned("u2", "no_text")

    @pytest.mark.asyncio
    async def test_interject_during_open_turn(self):
        """用户话轮期间应和:不夺权通道在 open 状态下必须可用。"""
        port = self.make_port()
        await port.user_turn_opened("u3")
        await port.interject("嗯。")
        await port.user_turn_closed(_final("u3", "所以我觉得可以"), opening_logos="好,")

    @pytest.mark.asyncio
    async def test_meta_command_is_turn_independent(self):
        """元指令不走话轮:任何局面下(含无话轮)都必须可发。"""
        port = self.make_port()
        await port.meta_command("stop")
        await port.user_turn_opened("u4")
        await port.meta_command("stop")

    @pytest.mark.asyncio
    async def test_closed_turn_carries_ambient_context(self):
        """ambient side-buffer 随轮合并:带 context 的移交必须可达。"""
        port = self.make_port()
        await port.user_turn_opened("u5")
        ambient = UtteranceTopic(
            utterance_id="a1", kind="final", text="(旁听)", channel="ambient",
        )
        await port.user_turn_closed(
            _final("u5", "帮我记一下"), opening_logos="好的,", context=[ambient],
        )
