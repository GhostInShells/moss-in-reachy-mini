"""ArbitrationAdapter 测试——契约合规 + Impulse 形状 + 发言权状态机 + peek 排序。

ArbitrationAdapter 是 ArbitrationPort 的 wheel 实现,所有四处 wheel 内部依赖写法
集中于此一个文件。测试验证行为与旧 FillerAudioNucleus + FastCommandNucleus 等价。
"""
from __future__ import annotations

import pytest

from ghoshell_moss.core.blueprint.mindflow import Impulse, Priority

from framework.mindflow.hearing_nucleus import ArbitrationPort
from framework.topics.hearing import HearingTopic
from framework.mindflow.hearing_nucleus.arbitration_adapter import (
    ArbitrationAdapter,
    IntentSlot,
    _FAST_COMMANDS,
)

from tests.hearing.helpers import FakeCache
from tests.hearing.suites.arbitration_port_suite import ArbitrationPortContractSuite

_ONLINE_CACHE = FakeCache({"apps/bodies/reachy_mini/online": "1"})
_OFFLINE_CACHE = FakeCache({})

# =====================================================================
# Contract suite
# =====================================================================


class TestArbitrationAdapterContract(ArbitrationPortContractSuite):
    def make_port(self) -> ArbitrationPort:
        return ArbitrationAdapter(cache=_ONLINE_CACHE)


# =====================================================================
# Impulse shape — 每个 port 方法产生的 Impulse 字段
# =====================================================================


class TestImpulseShape:
    """验证每个 port 方法产生的 Impulse 字段与旧核等价。"""

    @pytest.mark.asyncio
    async def test_user_turn_opened_impulse(self):
        """user_turn_opened → incomplete(WARNING, interrupt=True, strength=200) 做 barge-in。"""
        recorded: list[Impulse] = []
        adapter = ArbitrationAdapter(cache=_ONLINE_CACHE)
        adapter.set_notify(recorded.append)

        await adapter.user_turn_opened("u1")
        assert len(recorded) == 1

        imp = recorded[0]
        assert imp.id == "u1"
        assert imp.source == "hearing_nucleus"
        assert imp.priority == Priority.WARNING
        assert imp.complete is False
        assert imp.interrupt is True
        assert imp.strength == 200

    @pytest.mark.asyncio
    async def test_user_turn_closed_impulse(self):
        """user_turn_closed → complete, logos=opening_logos, messages 含文本。"""
        recorded: list[Impulse] = []
        adapter = ArbitrationAdapter(cache=_ONLINE_CACHE)
        adapter.set_notify(recorded.append)

        topic = HearingTopic(
            utterance_id="u1", kind="final", text="今天天气不错",
            source="primary", speaker_name="leo",
        )
        await adapter.user_turn_closed(topic, opening_logos="嗯,")

        assert len(recorded) == 1
        imp = recorded[0]
        assert imp.id == "u1"
        assert imp.complete is True
        assert imp.logos == '嗯,'
        assert len(imp.messages) >= 1
        # Message uses .contents (plural)
        msg_text = str(imp.messages[0].contents[0]) if imp.messages[0].contents else ""
        assert "今天天气不错" in msg_text

    @pytest.mark.asyncio
    async def test_user_turn_closed_bc_used_id_rename(self):
        """bc_used_id 撞名时 id 改名为 {id}::final。"""
        recorded: list[Impulse] = []
        adapter = ArbitrationAdapter(cache=_ONLINE_CACHE)
        adapter.set_notify(recorded.append)

        # Simulate: pop a bc impulse to set _bc_used_id
        await adapter.user_turn_opened("u1")
        recorded.clear()
        await adapter.interject("嗯。")
        bc_imp = adapter.peek()
        assert bc_imp is not None
        adapter.pop_impulse(bc_imp)  # sets _bc_used_id = "u1"

        topic = HearingTopic(
            utterance_id="u1", kind="final", text="你好", source="primary",
        )
        await adapter.user_turn_closed(topic, opening_logos="")

        imp = adapter.peek()
        assert imp is not None
        assert imp.id == "u1::final"
        assert imp.trace_id == "u1"

    @pytest.mark.asyncio
    async def test_meta_command_stop_impulse(self):
        """meta_command("stop") → FATAL, interrupt, logos 非空。"""
        recorded: list[Impulse] = []
        adapter = ArbitrationAdapter(cache=_ONLINE_CACHE)
        adapter.set_notify(recorded.append)

        await adapter.meta_command("stop")
        assert len(recorded) == 1
        imp = recorded[0]
        assert imp.priority == Priority.FATAL
        assert imp.complete is True
        assert imp.interrupt is True
        assert imp.logos  # non-empty logos prevents wait_ready deadlock
        assert imp.logos in _FAST_COMMANDS["stop"]["logos"]
        # ImpulsePrimitive.interrupt sets thinking_effort='none' + FATAL priority
        assert imp.thinking_effort == "none"

    @pytest.mark.asyncio
    async def test_meta_command_cool_down(self):
        """meta_command 冷静期:仲裁胜利后 0.5s 内重复 stop 被守卫拦截。"""
        recorded: list[Impulse] = []
        adapter = ArbitrationAdapter(cache=_ONLINE_CACHE)
        adapter.set_notify(recorded.append)

        await adapter.meta_command("stop")
        assert len(recorded) == 1
        # 模拟仲裁胜利 → 冷静期生效
        adapter.pop_impulse(recorded[0])
        # 立刻再发——冷静期内不应产生第二个 impulse
        await adapter.meta_command("stop")
        assert len(recorded) == 1

    @pytest.mark.asyncio
    async def test_interject_impulse(self):
        """interject → complete, strength=1, command_only, 借 held_incomplete_id。"""
        recorded: list[Impulse] = []
        adapter = ArbitrationAdapter(cache=_ONLINE_CACHE)
        adapter.set_notify(recorded.append)

        await adapter.user_turn_opened("u1")
        recorded.clear()
        await adapter.interject("嗯。")

        assert len(recorded) == 1
        imp = recorded[0]
        assert imp.id == "u1"  # borrows held_incomplete_id
        assert imp.complete is True
        assert imp.interrupt is False
        assert imp.strength == 1
        # ImpulsePrimitive.command_only sets thinking_effort='none' + logos
        assert imp.thinking_effort == "none"
        assert imp.logos == "嗯。"

    @pytest.mark.asyncio
    async def test_interject_requires_held_incomplete_id(self):
        """没有 open turn 时 interject 不产生 impulse。"""
        recorded: list[Impulse] = []
        adapter = ArbitrationAdapter(cache=_ONLINE_CACHE)
        adapter.set_notify(recorded.append)

        await adapter.interject("嗯。")
        assert len(recorded) == 0


# =====================================================================
# 发言权状态机
# =====================================================================


class TestFloorStateMachine:
    """pop/suppress 后 floor 状态变量正确转换。"""

    @pytest.mark.asyncio
    async def test_pop_bc_sets_bc_used_id(self):
        """pop bc impulse(非 stale) → 记 _bc_used_id, 清 _bc_impulse。"""
        adapter = ArbitrationAdapter(cache=_ONLINE_CACHE)
        await adapter.user_turn_opened("u1")
        await adapter.interject("嗯。")

        bc = adapter.peek()  # bc impulse (bc > utterance in peek order)
        assert bc is not None
        assert bc.strength == 1  # bc impulse has strength=1

        adapter.pop_impulse(bc)
        # _bc_impulse 被清, _bc_used_id 被设置
        # utterance impulse 还在 (incomplete)
        utt = adapter.peek()
        assert utt is not None
        assert utt.id == "u1"
        assert utt.complete is False

    @pytest.mark.asyncio
    async def test_pop_complete_clears_all_state(self):
        """pop complete utterance → 清全部状态。"""
        adapter = ArbitrationAdapter(cache=_ONLINE_CACHE)
        await adapter.user_turn_opened("u1")

        topic = HearingTopic(
            utterance_id="u1", kind="final", text="你好", source="primary",
        )
        await adapter.user_turn_closed(topic, opening_logos="")
        imp = adapter.peek()
        assert imp is not None
        assert imp.complete is True

        adapter.pop_impulse(imp)
        assert adapter.peek() is None

    @pytest.mark.asyncio
    async def test_suppress_bc_preserves_utterance(self):
        """suppress bc → 只清 _bc_impulse, 不动 utterance slot。"""
        recorded: list[Impulse] = []
        adapter = ArbitrationAdapter(cache=_ONLINE_CACHE)
        adapter.set_notify(recorded.append)

        await adapter.user_turn_opened("u1")
        recorded.clear()
        await adapter.interject("嗯。")

        bc = adapter.peek()
        assert bc is not None
        adapter.suppress(bc)

        # bc 被清, utterance 仍在
        utt = adapter.peek()
        assert utt is not None
        assert utt.id == "u1"

    @pytest.mark.asyncio
    async def test_suppress_by_kind_interject(self):
        """suppress_by_kind(IntentSlot.INTERJECT) → 清 bc slot。"""
        adapter = ArbitrationAdapter(cache=_ONLINE_CACHE)
        await adapter.user_turn_opened("u1")
        await adapter.interject("嗯。")

        bc = adapter.peek()
        assert bc is not None
        assert bc.strength == 1

        adapter.suppress_by_kind(IntentSlot.INTERJECT)
        # bc should be cleared, utterance remains
        utt = adapter.peek()
        assert utt is not None
        assert utt.complete is False

    @pytest.mark.asyncio
    async def test_clear_resets_everything(self):
        """clear → 全部状态归零,无 impulse 可 peek。"""
        adapter = ArbitrationAdapter(cache=_ONLINE_CACHE)
        await adapter.user_turn_opened("u1")
        await adapter.interject("嗯。")
        await adapter.meta_command("stop")

        adapter.clear()
        assert adapter.peek() is None

        # after clear, interject without open turn = no-op
        recorded: list[Impulse] = []
        adapter.set_notify(recorded.append)
        await adapter.interject("嗯。")
        assert len(recorded) == 0


# =====================================================================
# Multi-intent peek 排序
# =====================================================================


class TestPeekOrdering:
    """peek 序: meta > interject(bc) > utterance。"""

    @pytest.mark.asyncio
    async def test_meta_before_bc_before_utterance(self):
        """同时有 meta + bc + utterance 时,peek 返回 meta 优先。

        meta impulse 为 complete=True,pop 时会走 complete 路径清 bc slot;
        因此只验证 peek 序(不 pop 验证),然后逐层清。
        """
        adapter = ArbitrationAdapter(cache=_ONLINE_CACHE)
        await adapter.user_turn_opened("u1")
        await adapter.interject("嗯。")
        await adapter.meta_command("stop")

        # 第一 peek → meta
        imp1 = adapter.peek()
        assert imp1 is not None
        assert imp1.priority == Priority.FATAL
        # 用 suppress_by_kind 清 meta slot 而非 pop(避免 complete pop 清满)
        adapter.suppress_by_kind(IntentSlot.META)

        # 第二 peek → bc
        imp2 = adapter.peek()
        assert imp2 is not None
        assert imp2.strength == 1
        adapter.suppress_by_kind(IntentSlot.INTERJECT)

        # 第三 peek → utterance
        imp3 = adapter.peek()
        assert imp3 is not None
        assert imp3.id == "u1"

    @pytest.mark.asyncio
    async def test_bc_before_utterance(self):
        """bc 在 utterance 之前。"""
        adapter = ArbitrationAdapter(cache=_ONLINE_CACHE)
        await adapter.user_turn_opened("u1")
        await adapter.interject("嗯。")

        imp = adapter.peek()
        assert imp is not None
        assert imp.strength == 1  # bc impulse

    @pytest.mark.asyncio
    async def test_stale_impulse_filtered(self):
        """no_stale=True 时过期 impulse 被过滤。"""
        adapter = ArbitrationAdapter(stale_seconds=0.001, cache=_ONLINE_CACHE)
        await adapter.user_turn_opened("u1")

        import asyncio
        await asyncio.sleep(0.01)

        # impulse 已过期
        assert adapter.peek(no_stale=True) is None

    @pytest.mark.asyncio
    async def test_no_stale_false_returns_stale(self):
        """no_stale=False 时过期 impulse 仍然返回。"""
        adapter = ArbitrationAdapter(stale_seconds=0.001, cache=_ONLINE_CACHE)
        await adapter.user_turn_opened("u1")

        import asyncio
        await asyncio.sleep(0.01)

        imp = adapter.peek(no_stale=False)
        assert imp is not None
        assert imp.id == "u1"


# =====================================================================
# Hint 结构——F4 续接契约 + F5 无重复「注意：」
# =====================================================================


class TestHintStructure:
    """_build_hint 产出的 hint: 续接契约明确 + 首部不重复「注意：」。"""

    @staticmethod
    def _build(opening_logos: str = "", has_ambient: bool = False) -> str:
        return ArbitrationAdapter(cache=_ONLINE_CACHE)._build_hint(
            opening_logos, has_ambient,
        )

    def test_ambient_note_uses_alt_prefix(self):
        """ambient 存在时只出现一个「注意：」,第二条用「另外：」避免复读。"""
        hint = self._build(opening_logos="", has_ambient=True)
        assert hint.count("注意：") == 1
        assert "另外：" in hint
        assert "环境背景音" in hint

    def test_no_duplicate_notice_without_ambient(self):
        """无 ambient 时 hint 仅一条「注意：」。"""
        hint = self._build(opening_logos="", has_ambient=False)
        assert hint.count("注意：") == 1
        assert "另外：" not in hint

    def test_continuation_contract_when_filler(self):
        """有垫话时: 声明 <executing> 已说出口 + 顺着续写不重新开场。"""
        hint = self._build(opening_logos="行，", has_ambient=False)
        assert "你已经说了 <executing> 里的内容" in hint
        assert "别重新开场" in hint

    def test_no_continuation_line_without_filler(self):
        """无垫话时不追加续接契约。"""
        hint = self._build(opening_logos="", has_ambient=False)
        assert "executing" not in hint
        assert "重新开场" not in hint


# =====================================================================
# 停用词池安全性——防 TTS 回声自触发
# =====================================================================


class TestStopWordPoolSafety:
    """FAST_COMMANDS 中的确认语不得含停止热词子串(TTS 回声漏入麦自触发回环)。"""

    STOP_WORDS = [
        "立刻停下", "立即停下", "马上停下", "快停下", "停下",
        "别说了", "不要说了", "先停", "闭嘴",
    ]

    def test_no_logos_contains_stop_word_substring(self):
        """每条确认语都不含停止词子串。"""
        for cmd, entry in _FAST_COMMANDS.items():
            logos_list = entry.get("logos", [])
            for logo in logos_list:
                for word in self.STOP_WORDS:
                    assert word not in logo, (
                        f"logo {logo!r} contains stop word {word!r} "
                        f"— TTS echo would trigger infinite interrupt loop"
                    )

    def test_stop_logos_are_non_empty(self):
        """每条确认语非空——空 logos + effort='none' 触发 wait_ready 死锁。"""
        for cmd, entry in _FAST_COMMANDS.items():
            logos_list = entry.get("logos", [])
            for logo in logos_list:
                assert logo.strip(), f"stop logo must be non-empty, got {logo!r}"
