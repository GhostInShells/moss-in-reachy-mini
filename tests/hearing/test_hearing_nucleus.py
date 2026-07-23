"""HearingNucleus 测试——信号路由 / ambient 缓冲 / 停用词 / 应和 reset / ABC 合规。

HearingNucleus 消费 HearingSignal,翻译为 ArbitrationPort(wheel Impulse)调用。
内部通过 event loop 调度异步 port 方法,测试需在 add_signal 后 sleep 等待调度。
"""
from __future__ import annotations

import asyncio

import pytest

from ghoshell_moss.core.blueprint.mindflow import Impulse, Priority, Signal

from framework.mindflow.hearing_nucleus import HearingNucleus, HearingSignal
from framework.mindflow.hearing_nucleus.policy import (
    InterjectDecision,
    InterjectPolicy,
    ReactionPolicy,
    StopWordMatcher,
)
from framework.topics.hearing import HearingTopic
from tests.hearing.helpers import FakeCache

_CACHE = FakeCache({"apps/bodies/reachy_mini/online": "1"})


# =====================================================================
# 测试替身
# =====================================================================


class _FixedReaction(ReactionPolicy):
    """固定开场白:返回预设 logos。"""

    def __init__(self, logos: str = "嗯,好的。"):
        self._logos = logos
        self.render_calls: list[tuple[str, str]] = []

    async def render(self, text: str, *, speaker: str = "") -> str:
        self.render_calls.append((text, speaker))
        return self._logos


class _AlwaysInterject(InterjectPolicy):
    """每次 decide 都说"嗯"。"""

    def __init__(self):
        self.decide_calls: list[dict] = []
        self.reset_count = 0

    def decide(self, *, speaking_seconds: float) -> InterjectDecision:
        self.decide_calls.append({
            "speaking_seconds": speaking_seconds,
        })
        return InterjectDecision(interject=True, logos="嗯。")

    def reset(self) -> None:
        self.reset_count += 1


class _NeverInterject(InterjectPolicy):
    def decide(self, *, speaking_seconds: float) -> InterjectDecision:
        return InterjectDecision(interject=False)

    def reset(self) -> None:
        pass


class _SimpleStopWords(StopWordMatcher):
    def __init__(self, words: list[str]):
        self._words = words
        self.match_calls: list[str] = []

    def match(self, text: str) -> bool:
        self.match_calls.append(text)
        for w in self._words:
            if w in text:
                return True
        return False


_NOOP_REACTION = _FixedReaction("")
_NOOP_INTERJECT = _NeverInterject()
_NOOP_STOP_WORDS = _SimpleStopWords([])


# =====================================================================
# 信号路由
# =====================================================================


class TestSignalRouting:
    """add_signal 将 5 种 kind 分发到正确的 port 方法。"""

    @pytest.mark.asyncio
    async def test_started_creates_incomplete_impulse(self):
        """started → user_turn_opened → incomplete impulse。"""
        nucleus = HearingNucleus(
            reaction=_NOOP_REACTION, interject=_NOOP_INTERJECT, stop_words=_NOOP_STOP_WORDS, cache=_CACHE,
        )
        got: list[Impulse] = []
        nucleus.with_bus(lambda s: None, got.append)

        async with nucleus:
            topic = HearingTopic(
                utterance_id="u1", kind="started", source="primary", ts_start=1000.0,
            )
            signal = HearingSignal(hearing=topic).to_signal()
            nucleus.add_signal(signal)
            # user_turn_opened 通过 event loop 调度,需等待
            await asyncio.sleep(0.01)

        assert len(got) == 1, f"got={got}"
        imp = got[0]
        assert imp.id == "u1"
        assert imp.complete is False
        assert imp.interrupt is True
        assert imp.strength == 200

    @pytest.mark.asyncio
    async def test_final_with_reaction(self):
        """final → reaction.render → user_turn_closed, logos 来自 reaction。"""
        reaction = _FixedReaction("好的。")
        nucleus = HearingNucleus(
            reaction=reaction, interject=_NOOP_INTERJECT, stop_words=_NOOP_STOP_WORDS, cache=_CACHE,
        )
        got: list[Impulse] = []
        nucleus.with_bus(lambda s: None, got.append)

        async with nucleus:
            # Open turn first
            started_topic = HearingTopic(
                utterance_id="u1", kind="started", source="primary",
            )
            nucleus.add_signal(HearingSignal(hearing=started_topic).to_signal())
            await asyncio.sleep(0.01)
            got.clear()

            # Final
            final_topic = HearingTopic(
                utterance_id="u1", kind="final", text="今天天气不错",
                source="primary", speaker_name="leo",
            )
            nucleus.add_signal(HearingSignal(hearing=final_topic).to_signal())
            await asyncio.sleep(0.05)

        assert len(got) >= 1
        final_imp = got[-1]
        assert final_imp.complete is True
        assert final_imp.logos == '<apps.bodies_reachy_mini:set_idle mode="breathing"/>好的。'
        assert len(reaction.render_calls) == 1
        assert reaction.render_calls[0][0] == "今天天气不错"
        assert reaction.render_calls[0][1] == "leo"

    @pytest.mark.asyncio
    async def test_aborted_triggers_abandoned(self):
        """aborted → user_turn_abandoned(首版空操作,接口占位)。"""
        nucleus = HearingNucleus(
            reaction=_NOOP_REACTION, interject=_NOOP_INTERJECT, stop_words=_NOOP_STOP_WORDS, cache=_CACHE,
        )
        got: list[Impulse] = []
        nucleus.with_bus(lambda s: None, got.append)

        async with nucleus:
            topic = HearingTopic(
                utterance_id="u1", kind="started", source="primary",
            )
            nucleus.add_signal(HearingSignal(hearing=topic).to_signal())
            await asyncio.sleep(0.01)

            abort_topic = HearingTopic(
                utterance_id="u1", kind="aborted",
                abort_reason="silence_timeout", source="primary",
            )
            nucleus.add_signal(HearingSignal(hearing=abort_topic).to_signal())
            await asyncio.sleep(0.01)

    @pytest.mark.asyncio
    async def test_non_utterance_signal_ignored(self):
        """非 utterance 信号被静默忽略。"""
        nucleus = HearingNucleus(
            reaction=_NOOP_REACTION, interject=_NOOP_INTERJECT, stop_words=_NOOP_STOP_WORDS, cache=_CACHE,
        )
        got: list[Impulse] = []
        nucleus.with_bus(lambda s: None, got.append)

        async with nucleus:
            foreign = Signal(
                id="x1", name="audio", priority=Priority.WARNING,
                complete=True, stale_timeout=3.0,
            )
            nucleus.add_signal(foreign)

        assert len(got) == 0


# =====================================================================
# Ambient 缓冲与合并
# =====================================================================


class TestAmbientBuffering:
    """ambient channel final 进 side-buffer,下个 main final 合并为 context。"""

    @pytest.mark.asyncio
    async def test_ambient_final_buffered_not_triggered(self):
        """ambient final 只缓冲,不产生 impulse。"""
        nucleus = HearingNucleus(
            reaction=_NOOP_REACTION, interject=_NOOP_INTERJECT, stop_words=_NOOP_STOP_WORDS, cache=_CACHE,
        )
        got: list[Impulse] = []
        nucleus.with_bus(lambda s: None, got.append)

        async with nucleus:
            topic = HearingTopic(
                utterance_id="a1", kind="final", text="(旁听)",
                source="ambient",
            )
            nucleus.add_signal(HearingSignal(hearing=topic, deliberate=False).to_signal())
            await asyncio.sleep(0.01)

        assert len(got) == 0  # non-deliberate never triggers port

    @pytest.mark.asyncio
    async def test_ambient_merged_on_main_final(self):
        """ambient 在下个 main final 时作为 context 合并。"""
        nucleus = HearingNucleus(
            reaction=_NOOP_REACTION, interject=_NOOP_INTERJECT, stop_words=_NOOP_STOP_WORDS, cache=_CACHE,
        )
        got: list[Impulse] = []
        nucleus.with_bus(lambda s: None, got.append)

        async with nucleus:
            # Buffer an ambient final
            amb_topic = HearingTopic(
                utterance_id="a1", kind="final", text="(旁听)",
                source="ambient",
            )
            nucleus.add_signal(HearingSignal(hearing=amb_topic, deliberate=False).to_signal())

            # Main turn
            started = HearingTopic(
                utterance_id="u1", kind="started", source="primary",
            )
            nucleus.add_signal(HearingSignal(hearing=started).to_signal())
            await asyncio.sleep(0.01)
            got.clear()

            final = HearingTopic(
                utterance_id="u1", kind="final", text="你好",
                source="primary",
            )
            nucleus.add_signal(HearingSignal(hearing=final).to_signal())
            await asyncio.sleep(0.05)

        # main final 的 messages 应包含 ambient 文本
        final_imp = got[-1]
        all_text = " ".join(
            str(m.contents[0]) if m.contents else "" for m in final_imp.messages
        )
        assert "(旁听)" in all_text

    @pytest.mark.asyncio
    async def test_ambient_buffer_cleared_after_complete_pop(self):
        """complete pop 后 ambient buffer 被清空。"""
        nucleus = HearingNucleus(
            reaction=_NOOP_REACTION, interject=_NOOP_INTERJECT, stop_words=_NOOP_STOP_WORDS, cache=_CACHE,
        )
        got: list[Impulse] = []
        nucleus.with_bus(lambda s: None, got.append)

        async with nucleus:
            # Buffer ambient
            amb_topic = HearingTopic(
                utterance_id="a1", kind="final", text="(旁听1)",
                source="ambient",
            )
            nucleus.add_signal(HearingSignal(hearing=amb_topic, deliberate=False).to_signal())

            # Main turn
            started = HearingTopic(
                utterance_id="u1", kind="started", source="primary",
            )
            nucleus.add_signal(HearingSignal(hearing=started).to_signal())
            await asyncio.sleep(0.01)
            got.clear()

            final = HearingTopic(
                utterance_id="u1", kind="final", text="你好",
                source="primary",
            )
            nucleus.add_signal(HearingSignal(hearing=final).to_signal())
            await asyncio.sleep(0.05)

        # Pop the final impulse (complete)
        imp = got[-1]
        nucleus.pop_impulse(imp)

        # Buffer another ambient — should NOT include the old one
        got2: list[Impulse] = []
        nucleus.with_bus(lambda s: None, got2.append)

        async with nucleus:
            amb2 = HearingTopic(
                utterance_id="a2", kind="final", text="(旁听2)",
                source="ambient",
            )
            nucleus.add_signal(HearingSignal(hearing=amb2, deliberate=False).to_signal())

            started2 = HearingTopic(
                utterance_id="u2", kind="started", source="primary",
            )
            nucleus.add_signal(HearingSignal(hearing=started2).to_signal())
            await asyncio.sleep(0.01)
            got2.clear()

            final2 = HearingTopic(
                utterance_id="u2", kind="final", text="再见",
                source="primary",
            )
            nucleus.add_signal(HearingSignal(hearing=final2).to_signal())
            await asyncio.sleep(0.05)

        final_imp2 = got2[-1]
        all_text = " ".join(
            str(m.contents[0]) if m.contents else "" for m in final_imp2.messages
        )
        assert "(旁听1)" not in all_text  # old ambient cleared
        assert "(旁听2)" in all_text

    @pytest.mark.asyncio
    async def test_ambient_buffer_capped(self):
        """ambient buffer 上限 16 条, 超限剪 head。"""
        nucleus = HearingNucleus(
            reaction=_NOOP_REACTION, interject=_NOOP_INTERJECT, stop_words=_NOOP_STOP_WORDS, cache=_CACHE,
        )
        got: list[Impulse] = []
        nucleus.with_bus(lambda s: None, got.append)

        async with nucleus:
            # Push 20 ambient finals
            for i in range(20):
                amb = HearingTopic(
                    utterance_id=f"a{i}", kind="final", text=f"(旁听{i})",
                    source="ambient",
                )
                nucleus.add_signal(HearingSignal(hearing=amb, deliberate=False).to_signal())

            # Main turn
            started = HearingTopic(
                utterance_id="u1", kind="started", source="primary",
            )
            nucleus.add_signal(HearingSignal(hearing=started).to_signal())
            await asyncio.sleep(0.01)
            got.clear()

            final = HearingTopic(
                utterance_id="u1", kind="final", text="你好",
                source="primary",
            )
            nucleus.add_signal(HearingSignal(hearing=final).to_signal())
            await asyncio.sleep(0.05)

        final_imp = got[-1]
        all_text = " ".join(
            str(m.contents[0]) if m.contents else "" for m in final_imp.messages
        )
        # Early items should be cut (only last 16 kept)
        assert "(旁听0)" not in all_text
        assert "(旁听19)" in all_text


# =====================================================================
# 停用词
# =====================================================================


class TestStopWords:
    """partial 上停用词匹配,同 turn 只触发一次。"""

    @pytest.mark.asyncio
    async def test_stop_word_triggers_meta_command(self):
        """partial 命中停用词 → meta_command("stop") → FATAL impulse。"""
        stop_words = _SimpleStopWords(["停下"])
        nucleus = HearingNucleus(
            reaction=_NOOP_REACTION, interject=_NOOP_INTERJECT, stop_words=stop_words, cache=_CACHE,
        )
        got: list[Impulse] = []
        nucleus.with_bus(lambda s: None, got.append)

        async with nucleus:
            # Open turn
            started = HearingTopic(
                utterance_id="u1", kind="started", source="primary",
            )
            nucleus.add_signal(HearingSignal(hearing=started).to_signal())
            await asyncio.sleep(0.01)
            got.clear()

            # Partial with stop word
            partial = HearingTopic(
                utterance_id="u1", kind="partial", text="快停下",
                source="primary",
            )
            nucleus.add_signal(HearingSignal(hearing=partial).to_signal())
            await asyncio.sleep(0.05)

        # Should have meta impulse
        meta_imps = [i for i in got if i.priority == Priority.FATAL]
        assert len(meta_imps) == 1
        assert meta_imps[0].interrupt is True
        assert meta_imps[0].logos  # non-empty

    @pytest.mark.asyncio
    async def test_stop_word_once_per_turn(self):
        """同 turn 停用词只触发一次(partial 整段重解码会反复命中)。"""
        stop_words = _SimpleStopWords(["停下"])
        nucleus = HearingNucleus(
            reaction=_NOOP_REACTION, interject=_NOOP_INTERJECT, stop_words=stop_words, cache=_CACHE,
        )
        got: list[Impulse] = []
        nucleus.with_bus(lambda s: None, got.append)

        async with nucleus:
            started = HearingTopic(
                utterance_id="u1", kind="started", source="primary",
            )
            nucleus.add_signal(HearingSignal(hearing=started).to_signal())
            await asyncio.sleep(0.01)
            got.clear()

            # Multiple partials with stop word
            for text in ["快停下", "立刻停下", "停下!"]:
                partial = HearingTopic(
                    utterance_id="u1", kind="partial", text=text,
                    source="primary",
                )
                nucleus.add_signal(HearingSignal(hearing=partial).to_signal())

            await asyncio.sleep(0.05)

        meta_imps = [i for i in got if i.priority == Priority.FATAL]
        assert len(meta_imps) == 1

    @pytest.mark.asyncio
    async def test_no_stop_word_no_meta(self):
        """无停用词时 partial 不产生 meta impulse。"""
        stop_words = _SimpleStopWords(["停下"])
        nucleus = HearingNucleus(
            reaction=_NOOP_REACTION, interject=_NOOP_INTERJECT, stop_words=stop_words, cache=_CACHE,
        )
        got: list[Impulse] = []
        nucleus.with_bus(lambda s: None, got.append)

        async with nucleus:
            started = HearingTopic(
                utterance_id="u1", kind="started", source="primary",
            )
            nucleus.add_signal(HearingSignal(hearing=started).to_signal())
            await asyncio.sleep(0.01)
            got.clear()

            partial = HearingTopic(
                utterance_id="u1", kind="partial", text="今天天气不错",
                source="primary",
            )
            nucleus.add_signal(HearingSignal(hearing=partial).to_signal())
            await asyncio.sleep(0.05)

        meta_imps = [i for i in got if i.priority == Priority.FATAL]
        assert len(meta_imps) == 0


# =====================================================================
# 应和策略
# =====================================================================


class TestInterjectPolicy:
    """句中应和——说话时长 → 是否应和。"""

    @pytest.mark.asyncio
    async def test_interject_fires_on_partial(self):
        """interject.decide 返回 True 时 partial 触发 interject impulse。"""
        interject = _AlwaysInterject()
        nucleus = HearingNucleus(
            reaction=_NOOP_REACTION, interject=interject, stop_words=_NOOP_STOP_WORDS, cache=_CACHE,
        )
        got: list[Impulse] = []
        nucleus.with_bus(lambda s: None, got.append)

        async with nucleus:
            started = HearingTopic(
                utterance_id="u1", kind="started", source="primary", ts_start=0.0,
            )
            nucleus.add_signal(HearingSignal(hearing=started).to_signal())
            await asyncio.sleep(0.01)
            got.clear()

            # Wait a moment so speaking_seconds > 0
            await asyncio.sleep(0.05)

            partial = HearingTopic(
                utterance_id="u1", kind="partial", text="我觉得这个方案",
                source="primary",
            )
            nucleus.add_signal(HearingSignal(hearing=partial).to_signal())
            await asyncio.sleep(0.05)

        bc_imps = [i for i in got if i.strength == 1]
        assert len(bc_imps) >= 1
        assert bc_imps[0].logos == "嗯。"

    @pytest.mark.asyncio
    async def test_interject_reset_on_started(self):
        """每个 turn 开始时 interject policy 被 reset。"""
        interject = _AlwaysInterject()
        nucleus = HearingNucleus(
            reaction=_NOOP_REACTION, interject=interject, stop_words=_NOOP_STOP_WORDS, cache=_CACHE,
        )

        async with nucleus:
            started = HearingTopic(
                utterance_id="u1", kind="started", source="primary",
            )
            nucleus.add_signal(HearingSignal(hearing=started).to_signal())
            await asyncio.sleep(0.01)

        assert interject.reset_count == 1

    @pytest.mark.asyncio
    async def test_interject_suppressed_on_final(self):
        """FINAL 后待发应和被取消(suppress_by_kind(INTERJECT))。"""
        interject = _AlwaysInterject()
        nucleus = HearingNucleus(
            reaction=_NOOP_REACTION, interject=interject, stop_words=_NOOP_STOP_WORDS, cache=_CACHE,
        )
        got: list[Impulse] = []
        nucleus.with_bus(lambda s: None, got.append)

        async with nucleus:
            started = HearingTopic(
                utterance_id="u1", kind="started", source="primary", ts_start=0.0,
            )
            nucleus.add_signal(HearingSignal(hearing=started).to_signal())
            await asyncio.sleep(0.01)

            # 发一个 partial 触发应和
            await asyncio.sleep(0.05)
            partial = HearingTopic(
                utterance_id="u1", kind="partial", text="你好",
                source="primary",
            )
            nucleus.add_signal(HearingSignal(hearing=partial).to_signal())
            await asyncio.sleep(0.01)
            got.clear()

            # 立即发 final — 应和应被 suppress_by_kind
            final = HearingTopic(
                utterance_id="u1", kind="final", text="你好",
                source="primary",
            )
            nucleus.add_signal(HearingSignal(hearing=final).to_signal())
            await asyncio.sleep(0.05)

        # final 后的 impulse 应为 complete utterance，不是 interject
        final_imps = [i for i in got if i.complete and i.strength != 1]
        assert len(final_imps) >= 1


# =====================================================================
# Nucleus ABC 合规
# =====================================================================


class TestNucleusABC:
    """HearingNucleus 满足 Nucleus ABC 所有方法。"""

    def test_name_and_description(self):
        n = HearingNucleus(
            name="test_nuc", description="test desc",
            reaction=_NOOP_REACTION, interject=_NOOP_INTERJECT, stop_words=_NOOP_STOP_WORDS, cache=_CACHE,
        )
        assert n.name() == "test_nuc"
        assert n.description() == "test desc"

    def test_default_name(self):
        n = HearingNucleus(
            reaction=_NOOP_REACTION, interject=_NOOP_INTERJECT, stop_words=_NOOP_STOP_WORDS, cache=_CACHE,
        )
        assert n.name() == "hearing_nucleus"

    def test_signals(self):
        n = HearingNucleus(
            reaction=_NOOP_REACTION, interject=_NOOP_INTERJECT, stop_words=_NOOP_STOP_WORDS, cache=_CACHE,
        )
        sigs = n.signals()
        assert "utterance" in sigs

    def test_is_running_tracks_lifecycle(self):
        n = HearingNucleus(
            reaction=_NOOP_REACTION, interject=_NOOP_INTERJECT, stop_words=_NOOP_STOP_WORDS, cache=_CACHE,
        )
        assert n.is_running() is False

    def test_status(self):
        n = HearingNucleus(
            reaction=_NOOP_REACTION, interject=_NOOP_INTERJECT, stop_words=_NOOP_STOP_WORDS, cache=_CACHE,
        )
        assert n.status() == ""

    @pytest.mark.asyncio
    async def test_context_manager_lifecycle(self):
        n = HearingNucleus(
            reaction=_NOOP_REACTION, interject=_NOOP_INTERJECT, stop_words=_NOOP_STOP_WORDS, cache=_CACHE,
        )
        assert n.is_running() is False

        async with n:
            assert n.is_running() is True

        assert n.is_running() is False

    @pytest.mark.asyncio
    async def test_clear_while_running(self):
        """clear 在运行中排空全部状态。"""
        n = HearingNucleus(
            reaction=_NOOP_REACTION, interject=_NOOP_INTERJECT, stop_words=_NOOP_STOP_WORDS, cache=_CACHE,
        )
        got: list[Impulse] = []
        n.with_bus(lambda s: None, got.append)

        async with n:
            topic = HearingTopic(
                utterance_id="u1", kind="started", source="primary",
            )
            n.add_signal(HearingSignal(hearing=topic).to_signal())
            await asyncio.sleep(0.01)
            assert n.peek() is not None

            n.clear()
            assert n.peek() is None

    @pytest.mark.asyncio
    async def test_add_signal_ignored_when_not_running(self):
        """未运行时 add_signal 被忽略。"""
        n = HearingNucleus(
            reaction=_NOOP_REACTION, interject=_NOOP_INTERJECT, stop_words=_NOOP_STOP_WORDS, cache=_CACHE,
        )
        got: list[Impulse] = []
        n.with_bus(lambda s: None, got.append)

        topic = HearingTopic(
            utterance_id="u1", kind="started", source="primary",
        )
        n.add_signal(HearingSignal(hearing=topic).to_signal())
        assert len(got) == 0

    @pytest.mark.asyncio
    async def test_pop_impulse_ignored_when_not_running(self):
        """未运行时 pop_impulse 被忽略。"""
        n = HearingNucleus(
            reaction=_NOOP_REACTION, interject=_NOOP_INTERJECT, stop_words=_NOOP_STOP_WORDS, cache=_CACHE,
        )
        # Should not raise
        n.pop_impulse(None)
        n.pop_impulse(Impulse(
            id="x", source="test", priority=Priority.WARNING,
            complete=True, stale_timeout=3.0,
        ))


# =====================================================================
# 回归:render() 必须被 await
# =====================================================================


class TestRenderAwaitRegression:
    """回归: HearingNucleus._on_final 必须 await reaction.render()。

    若漏写 await: render() 返回 coroutine 而非 str,
    _HEAD_EXIT_LISTENING + coroutine → TypeError(生产炸)
    或 logos 含 coroutine repr(测试漏检,因为 mock 也是同步的)。
    """

    @pytest.mark.asyncio
    async def test_render_result_is_string_not_coroutine(self):
        """final 产生的 impulse.logos 必须是纯字符串,不含 coroutine repr。

        若 render() 未被 await, Python 会把 coroutine 对象转为
        "<coroutine object ...>" 拼进 logos, 此断言直接炸。
        """
        reaction = _FixedReaction("嗯,让我想想。")
        nucleus = HearingNucleus(
            reaction=reaction, interject=_NOOP_INTERJECT, stop_words=_NOOP_STOP_WORDS, cache=_CACHE,
        )
        got: list[Impulse] = []
        nucleus.with_bus(lambda s: None, got.append)

        async with nucleus:
            started = HearingTopic(
                utterance_id="u1", kind="started", source="primary",
            )
            nucleus.add_signal(HearingSignal(hearing=started).to_signal())
            await asyncio.sleep(0.01)
            got.clear()

            final = HearingTopic(
                utterance_id="u1", kind="final", text="帮我查一下",
                source="primary",
            )
            nucleus.add_signal(HearingSignal(hearing=final).to_signal())
            await asyncio.sleep(0.05)

        assert len(got) >= 1
        logos = got[-1].logos
        assert "coroutine" not in logos, (
            f"logos contains coroutine repr ({logos!r}) — "
            "render() was NOT awaited, got coroutine object instead of string"
        )
        assert logos.endswith("嗯,让我想想。"), (
            f"expected logos ending with reaction text, got {logos!r}"
        )
