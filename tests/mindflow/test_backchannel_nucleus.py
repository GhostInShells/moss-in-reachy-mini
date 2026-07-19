"""句中应和单测: FillerAudioNucleus 的 bc impulse 原生路径。

核心机制: bc impulse 借 SPEECH_STARTED attention 的同 id absorb 通道 ——
incomplete impulse 被 pop 时记 `_held_incomplete_id`, backchannel 信号折算成
complete + effort='none' + strength=1 的 bc impulse 置入侧槽并派发;
FINAL 撞上被 absorb 过的 id 时重 id 为 `{id}::final` 绕开 attention 去重。
"""
import asyncio
from datetime import datetime, timedelta

import pytest

from ghoshell_moss.core.blueprint.mindflow import Priority, Signal
from ghoshell_moss.message import Message

from framework.mindflow.filler_audio_nucleus import (
    BACKCHANNEL_EMOTIONS,
    BACKCHANNEL_WORDS,
    FillerAudioNucleus,
)


def _nucleus() -> FillerAudioNucleus:
    return FillerAudioNucleus(
        name="audio_nucleus",
        description="test",
        target_signal="audio",
        qwen_enabled=False,
        suppress_seconds=0.5,
        min_priority=Priority.WARNING,
    )


def _started(sid: str = "utt1") -> Signal:
    return Signal(
        id=sid,
        name="audio",
        priority=Priority.WARNING,
        messages=[Message.new().with_content("(用户开口)")],
        description="Speech started",
        metadata={"action": "speech_started"},
        complete=False,
        stale_timeout=3.0,
    )


def _final(sid: str = "utt1") -> Signal:
    return Signal(
        id=sid,
        name="audio",
        priority=Priority.WARNING,
        messages=[Message.new().with_content("你好呀")],
        description="Speech: 你好呀",
        metadata={"action": "speech_final"},
        complete=True,
        stale_timeout=3.0,
    )


def _bc_signal(sid: str = "utt1-bc1", stale_timeout: float = 1.5) -> Signal:
    return Signal(
        id=sid,
        name="audio",
        priority=Priority.WARNING,
        messages=[Message.new().with_content("用户仍在说话, 句中应和")],
        description="Backchannel cue",
        metadata={"action": "wake_word", "backchannel": "1"},
        complete=True,
        stale_timeout=stale_timeout,
    )


async def _enter_speaking(n: FillerAudioNucleus, sid: str = "utt1"):
    """模拟真实时序: STARTED 信号 → incomplete impulse 被 mindflow pop(attention 创建)。"""
    await n._process_signal(_started(sid))
    started_impulse = n.peek()
    assert started_impulse is not None and not started_impulse.complete
    n.pop_impulse(started_impulse)
    # pop 触发 _atomic_clear_buffer 任务, 让它跑完(它会调 clear())。
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    return started_impulse


# -- bc impulse 形状 ------------------------------------------------------------


@pytest.mark.asyncio
async def test_bc_impulse_shape():
    async with _nucleus() as n:
        started = await _enter_speaking(n)
        await n._process_signal(_bc_signal())
        bc = n.peek()
        assert bc is not None
        # 借 STARTED 的 id 穿同 id absorb 通道。
        assert bc.id == started.id == "utt1"
        assert bc.complete is True
        assert bc.thinking_effort == "none"
        assert bc.strength == 1  # 不能是 0: strength=0 在 absorb 之前就被短路成 yielded
        assert bc.interrupt is False
        # logos 渲染: <say voice:dict="{'emotion': …}">词</say>, 非空(空 logos 死锁)。
        assert bc.logos
        assert any(word in bc.logos for word in BACKCHANNEL_WORDS)
        assert any(f"'{emo}'" in bc.logos for emo in BACKCHANNEL_EMOTIONS)


@pytest.mark.asyncio
async def test_bc_dispatched_via_notify():
    async with _nucleus() as n:
        notified = []
        n.with_bus(lambda s: None, notified.append)
        await _enter_speaking(n)
        notified.clear()  # STARTED 自己也 notify 过, 只看 bc
        await n._process_signal(_bc_signal())
        assert len(notified) == 1
        assert notified[0] is n.peek()


# -- 丢弃条件 -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bc_dropped_without_held_id():
    # 没有 STARTED 锁(用户没在说话)→ bc cue 丢弃。
    async with _nucleus() as n:
        await n._process_signal(_bc_signal())
        assert n.peek() is None


@pytest.mark.asyncio
async def test_bc_dropped_when_stale():
    async with _nucleus() as n:
        await _enter_speaking(n)
        stale = _bc_signal(stale_timeout=0.5)
        stale.created_at = datetime.now() - timedelta(seconds=5)
        await n._process_signal(stale)
        assert n.peek() is None


@pytest.mark.asyncio
async def test_bc_dropped_on_ambient_channel():
    # 开放麦只感知永不响应 —— ambient 的 bc cue 不出声。
    async with _nucleus() as n:
        await _enter_speaking(n)
        sig = _bc_signal()
        sig.metadata["channel"] = "ambient"
        await n._process_signal(sig)
        assert n.peek() is None


# -- pop / suppress 语义 ---------------------------------------------------------


@pytest.mark.asyncio
async def test_bc_pop_keeps_main_buffer_and_no_cooldown():
    async with _nucleus() as n:
        await _enter_speaking(n)
        # 造一个非空主 buffer 场景验证 bc pop 不动它: 先放 ambient FINAL 进侧 buffer。
        await n._process_signal(_bc_signal())
        bc = n.peek()
        suppress_before = n._suppress_until
        n.pop_impulse(bc)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        # 不进 cooldown(与主通道 pop 的关键差异)。
        assert n._suppress_until == suppress_before
        # 记录 used id, 侧槽已清。
        assert n._bc_used_id == "utt1"
        assert n._bc_impulse is None
        # held id 不受影响: 锁还在等 FINAL。
        assert n._held_incomplete_id == "utt1"


@pytest.mark.asyncio
async def test_bc_pop_does_not_clear_main_signals():
    # bc pop 绝不触发主 buffer 清空: FINAL 信号在 bc pop 后仍能重建 impulse。
    async with _nucleus() as n:
        await _enter_speaking(n)
        await n._process_signal(_bc_signal())
        n.pop_impulse(n.peek())
        await asyncio.sleep(0)
        await n._process_signal(_final())
        impulse = n.peek()
        assert impulse is not None and impulse.complete


@pytest.mark.asyncio
async def test_suppress_with_bc_pending_only_clears_side_slot():
    # 异态 attention(如 FATAL 停下)压制应和 → 只吞侧槽, 主 buffer 无恙。
    async with _nucleus() as n:
        await _enter_speaking(n)
        await n._process_signal(_bc_signal())
        bc = n.peek()
        assert bc is not None
        n.suppress(bc)
        assert n._bc_impulse is None
        # 主通路不受影响: FINAL 照常出 impulse。
        await n._process_signal(_final())
        assert n.peek() is not None


# -- FINAL 重 id 守卫 ------------------------------------------------------------


@pytest.mark.asyncio
async def test_final_reid_after_bc_absorbed():
    # bc 被 pop(absorb)过 → 同 id FINAL 会被 attention 去重丢弃, 必须重 id。
    async with _nucleus() as n:
        await _enter_speaking(n)
        await n._process_signal(_bc_signal())
        n.pop_impulse(n.peek())
        await asyncio.sleep(0)
        await n._process_signal(_final())
        impulse = n.peek()
        assert impulse is not None
        assert impulse.id == "utt1::final"
        assert impulse.trace_id == "utt1"  # 溯源保留原 id
        assert impulse.complete is True


@pytest.mark.asyncio
async def test_final_keeps_id_without_bc():
    # 无 bc 参与 → FINAL 保持原 id, 既有同 id absorb 链路零扰动。
    async with _nucleus() as n:
        await _enter_speaking(n)
        await n._process_signal(_final())
        impulse = n.peek()
        assert impulse is not None
        assert impulse.id == "utt1"


@pytest.mark.asyncio
async def test_stale_bc_pop_does_not_reid_final():
    # bc impulse stale 时被 pop(从未 absorb/出声)→ 不记 used id,
    # FINAL 保持原 id 走正常 absorb —— 否则重 id 的 FINAL 会输给 STARTED attention。
    async with _nucleus() as n:
        await _enter_speaking(n)
        await n._process_signal(_bc_signal(stale_timeout=1.5))
        bc = n._bc_impulse
        assert bc is not None
        bc.created_at = datetime.now(bc.created_at.tzinfo) - timedelta(seconds=5)
        n.pop_impulse(bc)
        assert n._bc_used_id is None
        await n._process_signal(_final())
        assert n.peek().id == "utt1"


@pytest.mark.asyncio
async def test_final_clears_pending_bc():
    # 句子结束时未消费的待发应和作废 —— 不能在 FINAL 之后才"嗯"一声。
    async with _nucleus() as n:
        await _enter_speaking(n)
        await n._process_signal(_bc_signal())
        assert n._bc_impulse is not None
        await n._process_signal(_final())
        assert n._bc_impulse is None
        impulse = n.peek()
        assert impulse is not None and impulse.complete


@pytest.mark.asyncio
async def test_complete_pop_resets_bc_state():
    # FINAL 被消费 → 本句终结, held id / used id 全清, 下一句从零开始。
    async with _nucleus() as n:
        await _enter_speaking(n)
        await n._process_signal(_bc_signal())
        n.pop_impulse(n.peek())
        await asyncio.sleep(0)
        await n._process_signal(_final())
        final_impulse = n.peek()
        n.pop_impulse(final_impulse)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert n._held_incomplete_id is None
        assert n._bc_used_id is None
        assert n._bc_impulse is None


# -- peek 侧槽优先 ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_peek_prefers_bc_side_slot():
    async with _nucleus() as n:
        await _enter_speaking(n)
        await n._process_signal(_bc_signal())
        assert n.peek() is n._bc_impulse


@pytest.mark.asyncio
async def test_peek_drops_stale_bc():
    async with _nucleus() as n:
        await _enter_speaking(n)
        await n._process_signal(_bc_signal(stale_timeout=0.5))
        bc = n._bc_impulse
        bc.created_at = datetime.now(bc.created_at.tzinfo) - timedelta(seconds=5)
        assert n.peek() is None
        assert n._bc_impulse is None


# -- 词池安全与多样性 --------------------------------------------------------------


def test_word_pool_is_safe():
    # 池中每条非空，且不含任何停止热词子串——TTS 回声漏进麦时
    # 机器人自己的应和命中热词会自触发打断(同 fast_command 确认音约束)。
    stop_words = [
        "立刻停下", "立即停下", "马上停下", "快停下", "停下", "等下", "等等", "等一下",
        "别说了", "不要说了", "先停", "闭嘴",
    ]
    assert BACKCHANNEL_WORDS
    for word in BACKCHANNEL_WORDS:
        assert word
        for stop in stop_words:
            assert stop not in word


def test_emotion_pool_is_soft():
    # 情感只取柔和倾听档，禁止 excited/angry 等过火情绪。
    forbidden = {"excited", "angry", "surprised", "fear", "hate", "tension"}
    assert BACKCHANNEL_EMOTIONS
    assert not (set(BACKCHANNEL_EMOTIONS) & forbidden)


def test_render_never_repeats_consecutively():
    # 防连抽: 相邻两次渲染的词绝不重复(bc 独立 key, 不与垫话池串抽)。
    n = _nucleus()
    words = []
    for _ in range(200):
        logos = n._render_backchannel()
        # 精确取 <say …>词</say> 中间的词, 防「嗯。」子串误撞「嗯嗯。」。
        word = logos.split(">", 1)[1].rsplit("</say>", 1)[0]
        assert word in BACKCHANNEL_WORDS
        words.append(word)
    assert all(a != b for a, b in zip(words, words[1:]))
