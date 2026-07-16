"""让位(时刻5)单测: SPEECH_STARTED incomplete impulse 的强度提升。

wheel 仲裁数学: 防守 attention 在最近活跃后 3s 保护窗内 current_strength=110,
默认强度 100 的挑战 (100×1.1=110) 平手判负且 buffer 被清 —— 机器人开播头几秒
插话被压制。提强度到 _BARGE_IN_STRENGTH 后挑战 220 > 110, 保护窗内也能赢。
"""
import pytest

from ghoshell_moss.core.blueprint.mindflow import Priority, Signal
from ghoshell_moss.message import Message

from framework.mindflow.filler_audio_nucleus import (
    _BARGE_IN_STRENGTH,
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


def _started(sid: str = "utt1", channel: str = "") -> Signal:
    md = {"action": "speech_started"}
    if channel:
        md["channel"] = channel
    return Signal(
        id=sid,
        name="audio",
        priority=Priority.WARNING,
        messages=[Message.new().with_content("(用户开口)")],
        description="Speech started",
        metadata=md,
        complete=False,
        stale_timeout=3.0,
    )


def _final(sid: str = "utt1", channel: str = "") -> Signal:
    md = {"action": "speech_final"}
    if channel:
        md["channel"] = channel
    return Signal(
        id=sid,
        name="audio",
        priority=Priority.WARNING,
        messages=[Message.new().with_content("你好呀")],
        description="Speech: 你好呀",
        metadata=md,
        complete=True,
        stale_timeout=3.0,
    )


@pytest.mark.asyncio
async def test_incomplete_impulse_gets_barge_in_strength():
    async with _nucleus() as n:
        await n._process_signal(_started())
        impulse = n.peek()
        assert impulse is not None
        assert impulse.complete is False
        assert impulse.interrupt is True
        assert impulse.strength == _BARGE_IN_STRENGTH
        assert _BARGE_IN_STRENGTH > 100


@pytest.mark.asyncio
async def test_complete_impulse_keeps_default_strength():
    async with _nucleus() as n:
        await n._process_signal(_final())
        impulse = n.peek()
        assert impulse is not None
        assert impulse.complete is True
        assert impulse.strength == 100


@pytest.mark.asyncio
async def test_final_after_started_is_complete_with_default_strength():
    # FINAL 清洗同 utterance 的 incomplete 前驱 → complete impulse, 强度回落默认。
    async with _nucleus() as n:
        await n._process_signal(_started())
        await n._process_signal(_final())
        impulse = n.peek()
        assert impulse is not None
        assert impulse.complete is True
        assert impulse.strength == 100


@pytest.mark.asyncio
async def test_ambient_incomplete_still_dropped():
    async with _nucleus() as n:
        await n._process_signal(_started(channel="ambient"))
        assert n.peek() is None
