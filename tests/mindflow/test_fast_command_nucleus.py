"""基3 热词硬停单测: FastCommandNucleus 的 impulse 构造 / 忽略 / 冷静期。"""
import asyncio

import pytest

from ghoshell_moss.core.blueprint.mindflow import Priority, Signal
from ghoshell_moss.message import Message

from framework.mindflow.fast_command_nucleus import FAST_COMMANDS, FastCommandNucleus


def _fast_signal(sid: str = "utt1-fast", command: str = "stop") -> Signal:
    return Signal(
        id=sid,
        name="audio",
        priority=Priority.CRITICAL,
        messages=[Message.new().with_content("用户喊停：停下")],
        description="Fast command: 停下",
        metadata={"action": "wake_word", "fast_command": command, "matched": "停下"},
        complete=True,
        stale_timeout=2.0,
    )


def _plain_audio_signal(sid: str = "utt1") -> Signal:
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


def test_build_impulse_stop():
    n = FastCommandNucleus()
    impulse = n.build_impulse(_fast_signal())
    assert impulse is not None
    assert impulse.priority == Priority.FATAL.value
    assert impulse.interrupt is True
    assert impulse.thinking_effort == "none"
    assert impulse.hint == "用户喊停"
    # 非空 logos 是解 wheel effort='none' 卡死的关键（见 nucleus 模块注释），
    # 兼作 t0 即时确认音；从候选池随机挑一条。
    assert impulse.logos in FAST_COMMANDS["stop"]["logos"]


def test_stop_logos_pool_is_safe():
    # 池中每条非空，且不含任何停止热词子串——TTS 回声漏进麦时
    # 机器人自己的确认音命中热词会无限自触发。
    stop_words = [
        "立刻停下", "立即停下", "马上停下", "快停下", "停下","等下","等等","等一下",
        "别说了", "不要说了", "先停", "闭嘴",
    ]
    pool = FAST_COMMANDS["stop"]["logos"]
    assert pool
    for logos in pool:
        assert logos
        for word in stop_words:
            assert word not in logos


def test_stop_logos_varies():
    n = FastCommandNucleus()
    seen = {n.build_impulse(_fast_signal()).logos for _ in range(100)}
    assert len(seen) > 1


def test_build_impulse_ignores_plain_audio():
    n = FastCommandNucleus()
    assert n.build_impulse(_plain_audio_signal()) is None


def test_build_impulse_ignores_unknown_command():
    n = FastCommandNucleus()
    assert n.build_impulse(_fast_signal(command="dance")) is None


@pytest.mark.asyncio
async def test_add_signal_notifies_and_caches():
    n = FastCommandNucleus()
    got = []
    n.with_bus(lambda s: None, got.append)
    async with n:
        n.add_signal(_plain_audio_signal())
        assert got == [] and n.peek() is None
        n.add_signal(_fast_signal())
        assert len(got) == 1
        assert n.peek() is got[0]


@pytest.mark.asyncio
async def test_victory_cooldown_drops_repeats():
    n = FastCommandNucleus(suppress_seconds=60.0)
    got = []
    n.with_bus(lambda s: None, got.append)
    async with n:
        n.add_signal(_fast_signal("a-fast"))
        n.pop_impulse(got[0])  # 仲裁胜利 → 冷静期
        assert n.peek() is None
        n.add_signal(_fast_signal("b-fast"))
        assert len(got) == 1  # 冷静期内静默丢
