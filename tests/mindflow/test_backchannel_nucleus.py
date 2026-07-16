"""句中应和单测: BackchannelNucleus 的直发 shell / 忽略 / 词池安全。"""
import asyncio
from datetime import datetime, timedelta

import pytest

from ghoshell_moss.core.blueprint.mindflow import Priority, Signal
from ghoshell_moss.message import Message

from framework.mindflow.backchannel_nucleus import (
    BACKCHANNEL_EMOTIONS,
    BACKCHANNEL_WORDS,
    BackchannelNucleus,
)


class _FakeShell:
    """记录 parse_text_to_tasks / push_task 调用的假 shell。"""

    def __init__(self):
        self.parsed: list[str] = []
        self.pushed: list[tuple] = []

    async def parse_text_to_tasks(self, text: str, ignore_wrong_command: bool = False):
        self.parsed.append(text)
        yield f"task:{text}"

    def push_task(self, *tasks):
        self.pushed.append(tasks)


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


async def _drain():
    # add_signal 里 create_task 异步发声, 让出一轮事件循环等它跑完。
    await asyncio.sleep(0)
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_marked_signal_speaks_once_from_pool():
    shell = _FakeShell()
    n = BackchannelNucleus(shell=shell)
    async with n:
        n.add_signal(_bc_signal())
        await _drain()
    assert len(shell.parsed) == 1
    said = shell.parsed[0]
    # 现在直发 CTML: <say voice:dict="{'emotion': ...}">词</say>
    assert any(word in said for word in BACKCHANNEL_WORDS)
    assert any(f"'{emo}'" in said for emo in BACKCHANNEL_EMOTIONS)
    assert shell.pushed == [(f"task:{said}",)]


@pytest.mark.asyncio
async def test_unmarked_signal_ignored():
    shell = _FakeShell()
    n = BackchannelNucleus(shell=shell)
    async with n:
        n.add_signal(_plain_audio_signal())
        await _drain()
    assert shell.parsed == [] and shell.pushed == []


@pytest.mark.asyncio
async def test_stale_signal_ignored():
    shell = _FakeShell()
    n = BackchannelNucleus(shell=shell)
    # stale_timeout<=0 在 wheel 里是"永不过期", 所以用回拨 created_at 造过期。
    stale = _bc_signal(stale_timeout=0.5)
    stale.created_at = datetime.now() - timedelta(seconds=5)
    async with n:
        n.add_signal(stale)
        await _drain()
    assert shell.parsed == []


@pytest.mark.asyncio
async def test_not_running_ignored():
    shell = _FakeShell()
    n = BackchannelNucleus(shell=shell)
    n.add_signal(_bc_signal())
    assert shell.parsed == []


def test_never_produces_impulse():
    n = BackchannelNucleus(shell=_FakeShell())
    assert n.peek() is None
    assert n.peek(no_stale=False) is None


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


@pytest.mark.asyncio
async def test_word_choice_varies():
    shell = _FakeShell()
    n = BackchannelNucleus(shell=shell)
    async with n:
        for i in range(100):
            n.add_signal(_bc_signal(sid=f"utt1-bc{i}"))
        await _drain()
    assert len(set(shell.parsed)) > 1


def test_pick_no_repeat_never_consecutive():
    # 防连抽：相邻两次绝不重复(池长>1)。
    n = BackchannelNucleus(shell=_FakeShell())
    picks = [n._pick_no_repeat() for _ in range(200)]
    assert all(a != b for a, b in zip(picks, picks[1:]))
    assert set(picks) <= set(BACKCHANNEL_WORDS)


def test_emotion_pool_is_soft():
    # 情感只取柔和倾听档，禁止 excited/angry 等过火情绪。
    forbidden = {"excited", "angry", "surprised", "fear", "hate", "tension"}
    assert BACKCHANNEL_EMOTIONS
    assert not (set(BACKCHANNEL_EMOTIONS) & forbidden)
