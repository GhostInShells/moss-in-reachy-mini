"""启动问候单测: GreetingNucleus 的随机池 / 固定覆盖 / 关闭 / 词池安全。"""
import asyncio

import pytest

from framework.mindflow.greeting_nucleus import (
    GREETING_EMOTIONS,
    GREETING_POOL,
    GreetingNucleus,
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


async def _run(n: GreetingNucleus):
    async with n:
        # delay=0 的问候任务在下一轮事件循环执行, 让两拍等它跑完。
        await asyncio.sleep(0)
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_unset_env_picks_from_pool():
    shell = _FakeShell()
    await _run(GreetingNucleus(shell=shell, greeting=None, delay=0))
    assert len(shell.parsed) == 1
    said = shell.parsed[0]
    assert any(g in said for g in GREETING_POOL)
    assert any(f"'{emo}'" in said for emo in GREETING_EMOTIONS)
    assert shell.pushed == [(f"task:{said}",)]


@pytest.mark.asyncio
async def test_fixed_greeting_overrides_pool():
    shell = _FakeShell()
    await _run(GreetingNucleus(shell=shell, greeting="老板好。", delay=0))
    assert len(shell.parsed) == 1
    assert "老板好。" in shell.parsed[0]


@pytest.mark.asyncio
async def test_empty_greeting_disables():
    shell = _FakeShell()
    await _run(GreetingNucleus(shell=shell, greeting="", delay=0))
    assert shell.parsed == [] and shell.pushed == []


@pytest.mark.asyncio
async def test_pool_choice_varies():
    seen: set[str] = set()
    for _ in range(50):
        shell = _FakeShell()
        await _run(GreetingNucleus(shell=shell, greeting=None, delay=0))
        seen.add(shell.parsed[0])
    assert len(seen) > 1


def test_greeting_pool_is_safe():
    # 池中每条非空，且不含任何停止热词子串——TTS 回声漏进麦时
    # 机器人自己的问候命中热词会自触发打断(同 backchannel 词池约束)。
    stop_words = [
        "立刻停下", "立即停下", "马上停下", "快停下", "停下", "等下", "等等", "等一下",
        "别说了", "不要说了", "先停", "闭嘴",
    ]
    assert GREETING_POOL
    for word in GREETING_POOL:
        assert word
        for stop in stop_words:
            assert stop not in word


def test_emotion_pool_is_soft():
    forbidden = {"excited", "angry", "surprised", "fear", "hate", "tension"}
    assert GREETING_EMOTIONS
    assert not (set(GREETING_EMOTIONS) & forbidden)
