"""Head.idle_yielded — before a command drives the motors, the idle animation must truly step aside.

This is a local restoration of b0 framework behavior: b0 first called `_clear_idle_task()`
(cancel + await) for every command, while b1 narrowed it to "blocking commands only, cleared
once at compile time", so the breathing animation would write the same target set concurrently
with the command motion at 100Hz (real-robot symptom: twitching + breathing that won't stop).
"""

import asyncio

import numpy as np
import pytest

from reachy_node.components.head import Head, IdleMode


class _FakeMini:
    """Fake mini: `async_play_move` loops for duration (inf loops forever), counting frames."""

    def __init__(self):
        self.moves: list = []
        self.frames = 0
        self.started = asyncio.Event()

    def get_current_head_pose(self):
        return np.eye(4)

    def get_current_joint_positions(self):
        return np.zeros(2), np.zeros(2)

    async def async_play_move(self, move=None, **kwargs):
        move = move or kwargs["move"]
        self.moves.append(move)
        self.started.set()
        t0 = asyncio.get_running_loop().time()
        while asyncio.get_running_loop().time() - t0 < move.duration:
            self.frames += 1
            await asyncio.sleep(0.002)


async def _wait_for(predicate, timeout: float = 3.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("condition not met within timeout")


@pytest.mark.asyncio
async def test_idle_yielded_stops_idle_animation_and_restores_mode():
    mini = _FakeMini()
    head = Head(mini, None, None)
    head.switch_idle_mode(IdleMode.breathing.value)

    idle_task = asyncio.create_task(head.on_idle())
    try:
        # breathing already running (building a move, writing targets per frame)
        await asyncio.wait_for(mini.started.wait(), timeout=3.0)
        await _wait_for(lambda: mini.frames > 0)

        async with head.idle_yielded():
            assert head.idle_mode() == IdleMode.hold.value
            # after yielding, the idle animation no longer produces frames (command can own the motors)
            frames_at_entry = mini.frames
            await asyncio.sleep(0.05)
            assert mini.frames == frames_at_entry

        # after exit, the previous mode is restored and the idle animation resumes
        assert head.idle_mode() == IdleMode.breathing.value
        await _wait_for(lambda: mini.frames > frames_at_entry)
    finally:
        idle_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await idle_task


@pytest.mark.asyncio
async def test_idle_yielded_restores_previous_mode_not_hardcoded_breathing():
    """Must restore the original mode when entering from non-breathing modes like listening/thinking."""
    mini = _FakeMini()
    head = Head(mini, None, None)
    head.switch_idle_mode(IdleMode.thinking.value)

    async with head.idle_yielded():
        assert head.idle_mode() == IdleMode.hold.value
    assert head.idle_mode() == IdleMode.thinking.value
