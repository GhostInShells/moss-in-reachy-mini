"""T3 listening-pose unit tests: ListeningMove output is distinguishable + Head's event-interruptible on_idle."""
import asyncio
import logging

import numpy as np
import pytest

from reachy_node.components.head import Head, IdleMode
from reachy_node.moves.head_move import BreathingMove, ListeningMove


class _FakeMini:
    """async_play_move records the move then suspends (simulating an infinite Move) until cancelled."""

    def __init__(self):
        self.played = []

    def get_current_joint_positions(self):
        return None, np.array([0.0, 0.0])

    def get_current_head_pose(self):
        return np.eye(4)

    async def async_play_move(self, move):
        self.played.append(move)
        await asyncio.Future()


def _make_head(mini) -> Head:
    head = Head.__new__(Head)
    head.mini = mini
    head.logger = logging.getLogger("test_head")
    head._idle_mode = IdleMode.breathing.value
    head._last_idle_mode = IdleMode.hold.value
    head._idle_mode_changed = asyncio.Event()
    head._loop = None
    head._head_tracker = None
    head._current_body_yaw = 0.0
    return head


async def _wait_for(predicate, timeout: float = 1.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not met within timeout")
        await asyncio.sleep(0.01)


def test_listening_move_distinct_from_breathing():
    listening = ListeningMove(np.eye(4), (0.0, 0.0))
    breathing = BreathingMove(np.eye(4), (0.0, 0.0))
    assert listening.duration == float("inf")

    lp, la, _ = listening.evaluate(2.0)
    bp, ba, _ = breathing.evaluate(2.0)
    assert abs(lp[2, 3] - 0.005) < 1e-6
    assert abs(np.rad2deg(la[0])) > 35
    assert abs(np.rad2deg(ba[0])) < 20
    lp2, _, _ = listening.evaluate(7.0)
    assert abs(lp[2, 3] - lp2[2, 3]) < 1e-9


@pytest.mark.asyncio
async def test_on_idle_switches_mode_mid_infinite_move():
    mini = _FakeMini()
    head = _make_head(mini)
    task = asyncio.create_task(head.on_idle())
    try:
        await _wait_for(lambda: any(isinstance(m, BreathingMove) for m in mini.played))

        head.switch_idle_mode(IdleMode.listening.value)
        await _wait_for(lambda: any(isinstance(m, ListeningMove) for m in mini.played))
        assert head._idle_mode == IdleMode.listening.value

        head.switch_idle_mode(IdleMode.breathing.value)
        await _wait_for(
            lambda: isinstance(mini.played[-1], BreathingMove) and len(mini.played) >= 3
        )
        assert head._idle_mode == IdleMode.breathing.value
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


@pytest.mark.asyncio
async def test_set_idle_listening():
    """set_idle unified entry point: switching between listening and breathing."""
    mini = _FakeMini()
    head = _make_head(mini)
    task = asyncio.create_task(head.on_idle())
    try:
        await _wait_for(lambda: head._loop is not None)
        await head.set_idle(IdleMode.listening.value)
        await _wait_for(lambda: head._idle_mode == IdleMode.listening.value)
        await head.set_idle(IdleMode.breathing.value)
        await _wait_for(lambda: head._idle_mode == IdleMode.breathing.value)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


def test_set_idle_to_listening_from_tracking():
    head = _make_head(_FakeMini())
    head._idle_mode = IdleMode.head_tracking.value
    head.switch_idle_mode(IdleMode.listening.value)
    assert head._idle_mode == IdleMode.listening.value


def test_set_idle_hold_to_listening():
    head = _make_head(_FakeMini())
    head._idle_mode = IdleMode.hold.value
    head.switch_idle_mode(IdleMode.listening.value)
    assert head._idle_mode == IdleMode.listening.value
    head.switch_idle_mode(IdleMode.breathing.value)
    assert head._idle_mode == IdleMode.breathing.value
