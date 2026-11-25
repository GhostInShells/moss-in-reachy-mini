"""T7 thinking-pose unit tests: ThinkingMove output is distinguishable + Head's event-interruptible on_idle."""
import asyncio
import logging

import numpy as np
import pytest

from reachy_node.components.head import Head, IdleMode
from reachy_node.moves.head_move import BreathingMove, ThinkingMove, ListeningMove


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


def test_thinking_move_distinct_from_listening_and_breathing():
    thinking = ThinkingMove(np.eye(4), (0.0, 0.0))
    listening = ListeningMove(np.eye(4), (0.0, 0.0))
    breathing = BreathingMove(np.eye(4), (0.0, 0.0))

    assert thinking.duration == float("inf")

    tp, ta, _ = thinking.evaluate(2.0)
    lp, la, _ = listening.evaluate(2.0)
    bp, ba, _ = breathing.evaluate(2.0)

    # thinking: tilt head (roll≈-16°), listening: slight head lift (z>0), breathing: gentle bob
    assert abs(tp[0, 1]) > 0.01  # non-zero roll component = head tilt
    # thinking roll magnitude clearly exceeds breathing's tiny deflection
    assert abs(tp[0, 1]) > abs(bp[0, 1]) * 5
    assert abs(lp[0, 1]) < 1e-6  # listening does not tilt
    assert lp[2, 3] > 0.0        # listening lifts slightly
    assert abs(tp[2, 3]) < 1e-6  # thinking does not lift

    # antenna angle: listening ≈40° upright, thinking ≈25° mid angle
    assert abs(np.rad2deg(la[0])) > 35
    assert 20 < abs(np.rad2deg(ta[0])) < 30

    # thinking's antenna slow-wave frequency < breathing
    assert thinking.wave_frequency < breathing.antenna_frequency

    # steady state: pose unchanged after long time (not a periodic animation, a hold)
    tp2, _, _ = thinking.evaluate(7.0)
    assert abs(tp[0, 1] - tp2[0, 1]) < 1e-9


@pytest.mark.asyncio
async def test_on_idle_switches_to_thinking_and_back():
    mini = _FakeMini()
    head = _make_head(mini)
    task = asyncio.create_task(head.on_idle())
    try:
        await _wait_for(lambda: any(isinstance(m, BreathingMove) for m in mini.played))

        head.switch_idle_mode(IdleMode.thinking.value)
        await _wait_for(lambda: any(isinstance(m, ThinkingMove) for m in mini.played))
        assert head._idle_mode == IdleMode.thinking.value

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
async def test_set_idle_thinking():
    mini = _FakeMini()
    head = _make_head(mini)
    task = asyncio.create_task(head.on_idle())
    try:
        await _wait_for(lambda: head._loop is not None)
        await head.set_idle(IdleMode.thinking.value)
        await _wait_for(lambda: head._idle_mode == IdleMode.thinking.value)
        await head.set_idle(IdleMode.breathing.value)
        await _wait_for(lambda: head._idle_mode == IdleMode.breathing.value)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


def test_set_idle_to_thinking_from_other_modes():
    head = _make_head(_FakeMini())

    head._idle_mode = IdleMode.listening.value
    head.switch_idle_mode(IdleMode.thinking.value)
    assert head._idle_mode == IdleMode.thinking.value

    head._idle_mode = IdleMode.head_tracking.value
    head.switch_idle_mode(IdleMode.thinking.value)
    assert head._idle_mode == IdleMode.thinking.value

    head._idle_mode = IdleMode.hold.value
    head.switch_idle_mode(IdleMode.thinking.value)
    assert head._idle_mode == IdleMode.thinking.value

    head.switch_idle_mode(IdleMode.breathing.value)
    assert head._idle_mode == IdleMode.breathing.value
