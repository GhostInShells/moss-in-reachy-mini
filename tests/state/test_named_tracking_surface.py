"""The named-tracking command surface must match the actual capability.

Daemon tracking can only follow the most recent face, and when vision is off there is no servo
either; if ``start_tracking_face`` were still registered in these cases, the model would call it
and half-succeed while nothing visibly follows anyone in the field.
"""

import asyncio
from types import SimpleNamespace

import pytest

from reachy_node.components.head import Head
from reachy_node.components.head_tracker import NullHeadTracker
from reachy_node.state.waken import WakenState


def _head() -> Head:
    head = Head.__new__(Head)
    head.logger = None
    head._head_tracker = NullHeadTracker()
    head._perceiver = None
    head._idle_mode = "breathing"
    head._last_idle_mode = "hold"
    head._idle_mode_changed = asyncio.Event()
    head._loop = None
    head._current_body_yaw = 0.0
    return head


@pytest.mark.asyncio
async def test_named_tracking_is_rejected_without_visual_servo():
    head = _head()
    with pytest.raises(ValueError, match="does not support named tracking"):
        await head.start_tracking_face("Alice")
    # stop is idempotent cleanup: does nothing without a servo, and must not raise.
    await head.stop_tracking_face()


def _waken(named_tracking: bool, emotions_available: bool = True) -> WakenState:
    body = SimpleNamespace(
        dance=lambda: None,
        emotion=lambda: None,
        dance_docstring="",
        emotion_docstring="",
        emotions_available=emotions_available,
    )
    head = SimpleNamespace(
        set_idle=lambda **_: None,
        move=lambda **_: None,
        reset=lambda **_: None,
        can_see=lambda **_: None,
        tracking_status=lambda **_: None,
        start_tracking_face=lambda **_: None,
        stop_tracking_face=lambda **_: None,
    )
    antennas = SimpleNamespace(move=lambda **_: None, reset=lambda **_: None)
    music = SimpleNamespace(
        download_music=lambda **_: None,
        play_music=lambda **_: None,
        choreograph=lambda **_: None,
        search_music=lambda **_: None,
        pause_music=lambda **_: None,
        resume_music=lambda **_: None,
        stop_music=lambda **_: None,
    )
    return WakenState(
        mini=SimpleNamespace(),
        head_tracker=NullHeadTracker(),
        perceiver=None,
        body=body,
        head=head,
        antennas=antennas,
        music=music,
        named_tracking=named_tracking,
    )


def test_tracking_commands_registered_only_for_visual_servo():
    assert {"start_tracking_face", "stop_tracking_face"} <= set(_waken(True).own_commands())


def test_missing_external_assets_do_not_advertise_unusable_expressions():
    commands = _waken(True, emotions_available=False).own_commands()
    assert 'emotion' not in commands
    assert 'emoji' not in commands
    assert 'dance' in commands


def test_daemon_and_off_modes_expose_no_named_tracking_commands():
    commands = _waken(False).own_commands()
    assert "start_tracking_face" not in commands
    assert "stop_tracking_face" not in commands
    # the see-person capability remains: can_see is still meaningful when the frame has detections.
    assert "can_see" in commands
