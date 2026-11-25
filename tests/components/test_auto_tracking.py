"""Idle acquisition, neutral handoff, cancellation and independent channel surfaces."""
import asyncio
import logging
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from ghoshell_moss import PyChannel
from reachy_node.components.head import Head, IdleMode
from reachy_node.components.head_tracker import HeadTracker
from reachy_node.moss import MossInReachyMini
from reachy_node.vision.models import Perception, Position
from reachy_node.state.waken import WakenState
from reachy_mini.utils import create_head_pose


def snapshot(*faces):
    return Perception(np.zeros((120, 160, 3), dtype=np.uint8), list(faces), time.monotonic(), 1)


def face(fid, size=40):
    return Position(np.array([10, 10, 10 + size, 10 + size]), np.array([0.5, 0.5]), face_id=fid)


def test_auto_tracking_selects_visible_face_and_keeps_it_sticky():
    tracker = HeadTracker(None, None)
    tracker.enable_auto_tracking()
    tracker._select_auto_target(snapshot(face('small', 20), face('large', 50)))
    assert tracker.face_id == 'large'
    tracker._select_auto_target(snapshot(face('small', 100), face('large', 50)))
    assert tracker.face_id == 'large'
    tracker._last_face_seen_at = time.monotonic() - 3
    tracker._select_auto_target(snapshot(face('replacement')))
    assert tracker.face_id == 'replacement'


def test_named_tracking_does_not_switch_to_another_person():
    tracker = HeadTracker(None, None)
    tracker.set_target_face_id('Alice', 'person-alice')
    tracker._select_auto_target(snapshot(face('Bob')))
    assert tracker.face_id == 'Alice'


class Mini:
    def __init__(self):
        self.moves = []
        self.async_play_move = AsyncMock(side_effect=self.play)

    async def play(self, move):
        self.moves.append(move)
        await asyncio.sleep(0.01)

    def get_current_head_pose(self):
        return np.eye(4)


@pytest.mark.asyncio
async def test_tracking_is_cancelled_and_neutral_before_action_then_resumes():
    mini = Mini()
    tracker = HeadTracker(mini, None)
    tracker.enable_auto_tracking()
    head = Head(mini, tracker, None)
    head.switch_idle_mode('head_tracking')
    exited = asyncio.Event()

    async def tracking():
        try:
            await asyncio.Future()
        finally:
            await asyncio.sleep(0.01)
            exited.set()

    head._mode_task = asyncio.create_task(tracking())
    await asyncio.sleep(0)
    async with head.idle_yielded():
        assert exited.is_set()
        assert len(mini.moves) == 1
        np.testing.assert_allclose(mini.moves[0].target_pose, np.eye(4))
        assert head.idle_mode() == 'hold'
        assert (await head.tracking_status())['motion_active']
    assert head.idle_mode() == 'head_tracking'
    assert (await head.tracking_status())['tracking_policy'] == 'auto'


@pytest.mark.asyncio
async def test_concurrent_actions_serialize_and_defer_idle_changes():
    mini = Mini()
    head = Head(mini, None, None)
    head.switch_idle_mode('breathing')
    entered = asyncio.Event()
    release = asyncio.Event()
    order = []

    async def first():
        async with head.idle_yielded():
            order.append('first')
            entered.set()
            await release.wait()

    async def second():
        async with head.idle_yielded():
            order.append('second')

    first_task = asyncio.create_task(first())
    await entered.wait()
    second_task = asyncio.create_task(second())
    await head.set_idle('thinking')
    await asyncio.sleep(0)
    assert order == ['first']
    assert head.idle_mode() == 'hold'
    release.set()
    await asyncio.gather(first_task, second_task)
    assert order == ['first', 'second']
    assert head.idle_mode() == 'thinking'


@pytest.mark.asyncio
async def test_action_cancellation_releases_motor_guard():
    mini = Mini()
    head = Head(mini, None, None)
    head.switch_idle_mode('breathing')
    entered = asyncio.Event()

    async def action():
        async with head.idle_yielded():
            entered.set()
            await asyncio.Future()

    task = asyncio.create_task(action())
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    async with head.idle_yielded():
        assert head.idle_mode() == 'hold'
    assert head.idle_mode() == 'breathing'


def test_primary_channels_are_siblings_and_body_keeps_only_motion():
    controller = MossInReachyMini(
        mini=None, head=None, waken=None, asleep=None,
        vision=SimpleNamespace(as_channel=lambda: PyChannel(name='vision')),
        sound=SimpleNamespace(as_channel=lambda: PyChannel(name='sound')),
        video_recorder=SimpleNamespace(as_channel=lambda: PyChannel(name='video_recorder')),
    )
    # Replace only the motion assembly; inspect the real attach_to registration.
    controller.as_channel = lambda channel: channel
    root = controller.attach_to(PyChannel(name='reachy_mini'))
    children = root.main_state().get_children()
    assert set(children) == {'vision', 'body', 'sound', 'video_recorder'}
    assert not children['body'].main_state().get_children()


def test_local_detector_scales_boxes_without_claiming_identity():
    from reachy_node.vision.local_detector import LocalFaceDetector

    class Detector:
        def detect(self, frame):
            assert frame.shape == (320, 640, 3)
            return [SimpleNamespace(bbox=(10, 20, 30, 40))]

    detector = LocalFaceDetector(Detector())
    result = detector.detect(np.zeros((640, 1280, 3), dtype=np.uint8))
    assert result['faces'][0]['bbox'] == [20, 40, 80, 120]
    assert 'name' not in result['faces'][0]
    assert result['gesture'] == []


@pytest.mark.asyncio
async def test_stale_camera_snapshot_never_drives_motors():
    from unittest.mock import MagicMock
    mini = MagicMock()
    stale = snapshot(face('old'))
    stale.timestamp = time.monotonic() - 5
    tracker = HeadTracker(mini, SimpleNamespace(get_latest=lambda: stale))
    tracker.enable_auto_tracking()
    task = asyncio.create_task(tracker.run())
    await asyncio.sleep(0.08)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    mini.set_target.assert_not_called()


@pytest.mark.asyncio
async def test_status_does_not_claim_connection_when_daemon_reports_motor_error():
    from reachy_node.entrypoint import make_root

    daemon = SimpleNamespace(status=lambda: {'state': 'error', 'error': 'Motor communication error'})
    root = make_root(simulated=False, daemon_api=daemon)
    command = root.main_state().own_commands()['status']
    # Invoke the same function used by the registered PyCommand.
    result = await command()
    assert 'hardware unavailable' in result
    assert 'Motor communication error' in result


@pytest.mark.asyncio
async def test_command_batch_hold_returns_to_neutral_and_auto_tracking_without_a_face():
    """Model-issued hold must not stick after its final tilted-head command."""
    mini = Mini()
    pose = create_head_pose(yaw=25, z=20)
    mini.get_current_head_pose = lambda: pose.copy()

    async def play(move):
        nonlocal pose
        mini.moves.append(move)
        await asyncio.sleep(0.01)
        pose = move.target_pose.copy()

    mini.async_play_move.side_effect = play
    tracker = HeadTracker(mini, SimpleNamespace(get_latest=lambda: snapshot()))
    head = Head(mini, tracker, None)
    await head.start_tracking_face()
    await head.set_idle('hold')
    await head.move(yaw=30, z=20, body_yaw=15)
    assert head.idle_mode() == 'hold'
    assert head._current_body_yaw == 15

    # The framework re-enters WakenState.on_idle when the command queue drains.
    state = WakenState.__new__(WakenState)
    state._head, state._head_tracker = head, tracker
    state.logger = logging.getLogger('test-idle')
    idle = asyncio.create_task(state.on_idle())
    try:
        async with asyncio.timeout(1):
            while not np.allclose(pose, np.eye(4)):
                await asyncio.sleep(0.005)
        assert head.idle_mode() == 'head_tracking'
        assert tracker._auto_select
        assert not tracker.face_id  # Neutral return does not depend on detection.
        assert mini.moves[-1].target_body_yaw == 0
        assert head._current_body_yaw == 0
    finally:
        idle.cancel()
        with pytest.raises(asyncio.CancelledError):
            await idle


@pytest.mark.asyncio
async def test_idle_restore_preserves_named_target_and_explicit_stop():
    tracker = HeadTracker(None, None)
    visible = snapshot(Position(
        np.array([10, 10, 50, 50]), np.array([.5, .5]),
        face_id='Alice', display_label='Alice',
    ))
    head = Head(Mini(), tracker, SimpleNamespace(get_latest=lambda: visible))
    await head.start_tracking_face('Alice')
    await head.set_idle('hold')
    head.restore_idle_tracking()
    assert head.idle_mode() == 'head_tracking'
    assert tracker.face_id == 'Alice'
    assert not tracker._auto_select
    await head.stop_tracking_face()
    head.restore_idle_tracking()
    assert head.idle_mode() == 'breathing'
    assert not tracker.face_id


@pytest.mark.asyncio
async def test_camera_stall_after_face_loss_returns_full_pose_to_neutral():
    from unittest.mock import MagicMock

    mini = MagicMock()
    pose = create_head_pose(z=30, yaw=20)
    mini.get_current_head_pose.side_effect = lambda: pose.copy()

    def apply(*, head):
        nonlocal pose
        pose = head.copy()

    mini.set_target.side_effect = apply
    stale = snapshot()
    stale.timestamp = time.monotonic() - 5
    tracker = HeadTracker(mini, SimpleNamespace(get_latest=lambda: stale))
    tracker.enable_auto_tracking()
    tracker._face_id = 'lost'
    tracker._last_face_seen_at = time.monotonic() - 4
    tracker._reference_pos = pose[:3, 3].copy()
    task = asyncio.create_task(tracker.run())
    try:
        async with asyncio.timeout(1):
            while not np.allclose(pose, np.eye(4), atol=1e-4):
                await asyncio.sleep(0.005)
        mini.look_at_image.assert_not_called()
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


def test_neutral_return_clears_neck_translation_even_below_tracking_deadband():
    from unittest.mock import MagicMock

    mini = MagicMock()
    mini.get_current_head_pose.return_value = create_head_pose(z=30)
    tracker = HeadTracker(mini, None)
    tracker._reference_pos = np.array([0., 0., .03])
    tracker._apply_offsets_interpolated([0., 0., 0., 0., 0., 0.])
    np.testing.assert_allclose(mini.set_target.call_args.kwargs['head'], np.eye(4))
