import numpy as np
import pytest

from reachy_node.vision.models import Perception, Position
from reachy_node.components.head import Head


def _pos(name: str, face_id: str = "face_1") -> Position:
    return Position(
        bbox=np.array([0.0, 0.0, 10.0, 10.0], dtype=np.float32),
        center=np.array([5.0, 5.0], dtype=np.float32),
        face_id=face_id,
        display_label=name,
    )


def _perception(positions: list[Position]) -> Perception:
    return Perception(
        image=np.zeros((8, 8, 3), dtype=np.uint8),
        positions=positions,
        timestamp=0.0,
        version=1,
    )


class _FakePerceiver:
    def __init__(self, perception):
        self._perception = perception

    def get_latest(self):
        return self._perception


def _make_head(perception):
    """Bypass __init__, wiring only the _perceiver that can_see needs."""
    head = Head.__new__(Head)
    head._perceiver = _FakePerceiver(perception)
    return head


@pytest.mark.asyncio
async def test_can_see_true_when_person_in_frame():
    head = _make_head(_perception([_pos("Alice")]))
    assert await head.can_see("Alice") is True


@pytest.mark.asyncio
async def test_can_see_false_when_person_absent():
    head = _make_head(_perception([_pos("Alice")]))
    assert await head.can_see("Bob") is False


@pytest.mark.asyncio
async def test_can_see_false_on_empty_frame():
    head = _make_head(_perception([]))
    assert await head.can_see("Alice") is False


@pytest.mark.asyncio
async def test_can_see_false_when_no_perception():
    head = _make_head(None)
    assert await head.can_see("Alice") is False


@pytest.mark.asyncio
async def test_can_see_matches_stranger_by_visitor_label():
    head = _make_head(_perception([_pos("visitor_0", face_id="face_9")]))
    assert await head.can_see("visitor_0") is True
