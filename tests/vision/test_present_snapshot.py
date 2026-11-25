"""present_snapshot unit tests — aggregate the perceiver's latest frame into "who is in the current picture".

Strong identities are deduplicated into present by person_id (falling back to name when missing);
the remaining faces are counted as strangers. Used by the console roster to distinguish present/away.
"""

import numpy as np

from reachy_node.vision.models import Perception, Position
from reachy_node.vision.stream_server import present_snapshot


class _FakePerceiver:
    def __init__(self, perception):
        self._p = perception

    def get_latest(self):
        return self._p


def _perception(positions):
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    return Perception(image=img, positions=positions, timestamp=0.0, version=0)


def _pos(name, *, known, person_id=None):
    return Position(
        bbox=np.array([0, 0, 10, 10], dtype=np.float32),
        center=np.array([0.0, 0.0], dtype=np.float32),
        display_label=name,
        strong_identity_name=name if known else None,
        is_strong_identity=known,
        person_id=person_id,
    )


def test_no_perception_returns_empty():
    assert present_snapshot(_FakePerceiver(None)) == {"present": [], "strangers": 0}


def test_known_and_strangers():
    snap = present_snapshot(
        _FakePerceiver(
            _perception(
                [
                    _pos("Alice", known=True, person_id="p1"),
                    _pos("visitor_3", known=False),
                    _pos("visitor_7", known=False),
                ]
            )
        )
    )
    assert snap == {
        "present": [{"name": "Alice", "person_id": "p1"}],
        "strangers": 2,
    }


def test_dedup_by_person_id():
    snap = present_snapshot(
        _FakePerceiver(
            _perception(
                [
                    _pos("Alice", known=True, person_id="p1"),
                    _pos("Alice", known=True, person_id="p1"),
                ]
            )
        )
    )
    assert snap["present"] == [{"name": "Alice", "person_id": "p1"}]
    assert snap["strangers"] == 0


def test_dedup_fallback_to_name_when_no_person_id():
    snap = present_snapshot(
        _FakePerceiver(
            _perception(
                [
                    _pos("Bob", known=True),
                    _pos("Bob", known=True),
                ]
            )
        )
    )
    assert snap["present"] == [{"name": "Bob", "person_id": None}]
    assert snap["strangers"] == 0


def test_empty_positions():
    assert present_snapshot(_FakePerceiver(_perception([]))) == {
        "present": [],
        "strangers": 0,
    }
