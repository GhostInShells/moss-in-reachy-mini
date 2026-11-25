"""FaceTracker multi-person / face_id unit tests.

Corresponds to visual-track-foundation Phase 1 acceptance:
- every detected face has a non-empty face_id
- the same face_id persists across frames
- two detections get different face_ids
- face_id stays the same when a visitor becomes known
- spatial-distance greedy matching
"""

import numpy as np

from reachy_node.vision.perceiver import FaceTracker


def _fid(i: int) -> str:
    return f"face_{i:04d}"


def _run_sequence(tracker, frames):
    """Run update on each frame, returning [face_id per det] for each frame."""
    per_frame = []
    for frame in frames:
        _summary, face_ids, _events = tracker.update(frame)
        per_frame.append(list(face_ids))
    return per_frame


# -- basic contract ----------------------------------------------------------

def test_every_face_gets_face_id():
    tracker = FaceTracker()
    dets = [
        (0.3, 0.3, _fid(1), False),
        (0.6, 0.4, _fid(2), False),
    ]
    _summary, face_ids, _events = tracker.update(dets)
    assert all(fid is not None for fid in face_ids)
    assert face_ids[0] != face_ids[1]


def test_same_face_keeps_face_id_across_frames():
    tracker = FaceTracker()
    fid = _fid(1)
    frames = [[(0.3, 0.3, fid, False)], [(0.32, 0.31, fid, False)], [(0.31, 0.30, fid, False)]]
    ids = _run_sequence(tracker, frames)
    assert ids[0][0] == ids[1][0] == ids[2][0]


def test_two_faces_get_distinct_stable_ids():
    tracker = FaceTracker()
    fa, fb = _fid(1), _fid(2)
    frames = [
        [(0.3, 0.3, fa, False), (0.6, 0.4, fb, False)],
        [(0.31, 0.30, fa, False), (0.61, 0.41, fb, False)],
    ]
    ids = _run_sequence(tracker, frames)
    assert ids[0][0] != ids[0][1]
    assert ids[0][0] == ids[1][0]
    assert ids[0][1] == ids[1][1]


# -- visitor → known keeps face_id ------------------------------------------

def test_visitor_becoming_known_keeps_face_id():
    tracker = FaceTracker()
    fid = _fid(1)
    # frame 0: stranger
    _s0, ids0, events0 = tracker.update([(0.3, 0.3, fid, False)])
    fid_before = ids0[0]
    assert fid_before == fid
    assert [e.type for e in events0] == ["face_started"]
    # frame 1: same face_id, now known
    _s1, ids1, events1 = tracker.update([(0.3, 0.3, fid, True)])
    assert ids1[0] == fid_before
    matched = [e for e in events1 if e.type == "face_identity_matched"]
    assert len(matched) == 1
    assert matched[0].face_id == fid_before
    assert matched[0].strong_identity_name == fid


# -- spatial-distance greedy matching ----------------------------------------

def test_spatial_greedy_matching():
    """After two people move slightly, they still match correctly by spatial distance, no ID swap."""
    tracker = FaceTracker(max_match_distance=0.15)
    fa, fb = _fid(1), _fid(2)
    frames = [
        [(0.30, 0.30, fa, False), (0.44, 0.30, fb, False)],
        [(0.31, 0.31, fa, False), (0.45, 0.31, fb, False)],
    ]
    ids = _run_sequence(tracker, frames)
    assert ids[0][0] == ids[1][0]
    assert ids[0][1] == ids[1][1]


def test_crossing_face_ids_stable_with_exact_match():
    """Phase 0 exact face_id matching ensures face_ids don't swap when people cross paths."""
    tracker = FaceTracker()
    fa, fb = _fid(1), _fid(2)
    frames = [
        [(0.30, 0.30, fa, False), (0.44, 0.30, fb, False)],
        [(0.44, 0.30, fa, False), (0.30, 0.30, fb, False)],
    ]
    ids = _run_sequence(tracker, frames)
    assert ids[0][0] == ids[1][0] == fa
    assert ids[0][1] == ids[1][1] == fb


def test_different_face_id_spatial_match():
    """When spatial positions are close but face_ids differ, use spatial greedy matching."""
    tracker = FaceTracker(max_match_distance=0.15)
    fa, fb = _fid(1), _fid(2)
    _s0, ids0, _e0 = tracker.update([(0.3, 0.3, fa, False)])
    # frame 1: fa disappears, fb appears at a nearby position → spatially matched to the same entry
    _s1, ids1, _e1 = tracker.update([(0.31, 0.30, fb, False)])
    assert ids1[0] == ids0[0]


def test_big_spatial_jump_gets_new_face_id():
    """Displacement beyond max_match_distance → treated as a new face, not matched to the old entry."""
    tracker = FaceTracker(max_match_distance=0.15)
    _s0, ids0, _e0 = tracker.update([(-0.5, 0.0, _fid(1), False)])
    _s1, ids1, _e1 = tracker.update([(0.3, 0.0, _fid(2), False)])
    assert ids1[0] != ids0[0]


# -- face_id format ---------------------------------------------------------

def test_face_id_preserved():
    """face_id is assigned by vision_infer; FaceTracker passes it through unmodified."""
    tracker = FaceTracker()
    fid = _fid(42)
    _s, ids, _e = tracker.update([(0.3, 0.3, fid, False)])
    assert ids[0] == fid


# -- lifecycle events -----------------------------------------------

def _types(events):
    return [e.type for e in events]


def test_face_started_on_new_entry():
    tracker = FaceTracker()
    fid = _fid(1)
    _s, ids, events = tracker.update([(0.3, 0.3, fid, False)])
    started = [e for e in events if e.type == "face_started"]
    assert len(started) == 1
    assert started[0].face_id == ids[0]
    assert started[0].strong_identity_name is None


def test_face_started_known_carries_identity():
    tracker = FaceTracker()
    fid = _fid(1)
    _s, _ids, events = tracker.update([(0.3, 0.3, fid, True)])
    started = [e for e in events if e.type == "face_started"]
    assert len(started) == 1
    assert started[0].strong_identity_name == fid


def test_temporarily_lost_then_reappeared():
    tracker = FaceTracker(lost_timeout=10.0)
    fid = _fid(1)
    _s, ids0, _e0 = tracker.update([(0.3, 0.3, fid, False)])
    # not seen this frame → temporarily_lost (only once on transition)
    _s1, _ids1, events1 = tracker.update([])
    lost = [e for e in events1 if e.type == "face_temporarily_lost"]
    assert len(lost) == 1 and lost[0].face_id == ids0[0]
    # one more missing frame doesn't re-emit
    _s2, _ids2, events2 = tracker.update([])
    assert "face_temporarily_lost" not in _types(events2)
    # back → reappeared, face_id unchanged
    _s3, ids3, events3 = tracker.update([(0.31, 0.30, fid, False)])
    reapp = [e for e in events3 if e.type == "face_reappeared"]
    assert len(reapp) == 1 and reapp[0].face_id == ids0[0]
    assert ids3[0] == ids0[0]


def test_face_ended_after_lost_timeout(monkeypatch):
    import reachy_node.vision.perceiver as pv
    t = {"now": 1000.0}
    monkeypatch.setattr(pv.time, "monotonic", lambda: t["now"])
    tracker = FaceTracker(lost_timeout=1.0)
    fid = _fid(1)
    _s, ids0, _e0 = tracker.update([(0.3, 0.3, fid, False)])
    # first unseen frame after lost_timeout → ended
    t["now"] += 2.0
    _s1, _ids1, events1 = tracker.update([])
    ended = [e for e in events1 if e.type == "face_ended"]
    assert len(ended) == 1 and ended[0].face_id == ids0[0]
    # removed: no longer appears in the snapshot
    assert ids0[0] not in tracker.lifecycle_snapshot()


def test_lifecycle_snapshot_reflects_state():
    tracker = FaceTracker(lost_timeout=10.0)
    fid = _fid(1)
    _s, ids0, _e0 = tracker.update([(0.3, 0.3, fid, True)])
    snap = tracker.lifecycle_snapshot()
    assert snap[ids0[0]]["state"] == "visible"
    assert snap[ids0[0]]["display_label"] == fid
    assert snap[ids0[0]]["is_known"] is True
    assert snap[ids0[0]]["first_seen"] == snap[ids0[0]]["last_seen"]
    # one lost frame → temporarily_lost
    tracker.update([])
    assert tracker.lifecycle_snapshot()[ids0[0]]["state"] == "temporarily_lost"
