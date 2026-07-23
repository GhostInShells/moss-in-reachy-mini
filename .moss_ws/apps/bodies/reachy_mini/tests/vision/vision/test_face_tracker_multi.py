"""FaceTracker 多人 / face_id 单测。

对应 visual-track-foundation Phase 1 验收：
- 每个检测到的人脸有非空 face_id
- 同一 face_id 跨帧保持
- 两个检测得到不同 face_id
- visitor 变 known 后 face_id 不变
- 空间距离贪心匹配
"""

import numpy as np

from vision.perceiver import FaceTracker


def _fid(i: int) -> str:
    return f"face_{i:04d}"


def _run_sequence(tracker, frames):
    """对每帧运行 update，返回每帧 [face_id per det]。"""
    per_frame = []
    for frame in frames:
        _summary, face_ids, _events = tracker.update(frame)
        per_frame.append(list(face_ids))
    return per_frame


# -- 基本契约 ----------------------------------------------------------------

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


# -- visitor → known 不变 face_id -------------------------------------------

def test_visitor_becoming_known_keeps_face_id():
    tracker = FaceTracker()
    fid = _fid(1)
    # 帧0：陌生人
    _s0, ids0, events0 = tracker.update([(0.3, 0.3, fid, False)])
    fid_before = ids0[0]
    assert fid_before == fid
    assert [e.type for e in events0] == ["face_started"]
    # 帧1：同一 face_id，变为已知
    _s1, ids1, events1 = tracker.update([(0.3, 0.3, fid, True)])
    assert ids1[0] == fid_before
    matched = [e for e in events1 if e.type == "face_identity_matched"]
    assert len(matched) == 1
    assert matched[0].face_id == fid_before
    assert matched[0].strong_identity_name == fid


# -- 空间距离贪心匹配 --------------------------------------------------------

def test_spatial_greedy_matching():
    """两人轻微移动后仍按空间距离正确匹配，不换号。"""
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
    """Phase 0 face_id 精确匹配保证交叉走动时 face_id 不互换。"""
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
    """空间位置相近但 face_id 不同时走空间贪心匹配。"""
    tracker = FaceTracker(max_match_distance=0.15)
    fa, fb = _fid(1), _fid(2)
    _s0, ids0, _e0 = tracker.update([(0.3, 0.3, fa, False)])
    # 帧1：fa 消失，fb 出现在相近位置 → 空间匹配到同一 entry
    _s1, ids1, _e1 = tracker.update([(0.31, 0.30, fb, False)])
    assert ids1[0] == ids0[0]


def test_big_spatial_jump_gets_new_face_id():
    """位移超出 max_match_distance → 视为新 face，不匹配旧 entry。"""
    tracker = FaceTracker(max_match_distance=0.15)
    _s0, ids0, _e0 = tracker.update([(-0.5, 0.0, _fid(1), False)])
    _s1, ids1, _e1 = tracker.update([(0.3, 0.0, _fid(2), False)])
    assert ids1[0] != ids0[0]


# -- face_id 格式 ----------------------------------------------------------

def test_face_id_preserved():
    """face_id 由 vision_infer 分配，FaceTracker 透传不修改。"""
    tracker = FaceTracker()
    fid = _fid(42)
    _s, ids, _e = tracker.update([(0.3, 0.3, fid, False)])
    assert ids[0] == fid


# -- 生命周期事件 --------------------------------------------------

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
    # 本帧没看到 → temporarily_lost（仅转换时一次）
    _s1, _ids1, events1 = tracker.update([])
    lost = [e for e in events1 if e.type == "face_temporarily_lost"]
    assert len(lost) == 1 and lost[0].face_id == ids0[0]
    # 再缺一帧不重复发
    _s2, _ids2, events2 = tracker.update([])
    assert "face_temporarily_lost" not in _types(events2)
    # 回来 → reappeared，face_id 不变
    _s3, ids3, events3 = tracker.update([(0.31, 0.30, fid, False)])
    reapp = [e for e in events3 if e.type == "face_reappeared"]
    assert len(reapp) == 1 and reapp[0].face_id == ids0[0]
    assert ids3[0] == ids0[0]


def test_face_ended_after_lost_timeout(monkeypatch):
    import vision.perceiver as pv
    t = {"now": 1000.0}
    monkeypatch.setattr(pv.time, "monotonic", lambda: t["now"])
    tracker = FaceTracker(lost_timeout=1.0)
    fid = _fid(1)
    _s, ids0, _e0 = tracker.update([(0.3, 0.3, fid, False)])
    # 超过 lost_timeout 后下一帧未见 → ended
    t["now"] += 2.0
    _s1, _ids1, events1 = tracker.update([])
    ended = [e for e in events1 if e.type == "face_ended"]
    assert len(ended) == 1 and ended[0].face_id == ids0[0]
    # 已删除：不再出现在快照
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
    # 丢一帧 → temporarily_lost
    tracker.update([])
    assert tracker.lifecycle_snapshot()[ids0[0]]["state"] == "temporarily_lost"
