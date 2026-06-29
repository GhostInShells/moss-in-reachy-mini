"""FaceTracker 多人 / track_id / embedding tiebreak 单测。

对应 visual-track-foundation Phase 1 验收：
- 每个检测到的人脸有非空 track_id
- 同一空间人脸跨帧保持 track_id
- 两个检测得到不同 track_id
- visitor 变 known 后 track_id 不变
- 两人交叉走动时 embedding tiebreak 减少 ID 互换（vs 纯空间基线）
- embedding 缺失退化为纯空间匹配
"""

import numpy as np

from framework.vision.perceiver import FaceTracker


def _emb(i: int, dim: int = 512) -> np.ndarray:
    """构造正交单位向量作为人脸 embedding（已 L2 归一化）。"""
    v = np.zeros(dim, dtype=np.float32)
    v[i] = 1.0
    return v


def _run_sequence(tracker, frames):
    """对每帧运行 update，返回每帧 [track_id per det]。"""
    per_frame = []
    for frame in frames:
        _summary, _names, track_ids, _events = tracker.update(frame)
        per_frame.append(list(track_ids))
    return per_frame


# -- 基本契约 ----------------------------------------------------------------

def test_every_face_gets_track_id():
    tracker = FaceTracker()
    dets = [
        (0.3, 0.3, None, _emb(0)),
        (0.6, 0.4, None, _emb(1)),
    ]
    _summary, _names, track_ids, _events = tracker.update(dets)
    assert all(tid is not None for tid in track_ids)
    assert track_ids[0] != track_ids[1]


def test_same_face_keeps_track_id_across_frames():
    tracker = FaceTracker()
    emb = _emb(0)
    frames = [[(0.3, 0.3, None, emb)], [(0.32, 0.31, None, emb)], [(0.31, 0.30, None, emb)]]
    ids = _run_sequence(tracker, frames)
    assert ids[0][0] == ids[1][0] == ids[2][0]


def test_two_faces_get_distinct_stable_ids():
    tracker = FaceTracker()
    emb_a, emb_b = _emb(0), _emb(1)
    frames = [
        [(0.3, 0.3, None, emb_a), (0.6, 0.4, None, emb_b)],
        [(0.31, 0.30, None, emb_a), (0.61, 0.41, None, emb_b)],
    ]
    ids = _run_sequence(tracker, frames)
    # 两帧各自两人 ID 不同
    assert ids[0][0] != ids[0][1]
    # 跨帧同一人 ID 不变
    assert ids[0][0] == ids[1][0]
    assert ids[0][1] == ids[1][1]


# -- visitor → known 不变 track_id -------------------------------------------

def test_visitor_becoming_known_keeps_track_id():
    tracker = FaceTracker()
    emb = _emb(0)
    # 帧0：陌生人
    _s0, names0, ids0, events0 = tracker.update([(0.3, 0.3, None, emb)])
    assert names0[0].startswith("visitor_")
    tid_before = ids0[0]
    assert [e.type for e in events0] == ["track_started"]
    # 帧1：同一位置同一外观，识别为 Alice
    _s1, names1, ids1, events1 = tracker.update([(0.3, 0.3, "Alice", emb)])
    assert names1[0] == "Alice"
    assert ids1[0] == tid_before  # track_id 不变
    matched = [e for e in events1 if e.type == "track_identity_matched"]
    assert len(matched) == 1
    assert matched[0].track_id == tid_before
    assert matched[0].strong_identity_name == "Alice"


# -- 多人交叉：embedding tiebreak 防 swap ------------------------------------

def _crossing_frames(emb_a, emb_b):
    """两人交叉走动：A 从 0.30→0.44，B 从 0.44→0.30（位置交换）。"""
    return [
        [(0.30, 0.30, None, emb_a), (0.44, 0.30, None, emb_b)],
        [(0.44, 0.30, None, emb_a), (0.30, 0.30, None, emb_b)],
    ]


def test_crossing_with_embedding_tiebreak_no_swap():
    """有 embedding 时，交叉后 A 的 track 仍跟着 embA。"""
    tracker = FaceTracker(w_space=0.7)
    frames = _crossing_frames(_emb(0), _emb(1))
    ids = _run_sequence(tracker, frames)
    # 帧0：det0(embA)→ida, det1(embB)→idb
    ida, idb = ids[0][0], ids[0][1]
    # 帧1：det0 仍是 embA → 应保持 ida；det1 仍是 embB → 应保持 idb
    assert ids[1][0] == ida, "embA 的 track 在交叉后应跟随 embA，不应互换"
    assert ids[1][1] == idb, "embB 的 track 在交叉后应跟随 embB，不应互换"


def test_crossing_without_embedding_swaps():
    """无 embedding（纯空间）时，交叉会导致 ID 互换——作为 tieback 的对照基线。"""
    tracker = FaceTracker()
    frames = _crossing_frames(None, None)
    ids = _run_sequence(tracker, frames)
    ida, idb = ids[0][0], ids[0][1]
    # 纯空间：A_entry(0.30) 匹配到移过来的 B_det(0.30) → 互换
    assert ids[1][0] == idb, "纯空间基线下交叉应发生 ID 互换"
    assert ids[1][1] == ida


def test_missing_embedding_degrades_to_pure_spatial():
    """单边 embedding 缺失时该对退化为纯空间（不报错）。"""
    tracker = FaceTracker(w_space=0.7)
    # 帧0：A 有 emb，B 无 emb
    _s, _n, ids0, _m = tracker.update([(0.30, 0.30, None, _emb(0)), (0.44, 0.30, None, None)])
    assert ids0[0] is not None and ids0[1] is not None
    assert ids0[0] != ids0[1]
    # 帧1：轻微移动，仍能匹配（纯空间路径）
    _s2, _n2, ids1, _m2 = tracker.update([(0.31, 0.30, None, _emb(0)), (0.45, 0.30, None, None)])
    assert ids1[0] == ids0[0]
    assert ids1[1] == ids0[1]


# -- track_id 格式 ----------------------------------------------------------

def test_track_id_format():
    tracker = FaceTracker()
    _s, _n, ids, _m = tracker.update([(0.3, 0.3, None, _emb(0))])
    assert ids[0] is not None
    assert ids[0].startswith("track_")


# -- 生命周期事件（Phase 2）--------------------------------------------------

def _types(events):
    return [e.type for e in events]


def test_track_started_on_new_entry():
    tracker = FaceTracker()
    _s, _n, ids, events = tracker.update([(0.3, 0.3, None, _emb(0))])
    started = [e for e in events if e.type == "track_started"]
    assert len(started) == 1
    assert started[0].track_id == ids[0]
    assert started[0].strong_identity_name is None  # 陌生人


def test_track_started_known_carries_identity():
    tracker = FaceTracker()
    _s, _n, _ids, events = tracker.update([(0.3, 0.3, "Alice", _emb(0))])
    started = [e for e in events if e.type == "track_started"]
    assert len(started) == 1
    assert started[0].strong_identity_name == "Alice"


def test_temporarily_lost_then_reappeared():
    tracker = FaceTracker(lost_timeout=10.0)
    emb = _emb(0)
    _s, _n, ids0, _e0 = tracker.update([(0.3, 0.3, None, emb)])
    tid = ids0[0]
    # 本帧没看到 → temporarily_lost（仅转换时一次）
    _s1, _n1, _ids1, events1 = tracker.update([])
    lost = [e for e in events1 if e.type == "track_temporarily_lost"]
    assert len(lost) == 1 and lost[0].track_id == tid
    # 再缺一帧不重复发
    _s2, _n2, _ids2, events2 = tracker.update([])
    assert "track_temporarily_lost" not in _types(events2)
    # 回来 → reappeared，track_id 不变
    _s3, _n3, ids3, events3 = tracker.update([(0.31, 0.30, None, emb)])
    reapp = [e for e in events3 if e.type == "track_reappeared"]
    assert len(reapp) == 1 and reapp[0].track_id == tid
    assert ids3[0] == tid


def test_track_ended_after_lost_timeout(monkeypatch):
    import framework.vision.perceiver as pv
    t = {"now": 1000.0}
    monkeypatch.setattr(pv.time, "monotonic", lambda: t["now"])
    tracker = FaceTracker(lost_timeout=1.0)
    _s, _n, ids0, _e0 = tracker.update([(0.3, 0.3, None, _emb(0))])
    tid = ids0[0]
    # 超过 lost_timeout 后下一帧未见 → ended
    t["now"] += 2.0
    _s1, _n1, _ids1, events1 = tracker.update([])
    ended = [e for e in events1 if e.type == "track_ended"]
    assert len(ended) == 1 and ended[0].track_id == tid
    # 已删除：不再出现在快照
    assert tid not in tracker.lifecycle_snapshot()


def test_lifecycle_snapshot_reflects_state():
    tracker = FaceTracker(lost_timeout=10.0)
    emb = _emb(0)
    _s, _n, ids0, _e0 = tracker.update([(0.3, 0.3, "Alice", emb)])
    tid = ids0[0]
    snap = tracker.lifecycle_snapshot()
    assert snap[tid]["state"] == "visible"
    assert snap[tid]["display_label"] == "Alice"
    assert snap[tid]["is_known"] is True
    assert snap[tid]["first_seen"] == snap[tid]["last_seen"]
    # 丢一帧 → temporarily_lost
    tracker.update([])
    assert tracker.lifecycle_snapshot()[tid]["state"] == "temporarily_lost"

# -- Phase 2b: 外观救援（移动超出空间门时用 embedding 保号） -------------------

def test_big_spatial_jump_same_embedding_keeps_track_id():
    """人一动帧间位移超过 max_dist，但 embedding 相同 → 救回原 track_id，不跳号。"""
    tracker = FaceTracker(max_match_distance=0.15)
    emb = _emb(0)
    # 0.8 的位移远超 max_dist=0.15；纯空间会判新人
    frames = [[(-0.5, 0.0, None, emb)], [(0.3, 0.0, None, emb)]]
    ids = _run_sequence(tracker, frames)
    assert ids[0][0] == ids[1][0]


def test_big_spatial_jump_different_embedding_gets_new_track_id():
    """位移超出空间门且 embedding 不同 → 视为新人，分配新 track_id（不误救援）。"""
    tracker = FaceTracker(max_match_distance=0.15)
    frames = [[(-0.5, 0.0, None, _emb(0))], [(0.3, 0.0, None, _emb(1))]]
    ids = _run_sequence(tracker, frames)
    assert ids[0][0] != ids[1][0]


# -- Phase 3a: 离场画廊（出画面几秒回来，embedding 认回原编号） ----------------

def test_gallery_revives_track_id_after_leaving_frame(monkeypatch):
    """陌生人出画面被剔除 → TTL 内回来 → 复活原 track_id（visitor 编号不跳）。"""
    import framework.vision.perceiver as pv
    t = {"now": 1000.0}
    monkeypatch.setattr(pv.time, "monotonic", lambda: t["now"])
    tracker = FaceTracker(lost_timeout=1.0, gallery_ttl=60.0)
    emb = _emb(0)
    _s, names0, ids0, _e0 = tracker.update([(0.3, 0.3, None, emb)])
    tid = ids0[0]
    name = names0[0]
    # 出画面超过 lost_timeout → 被剔除（track_ended，但进画廊）
    t["now"] += 2.0
    _s1, _n1, _ids1, events1 = tracker.update([])
    assert "track_ended" in _types(events1)
    assert tid not in tracker.lifecycle_snapshot()
    # 5 秒后回来（仍在 60s TTL 内）→ 同 embedding 认回
    t["now"] += 5.0
    _s2, names2, ids2, events2 = tracker.update([(0.7, 0.6, None, emb)])
    assert ids2[0] == tid
    assert names2[0] == name
    assert "track_started" in _types(events2)


def test_gallery_expires_after_ttl(monkeypatch):
    """超过 gallery_ttl 才回来 → 彻底遗忘，分配新编号。"""
    import framework.vision.perceiver as pv
    t = {"now": 1000.0}
    monkeypatch.setattr(pv.time, "monotonic", lambda: t["now"])
    tracker = FaceTracker(lost_timeout=1.0, gallery_ttl=60.0)
    emb = _emb(0)
    _s, _n0, ids0, _e0 = tracker.update([(0.3, 0.3, None, emb)])
    tid = ids0[0]
    t["now"] += 2.0
    tracker.update([])  # 剔除入画廊
    # 超过 TTL 才回来
    t["now"] += 100.0
    _s2, _n2, ids2, _e2 = tracker.update([(0.3, 0.3, None, emb)])
    assert ids2[0] != tid


def test_gallery_different_person_gets_new_track_id(monkeypatch):
    """离场后回来的是不同 embedding 的人 → 不误复活，给新 track_id。"""
    import framework.vision.perceiver as pv
    t = {"now": 1000.0}
    monkeypatch.setattr(pv.time, "monotonic", lambda: t["now"])
    tracker = FaceTracker(lost_timeout=1.0, gallery_ttl=60.0)
    _s, _n0, ids0, _e0 = tracker.update([(0.3, 0.3, None, _emb(0))])
    tid = ids0[0]
    t["now"] += 2.0
    tracker.update([])  # 剔除入画廊
    t["now"] += 3.0
    _s2, _n2, ids2, _e2 = tracker.update([(0.3, 0.3, None, _emb(1))])
    assert ids2[0] != tid


def test_gallery_revive_upgrades_to_known_name(monkeypatch):
    """离场时是陌生人，回来时被识别出强身份名 → 复活原 track_id 且升级为 known 名。"""
    import framework.vision.perceiver as pv
    t = {"now": 1000.0}
    monkeypatch.setattr(pv.time, "monotonic", lambda: t["now"])
    tracker = FaceTracker(lost_timeout=1.0, gallery_ttl=60.0)
    emb = _emb(0)
    _s, names0, ids0, _e0 = tracker.update([(0.3, 0.3, None, emb)])
    tid = ids0[0]
    assert names0[0].startswith("visitor_")
    t["now"] += 2.0
    tracker.update([])  # 剔除入画廊
    t["now"] += 3.0
    _s2, names2, ids2, events2 = tracker.update([(0.5, 0.5, "Alice", emb)])
    assert ids2[0] == tid
    assert names2[0] == "Alice"
    started = [e for e in events2 if e.type == "track_started"]
    assert started and started[0].strong_identity_name == "Alice"

