import logging
import threading
import time
from collections import deque
from typing import Optional

import cv2
import numpy as np
from numpy.typing import NDArray

from framework.vision.base import BasePerceiver
from framework.vision.face_backend import FaceBackend
from framework.vision.frame_source import FrameSource
from framework.vision.gesture_backend import GestureBackend, HandGesture
from framework.vision.models import (
    Perception,
    Position,
    VisualTrack,
    VisualTrackEvent,
    associate_hand_to_track,
    get_position_by_track_id,
)
from framework.vision.presence_detector import PresenceDetector, PresenceEvent
from framework.identity import IdentityService, Recognizer


class FaceTracker:
    """轻量人脸空间追踪器。为每张脸分配跨帧稳定的 track_id 与显示名。

    认识的人直接用名字，陌生人分配 visitor_1, visitor_2 等临时显示名。
    跨帧匹配以 bbox 中心空间临近度为主、人脸 embedding 外观为辅（tiebreak），
    防止多人交叉走动时 track_id 互换。track_id 与姓名无关：陌生人被识别为
    已知人时只更新显示名，track_id 保持不变。

    见 visual-track-foundation data-contracts.md。
    """

    def __init__(
        self,
        max_match_distance: float = 0.15,
        lost_timeout: float = 1.0,
        w_space: float = 0.7,
        swap_guard_margin: float = 0.03,
        appeal_match_max: float = 0.5,
        gallery_ttl: float = 60.0,
    ):
        self._max_dist = max_match_distance
        self._lost_timeout = lost_timeout
        self._w_space = w_space
        # 当某 (entry, det) 对的 spatial_d 小于此阈值时，空间信号已不可分辨，
        # 退化为纯 embedding 决断（防交叉互换）。
        self._swap_guard_margin = swap_guard_margin
        # Phase 2b 外观救援阈值：空间门外的 (entry, det)，appeal_d(=1-cos_sim) 小于此值
        # 即认定同一个人，救回原 track_id。insightface normed embedding 同人 cos 通常
        # >0.5、异人 <0.3，故默认 0.5（cos>=0.5）兼顾召回与防误配。
        self._appeal_match_max = appeal_match_max
        # 离场画廊保留时长。entry 被 Phase 4 剔除后，其 (track_id, display_name, embedding)
        # 在此窗口内仍可被新检测的 embedding 认回（复活原 track_id 与 visitor 编号），
        # 解决"人出画面几秒再回来编号跳变"。超时才彻底遗忘。
        self._gallery_ttl = gallery_ttl
        self._next_id = 0
        # tid -> {track_id, display_name, is_known, center_x, center_y, embedding, last_seen}
        self._entries: dict[int, dict] = {}
        # 离场画廊：被剔除但仍在 TTL 内的 entry 快照（含 tid，复活时原位重建）。
        self._gallery: list[dict] = []

    def update(
        self,
        detections: list[tuple[float, float, str | None, Optional[NDArray[np.float32]]]],
    ) -> tuple[dict[str, bool], list[str | None], list[str | None], list[VisualTrackEvent]]:
        """处理一帧检测结果。

        detections: [(center_x, center_y, name_or_none, embedding_or_none), ...]
        返回:
          - {display_name: is_known}            当前帧所有人的显示名和是否认识
          - [display_name_or_none]              与 detections 一一对应的跟踪显示名
          - [track_id_or_none]                  与 detections 一一对应的稳定 track_id
          - [VisualTrackEvent]                  本帧生命周期事件（started/identity_matched/
                                                temporarily_lost/reappeared/ended）
        """
        now = time.monotonic()
        matched_dets: set[int] = set()
        det_to_tid: dict[int, int] = {}  # det index → internal tid
        events: list[VisualTrackEvent] = []

        # Phase 1: 已知人按名字精确匹配
        for tid, entry in self._entries.items():
            if not entry["is_known"]:
                continue
            for i, (cx, cy, name, emb) in enumerate(detections):
                if i in matched_dets:
                    continue
                if name is not None and name == entry["display_name"]:
                    matched_dets.add(i)
                    det_to_tid[i] = tid
                    entry["center_x"] = cx
                    entry["center_y"] = cy
                    if emb is not None:
                        entry["embedding"] = emb
                    self._mark_seen(entry, now, events)
                    break

        # Phase 2: 剩余 entry × 剩余 det，全局贪心按 combined score 分配
        # score = w_space * spatial_d + (1 - w_space) * appeal_d
        # appeal_d = 1 - cosine_sim(entry.embedding, det.embedding)
        # 任一 embedding 缺失 → 该对退化为纯空间（appeal_d 不参与）。
        # 当 spatial_d < swap_guard_margin → 纯 embedding 决断。
        pairs: list[tuple[float, int, int]] = []  # (score, tid, det_index)
        for tid, entry in self._entries.items():
            if entry["last_seen"] == now:
                continue
            for i, (cx, cy, name, emb) in enumerate(detections):
                if i in matched_dets:
                    continue
                # 已知人允许空间匹配 detection name=None（识别暂时失败），
                # 但跳过 detection 有不同已知名的情况（不同的人）
                if entry["is_known"] and name is not None and name != entry["display_name"]:
                    continue
                spatial_d = ((cx - entry["center_x"]) ** 2 + (cy - entry["center_y"]) ** 2) ** 0.5
                if spatial_d >= self._max_dist:
                    continue
                entry_emb = entry.get("embedding")
                if spatial_d < self._swap_guard_margin and entry_emb is not None and emb is not None:
                    # 空间不可分辨 → 纯外观
                    score = self._appeal_distance(entry_emb, emb)
                elif entry_emb is not None and emb is not None:
                    score = self._w_space * spatial_d + (1.0 - self._w_space) * self._appeal_distance(entry_emb, emb)
                else:
                    score = spatial_d  # 退化为纯空间
                pairs.append((score, tid, i))

        for score, tid, i in sorted(pairs, key=lambda p: p[0]):
            if i in matched_dets:
                continue
            if self._entries[tid]["last_seen"] == now:
                continue  # 该 entry 已被更优的对占用
            self._assign_detection(tid, i, detections, now, events, matched_dets, det_to_tid)

        # Phase 2b: 外观救援。空间门(max_dist)对「移动的同一个人」太紧——人一转头/走动，
        # 帧间位移超过 max_dist 就会在 Phase 2 落空、被 Phase 3 判成新人（visitor 号跳变）。
        # 这里对「仍未匹配的 det × 仍存活且未匹配的 entry」做纯 embedding 关联：appeal_d 小于
        # 阈值即救回原 track_id。只在空间匹配失败后兜底，不削弱 Phase 2 的防交叉能力。
        appeal_pairs: list[tuple[float, int, int]] = []  # (appeal_d, tid, det_index)
        for tid, entry in self._entries.items():
            if entry["last_seen"] == now:
                continue
            entry_emb = entry.get("embedding")
            if entry_emb is None:
                continue
            for i, (cx, cy, name, emb) in enumerate(detections):
                if i in matched_dets or emb is None:
                    continue
                if entry["is_known"] and name is not None and name != entry["display_name"]:
                    continue
                appeal_d = self._appeal_distance(entry_emb, emb)
                if appeal_d <= self._appeal_match_max:
                    appeal_pairs.append((appeal_d, tid, i))

        for appeal_d, tid, i in sorted(appeal_pairs, key=lambda p: p[0]):
            if i in matched_dets:
                continue
            if self._entries[tid]["last_seen"] == now:
                continue
            self._assign_detection(tid, i, detections, now, events, matched_dets, det_to_tid)

        # Phase 3a: 离场画廊复活。先按 TTL 清理过期快照，再用纯 embedding 把"仍未匹配的
        # 新检测"与"近期离场的 track"全局贪心关联。命中即原位重建 entry（复活 track_id 与
        # visitor 编号），解决"出画面几秒回来编号跳变"。未命中的 det 才进入 Phase 3b。
        self._gallery = [g for g in self._gallery if now - g["departed_at"] <= self._gallery_ttl]
        revive_pairs: list[tuple[float, int, int]] = []  # (appeal_d, gallery_index, det_index)
        for gi, g in enumerate(self._gallery):
            for i, (cx, cy, name, emb) in enumerate(detections):
                if i in matched_dets or emb is None:
                    continue
                if g["is_known"] and name is not None and name != g["display_name"]:
                    continue
                appeal_d = self._appeal_distance(g["embedding"], emb)
                if appeal_d <= self._appeal_match_max:
                    revive_pairs.append((appeal_d, gi, i))
        revived_gis: set[int] = set()
        for appeal_d, gi, i in sorted(revive_pairs, key=lambda p: p[0]):
            if i in matched_dets or gi in revived_gis:
                continue
            revived_gis.add(gi)
            self._revive_from_gallery(self._gallery[gi], i, detections, now, events, matched_dets, det_to_tid)
        if revived_gis:
            self._gallery = [g for gi, g in enumerate(self._gallery) if gi not in revived_gis]

        # Phase 3b: 未匹配且未复活的检测 → 新 entry
        for i, (cx, cy, name, emb) in enumerate(detections):
            if i in matched_dets:
                continue
            tid = self._next_id
            self._next_id += 1
            is_known = name is not None
            display_name = name if name is not None else f"visitor_{tid}"
            track_id = f"track_{tid}"
            self._entries[tid] = {
                "track_id": track_id,
                "display_name": display_name,
                "is_known": is_known,
                "center_x": cx,
                "center_y": cy,
                "embedding": emb,
                "first_seen": now,
                "last_seen": now,
                "state": "visible",
            }
            det_to_tid[i] = tid
            events.append(VisualTrackEvent(
                "track_started", track_id, now,
                strong_identity_name=display_name if is_known else None,
            ))

        # Phase 4: 清理超时 entry → track_ended。带 embedding 的存进离场画廊，
        # 供 Phase 3a 在 TTL 窗口内复活（编号不跳）；无 embedding 的无法认回，直接丢弃。
        lost = [tid for tid, e in self._entries.items() if now - e["last_seen"] > self._lost_timeout]
        for tid in lost:
            entry = self._entries[tid]
            events.append(VisualTrackEvent("track_ended", entry["track_id"], now))
            if entry.get("embedding") is not None:
                self._gallery.append({
                    "tid": tid,
                    "track_id": entry["track_id"],
                    "display_name": entry["display_name"],
                    "is_known": entry["is_known"],
                    "embedding": entry["embedding"],
                    "departed_at": now,
                })
            del self._entries[tid]

        # Phase 5: 存活但本帧未见且仍 visible → temporarily_lost（仅转换时发一次）
        for entry in self._entries.values():
            if entry["last_seen"] != now and entry["state"] == "visible":
                entry["state"] = "temporarily_lost"
                events.append(VisualTrackEvent("track_temporarily_lost", entry["track_id"], now))

        # 构建返回
        summary: dict[str, bool] = {}
        for entry in self._entries.values():
            summary[entry["display_name"]] = entry["is_known"]

        display_names: list[str | None] = []
        track_ids: list[str | None] = []
        for i in range(len(detections)):
            tid = det_to_tid.get(i)
            if tid is not None and tid in self._entries:
                display_names.append(self._entries[tid]["display_name"])
                track_ids.append(self._entries[tid]["track_id"])
            else:
                display_names.append(None)
                track_ids.append(None)

        return summary, display_names, track_ids, events

    def _assign_detection(
        self,
        tid: int,
        i: int,
        detections: list,
        now: float,
        events: list[VisualTrackEvent],
        matched_dets: set[int],
        det_to_tid: dict[int, int],
    ) -> None:
        """把 det i 关联到 entry tid：更新中心/embedding、标记本帧可见；陌生人被识别
        出强身份名时改显示名并发 track_identity_matched（track_id 不变）。"""
        entry = self._entries[tid]
        cx, cy, name, emb = detections[i]
        matched_dets.add(i)
        det_to_tid[i] = tid
        entry["center_x"] = cx
        entry["center_y"] = cy
        if emb is not None:
            entry["embedding"] = emb
        self._mark_seen(entry, now, events)
        if not entry["is_known"] and name is not None:
            entry["display_name"] = name
            entry["is_known"] = True
            events.append(VisualTrackEvent(
                "track_identity_matched", entry["track_id"], now, strong_identity_name=name,
            ))

    def _revive_from_gallery(
        self,
        g: dict,
        i: int,
        detections: list,
        now: float,
        events: list[VisualTrackEvent],
        matched_dets: set[int],
        det_to_tid: dict[int, int],
    ) -> None:
        """把 det i 关联到离场画廊快照 g：原位(tid 不变)重建 entry，复用原 track_id 与
        display_name（visitor 编号不跳）。若回来时已被识别出强身份名则升级显示名。
        发 track_started（同一 track_id 的再次出现）。tid 单调不复用，重建无冲突。"""
        cx, cy, name, emb = detections[i]
        tid = g["tid"]
        is_known = g["is_known"] or (name is not None)
        display_name = name if name is not None else g["display_name"]
        self._entries[tid] = {
            "track_id": g["track_id"],
            "display_name": display_name,
            "is_known": is_known,
            "center_x": cx,
            "center_y": cy,
            "embedding": emb if emb is not None else g["embedding"],
            "first_seen": now,
            "last_seen": now,
            "state": "visible",
        }
        matched_dets.add(i)
        det_to_tid[i] = tid
        events.append(VisualTrackEvent(
            "track_started", g["track_id"], now,
            strong_identity_name=display_name if is_known else None,
        ))

    @staticmethod
    def _mark_seen(entry: dict, now: float, events: list[VisualTrackEvent]) -> None:
        """标记 entry 本帧被看到；若此前处于 temporarily_lost 则发 reappeared。"""
        if entry["state"] == "temporarily_lost":
            events.append(VisualTrackEvent("track_reappeared", entry["track_id"], now))
            entry["state"] = "visible"
        entry["last_seen"] = now

    def lifecycle_snapshot(self) -> dict[str, dict]:
        """track_id → {display_label, is_known, first_seen, last_seen, state}。

        供 Perceiver 组装 VisualTrack（join 帧级 Position）。返回当前所有存活 entry
        （含 temporarily_lost）。
        """
        out: dict[str, dict] = {}
        for entry in self._entries.values():
            out[entry["track_id"]] = {
                "display_label": entry["display_name"],
                "is_known": entry["is_known"],
                "first_seen": entry["first_seen"],
                "last_seen": entry["last_seen"],
                "state": entry["state"],
            }
        return out

    @staticmethod
    def _appeal_distance(a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
        """1 - cosine_sim。insightface embedding 已 L2 归一化，dot 即 cos。"""
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na < 1e-8 or nb < 1e-8:
            return 1.0
        return 1.0 - float(np.dot(a, b) / (na * nb))


class Perceiver(BasePerceiver):
    """视觉感知核心。通过可插拔 backend 做人脸检测/识别/手势/存在感，产出 Perception 快照。"""

    def __init__(
        self,
        source: FrameSource,
        recognizer: Recognizer,
        identity: IdentityService,
        *,
        face_backend: FaceBackend,
        gesture_backend: GestureBackend,
        fps: float = 15.0,
        face_lost_timeout: float = 1.0,
        disappear_threshold: float = 3.0,
        stranger_appear_threshold: float = 6.0,
        stranger_min_face_frac: float = 0.10,
        w_space: float = 0.7,
        swap_guard_margin: float = 0.03,
        appeal_match_max: float = 0.5,
        gallery_ttl: float = 60.0,
        gesture_confirm_frames: int = 4,
        gesture_cooldown_s: float = 2.0,
        gesture_min_face_frac: float = 0.12,
        logger = None,
    ):
        self.logger = logger or logging.getLogger("Perceiver")
        self._source = source
        self.recognizer = recognizer
        self.identity = identity

        self._face_backend = face_backend
        self._gesture_backend = gesture_backend

        self._fps = max(1.0, float(fps))
        self._latest: Perception | None = None
        self._version = 0

        # -- detectors (阈值可由 mode 注入，见 visual-track-foundation Key Decision #7) --
        self._presence_detector = PresenceDetector(
            disappear_threshold=disappear_threshold,
            stranger_appear_threshold=stranger_appear_threshold,
        )
        # 陌生人 appeared 的距离门：人脸宽度占画面比例（与手势门同一约定）
        self._stranger_min_face_frac = stranger_min_face_frac
        self._face_tracker = FaceTracker(
            lost_timeout=face_lost_timeout,
            w_space=w_space,
            swap_guard_margin=swap_guard_margin,
            appeal_match_max=appeal_match_max,
            gallery_ttl=gallery_ttl,
        )

        # -- event queue (thread-safe) --
        self._events: deque[PresenceEvent] = deque(maxlen=64)
        self._events_lock = threading.Lock()

        # -- visual track lifecycle (visual-track-foundation Phase 2) --
        # 最近一帧可见时的 Position（含 temporarily_lost 的 track），供 get_tracks 组装 VisualTrack。
        self._last_pos_by_track: dict[str, Position] = {}
        self._track_events: deque[VisualTrackEvent] = deque(maxlen=128)
        self._track_lock = threading.Lock()

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        # -- motion gate --
        self._motion = False
        self._prev_motion = False  # 上一帧运动态，用于检测运动→idle 边沿

        # -- gesture association + per-(track, gesture) 边沿触发防抖 --
        # 手势先按像素几何归属到人脸 track,再对每个 (track_id, gesture) 做连续帧确认
        # 与冷却:同一手持续举着只在跨过确认阈值那一帧触发一次,不会每帧刷事件。
        self._gesture_confirm_frames = gesture_confirm_frames
        self._gesture_cooldown_s = gesture_cooldown_s
        self._gesture_min_face_frac = gesture_min_face_frac
        self._gesture_seen: dict[tuple[str, str], int] = {}
        self._gesture_cooldown: dict[tuple[str, str], float] = {}

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_event.clear()
        self._gesture_backend.prepare_async()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        self.logger.debug("Perceiver started")

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._gesture_backend.close()
        self._face_backend.close()
        self._source.close()
        self.logger.debug("Perceiver stopped")

    def get_latest(self) -> Perception | None:
        return self._latest

    def push_event(self, event: PresenceEvent) -> None:
        """相机线程写入事件。"""
        with self._events_lock:
            self._events.append(event)

    def drain_events(self) -> list[PresenceEvent]:
        """主线程消费事件（一次性取出所有并清空）。"""
        with self._events_lock:
            events = list(self._events)
            self._events.clear()
        return events

    def get_tracks(self) -> list[VisualTrack]:
        """当前所有存活 track 的快照（含 temporarily_lost），按最近可见的 Position 组装。

        visual-track-foundation Phase 2 的查询接口：给需要 track 生死/实况的服务用
        （空间听觉、现场认识等）。temporarily_lost 的 track 没有本帧检测，其
        Position 为最后一次可见时的值。
        """
        snap = self._face_tracker.lifecycle_snapshot()
        with self._track_lock:
            tracks: list[VisualTrack] = []
            for track_id, life in snap.items():
                pos = self._last_pos_by_track.get(track_id)
                if pos is None:
                    continue
                tracks.append(VisualTrack(
                    track_id=track_id,
                    position=pos,
                    first_seen_at=life["first_seen"],
                    last_seen_at=life["last_seen"],
                    state=life["state"],
                ))
        return tracks

    def drain_track_events(self) -> list[VisualTrackEvent]:
        """消费 track 生命周期事件（原始事实流，无防抖）。一次性取出并清空。"""
        with self._track_lock:
            events = list(self._track_events)
            self._track_events.clear()
        return events

    def enter_motion(self) -> None:
        """Suppress presence events during robot motion.

        Call when the head/body is about to move (command starts).
        PresenceDetector continues tracking timestamps silently —
        no person_left/person_appeared events until exit_motion().
        """
        self._motion = True

    def exit_motion(self) -> None:
        """Resume normal presence event generation after robot motion.

        Call when entering idle. The PresenceDetector state carries over
        from the motion period, so events fire based on real accumulated
        observation rather than a hard reset.
        """
        self._motion = False

    def extract_embedding(self, face_img: NDArray[np.uint8]) -> Optional[NDArray[np.float32]]:
        """从人脸图像提取特征向量。face_img: RGB 格式。"""
        return self._face_backend.extract_embedding(face_img)

    def crop_face_from_bbox(
        self,
        img: NDArray[np.uint8],
        bbox: NDArray[np.float32],
        padding: float = 0.2,
    ) -> Optional[NDArray[np.uint8]]:
        """根据边界框裁剪人脸区域。"""
        try:
            h, w = img.shape[:2]
            x1, y1, x2, y2 = bbox
            width = x2 - x1
            height = y2 - y1

            x1 = max(0, int(x1 - width * padding))
            y1 = max(0, int(y1 - height * padding))
            x2 = min(w, int(x2 + width * padding))
            y2 = min(h, int(y2 + height * padding))

            face_img = img[y1:y2, x1:x2]
            if face_img.size == 0:
                return None
            return face_img
        except Exception:
            self.logger.exception("Error cropping face")
            return None

    def _loop(self) -> None:
        self.logger.info("Perceiver loop started, fps=%.1f", self._fps)
        interval = 1.0 / self._fps
        frame_count = 0
        while not self._stop_event.is_set():
            t_start = time.monotonic()
            try:
                frame = self._source.get_frame()
                frame_count += 1
                if frame_count == 1:
                    shape_str = str(frame.shape) if frame is not None else "None"
                    self.logger.info("Perceiver first frame: %s", shape_str)
                if frame is None:
                    time.sleep(0.01)
                    continue

                face_results = self._face_backend.detect_faces(frame.copy())

                # -- extract face info: (person_id, bbox, embedding, ...) --
                # 名字在装配段按轨迹级 sticky pid 解析（见下），这里只出每帧匹配的 person_id。
                face_dets: list[dict] = []
                for face in face_results:
                    pid = self.recognizer.match(face.embedding)
                    face_dets.append({
                        "person_id": pid,
                        "center": face.center_norm,
                        "bbox": face.bbox,
                        "embedding": face.embedding,
                        "confidence": face.confidence,
                    })

                # -- face tracking: assign stable track_id + display name --
                # tracker 的 identity 槽传 person_id（opaque 稳定键）。
                detections = [
                    (d["center"][0], d["center"][1], d["person_id"], d["embedding"])
                    for d in face_dets
                ]
                summary, display_names, track_ids, track_events = self._face_tracker.update(detections)

                # Build positions with tracked track_id / display label / strong identity
                positions = []
                frame_labels: dict[str, tuple[str, bool]] = {}  # 本帧检测到的 track_id → (resolved_label, is_known)
                for i, d in enumerate(face_dets):
                    track_id = track_ids[i] if i < len(track_ids) else None
                    # 轨迹级 sticky 身份：tracker 在识别命中帧把 person_id 记进 display_name 槽，
                    # 后续识别丢失帧靠空间匹配保活该 track，display_name 仍是那个 person_id。
                    # 取轨迹级 pid 而非每帧重算的 d["person_id"]——否则丢失帧 pid=None，已认识的人
                    # 会被降级成陌生人（黄框、不注入认知、display_label 还会泄漏裸 person_id）。
                    tracker_label = display_names[i] if i < len(display_names) else None
                    track_pid = tracker_label if (tracker_label and summary.get(tracker_label)) else None
                    pid = track_pid or d["person_id"]
                    strong_name = self.identity.resolve_name(pid) if pid else None
                    # display_label 只用解析出的真名，绝不回退到 tracker_label（那是 person_id）。
                    display_name = strong_name or track_id
                    pos = Position(
                        bbox=d["bbox"],
                        center=d["center"],
                        confidence=d["confidence"],
                        embedding=d["embedding"],
                        track_id=track_id,
                        person_id=pid,
                        display_label=display_name,
                        strong_identity_name=strong_name,
                        is_strong_identity=strong_name is not None,
                    )
                    positions.append(pos)
                    # 视觉认出的人钉进 identity 的关注池(pin)。pin 幂等且纯内存,每帧调无碍;
                    # identity channel 的 context_messages 只 dump 这个池 —— 认知注入由此发生,
                    # 感知线程(本线程,无事件循环)是主力写入方,与 nucleus 按名字 pin 汇于同一池。
                    if pos.is_strong_identity and pid:
                        self.identity.pin(pid)
                    if track_id:
                        frame_labels[track_id] = (display_name or track_id, strong_name is not None)

                # -- presence 挂 track 生命周期，而非本帧检测（visual-track-foundation）--
                # 只看「本帧有没有检测到人脸」会在转头/逆光/距离导致的间歇丢帧时误报离开；
                # 改喂 lifecycle_snapshot（visible + temporarily_lost 都算在场），离开去抖从
                # track 真正结束（ended 且未被 gallery 复活）起算。本帧检测到的 track 用刚算好的
                # resolved label；temporarily_lost（本帧无检测）退回 snapshot，已知身份从 person_id 解析真名。
                present_tracks: dict[str, tuple[str, bool]] = {}
                for tid, info in self._face_tracker.lifecycle_snapshot().items():
                    if tid in frame_labels:
                        present_tracks[tid] = frame_labels[tid]
                    elif info["is_known"]:
                        present_tracks[tid] = (self.identity.resolve_name(info["display_label"]) or tid, True)
                    else:
                        present_tracks[tid] = (tid, False)

                # -- track lifecycle (visual-track-foundation Phase 2) --
                # 缓存本帧可见 track 的 Position（供 get_tracks 组装快照）；
                # track 结束时从缓存剔除，避免泄漏。
                with self._track_lock:
                    for pos in positions:
                        if pos.track_id:
                            self._last_pos_by_track[pos.track_id] = pos
                    for ev in track_events:
                        if ev.type == "track_ended":
                            self._last_pos_by_track.pop(ev.track_id, None)
                            # track 离场即清临时 encounter(没录入的人不落盘)。
                            self.identity.drop_encounter(ev.track_id)
                        self._track_events.append(ev)
                for ev in track_events:
                    self.logger.debug("Perceiver track event: %s track_id=%s strong=%s",
                                      ev.type, ev.track_id, ev.strong_identity_name)

                # -- gesture detection (static hand-shape, every frame) --
                # 先出手(纯感知,含像素框),挂到 Perception 供调试可视化,再做归属+事件。
                hands: list[HandGesture] = []
                try:
                    hands = self._gesture_backend.detect(frame)
                except Exception:
                    self.logger.warning("gesture_backend.detect() crashed!")
                    self.logger.exception("GestureBackend crash in loop")

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self._latest = Perception(
                    image=frame_rgb,
                    positions=positions,
                    timestamp=time.monotonic(),
                    version=self._version,
                    hands=hands,
                )
                self._version += 1

                # -- presence detection: 按 track_id（known + unknown） --
                known_count = sum(1 for _, is_known in present_tracks.values() if is_known)
                unknown_count = len(present_tracks) - known_count

                # 距离门：本帧人脸宽度占画面比例 ≥ 阈值的 track（陌生人 appeared 用）。
                # 与手势门同一约定（face_w / frame_w）。temporarily_lost 无本帧检测 → 不算够近。
                frame_w = float(frame.shape[1])
                engaged: set[str] = set()
                if frame_w > 0:
                    for pos in positions:
                        if not pos.track_id:
                            continue
                        face_w = float(pos.bbox[2]) - float(pos.bbox[0])
                        if face_w / frame_w >= self._stranger_min_face_frac:
                            engaged.add(pos.track_id)

                if frame_count % 50 == 0:
                    self.logger.info("Perceiver frame #%d, faces=%d, known=%d, unknown=%d, version=%d",
                                     frame_count, len(present_tracks), known_count, unknown_count, self._version)
                motion = self._motion
                if motion:
                    self._presence_detector.update_silent(present_tracks, engaged=engaged)
                else:
                    # 运动→idle 边沿：把消失计时从此刻重新起算，避免运动期间自身转头
                    # 造成的"缺席"在门一撤时突刺出假 person_left。
                    if self._prev_motion:
                        self._presence_detector.resume_after_motion()
                    for evt in self._presence_detector.update(present_tracks, engaged=engaged):
                        self.logger.info("Perceiver event: %s name=%s is_known=%s track_id=%s",
                                         evt.type, evt.name, evt.is_known, evt.track_id)
                        self.push_event(evt)
                self._prev_motion = motion

                # -- gesture → face 归属 + 按 (track, gesture) 边沿触发防抖 → 事件 --
                if hands and not motion:
                    for evt in self._match_gestures(hands, positions, frame.shape):
                        self.logger.info(
                            "Perceiver event: %s name=%s is_known=%s track_id=%s",
                            evt.type, evt.name, evt.is_known, evt.track_id,
                        )
                        self.push_event(evt)

            except Exception:
                self.logger.exception("Perceiver loop error")

            elapsed = time.monotonic() - t_start
            if elapsed < interval:
                time.sleep(interval - elapsed)

        self.logger.debug("Perceiver thread exited")

    def _match_gestures(
        self,
        hands: list[HandGesture],
        positions: list[Position],
        frame_shape: tuple[int, ...],
    ) -> list[PresenceEvent]:
        """把本帧的手归属到人脸 track,做感知门 + 按 (track, gesture) 边沿触发防抖。

        三层职责里的「世界事实」层:输出「谁做了什么手势」的带身份事件,交给上层(waken)
        决定是否响应。感知门:手所属人脸须占画面足够比例(``gesture_min_face_frac``),滤掉
        会场里远处一堆举手的路人。防抖:同一 (track_id, gesture) 连续 ``confirm_frames``
        帧确认才在跨过阈值那一帧触发一次,并有 ``gesture_cooldown_s`` 冷却防抖动重入。
        """
        frame_w = frame_shape[1]
        now = time.monotonic()
        events: list[PresenceEvent] = []

        seen_keys: set[tuple[str, str]] = set()
        for hand in hands:
            track_id = associate_hand_to_track(hand.bbox, positions)
            if track_id is None:
                continue
            pos = get_position_by_track_id(positions, track_id)
            if pos is None:
                continue
            face_w = float(pos.bbox[2]) - float(pos.bbox[0])
            if frame_w <= 0 or face_w / frame_w < self._gesture_min_face_frac:
                continue

            key = (track_id, hand.name)
            seen_keys.add(key)
            cnt = self._gesture_seen.get(key, 0) + 1
            self._gesture_seen[key] = cnt
            if cnt != self._gesture_confirm_frames:
                continue
            if now < self._gesture_cooldown.get(key, 0.0):
                continue
            self._gesture_cooldown[key] = now + self._gesture_cooldown_s
            events.append(
                PresenceEvent(
                    f"gesture_{hand.name}",
                    pos.display_label or track_id,
                    now,
                    is_known=pos.is_strong_identity,
                    track_id=track_id,
                )
            )

        # 本帧没再出现的 (track, gesture) 计数归零,让手势中断后可重新累计确认。
        for stale in [k for k in self._gesture_seen if k not in seen_keys]:
            del self._gesture_seen[stale]

        return events
