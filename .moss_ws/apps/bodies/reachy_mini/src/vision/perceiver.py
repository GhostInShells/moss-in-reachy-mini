import json
import logging
import threading
import time
import urllib.request
from collections import deque

import cv2
import numpy as np

from vision.base import BasePerceiver
from vision.frame_source import FrameSource
from vision.models import (
    HandGesture,
    Perception,
    Position,
    VisualTrack,
    VisualTrackEvent,
    associate_hand_to_face,
    get_position_by_face_id,
)
from vision.presence_detector import PresenceDetector, PresenceEvent


class FaceTracker:
    """轻量人脸追踪器。以 vision_infer 分配的 face_id 为 key，空间距离做跨帧匹配。

    face_id 由 vision_infer 的 AnonymousFaceMatcher 保证跨帧稳定。
    """

    def __init__(
        self,
        max_match_distance: float = 0.15,
        lost_timeout: float = 1.0,
    ):
        self._max_dist = max_match_distance
        self._lost_timeout = lost_timeout
        self._entries: dict[str, dict] = {}

    def update(
        self,
        detections: list[tuple[float, float, str, bool]],
    ) -> tuple[dict[str, bool], list[str | None], list[VisualTrackEvent]]:
        now = time.monotonic()
        matched_dets: set[int] = set()
        det_to_fid: dict[int, str] = {}
        events: list[VisualTrackEvent] = []

        # Phase 0: 按 face_id 精确匹配
        for fid, entry in self._entries.items():
            for i, (cx, cy, face_id, is_known) in enumerate(detections):
                if i in matched_dets:
                    continue
                if face_id == fid:
                    matched_dets.add(i)
                    det_to_fid[i] = fid
                    entry["center_x"] = cx
                    entry["center_y"] = cy
                    entry["display_name"] = face_id
                    if not entry["is_known"] and is_known:
                        entry["is_known"] = True
                        events.append(VisualTrackEvent(
                            "face_identity_matched", fid, now, strong_identity_name=face_id,
                        ))
                    self._mark_seen(entry, now, events, fid)
                    break

        # Phase 1: 剩余 entry × 剩余 det，空间距离贪心匹配
        pairs: list[tuple[float, str, int]] = []
        for fid, entry in self._entries.items():
            if entry["last_seen"] == now:
                continue
            for i, (cx, cy, face_id, is_known) in enumerate(detections):
                if i in matched_dets:
                    continue
                if entry["is_known"] and is_known and face_id != entry["display_name"]:
                    continue
                spatial_d = ((cx - entry["center_x"]) ** 2 + (cy - entry["center_y"]) ** 2) ** 0.5
                if spatial_d >= self._max_dist:
                    continue
                pairs.append((spatial_d, fid, i))

        for score, fid, i in sorted(pairs, key=lambda p: p[0]):
            if i in matched_dets:
                continue
            if self._entries[fid]["last_seen"] == now:
                continue
            self._assign_detection(fid, i, detections, now, events, matched_dets, det_to_fid)

        # Phase 2: 未匹配的检测 → 新 entry
        for i, (cx, cy, face_id, is_known) in enumerate(detections):
            if i in matched_dets:
                continue
            self._entries[face_id] = {
                "face_id": face_id,
                "display_name": face_id,
                "is_known": is_known,
                "center_x": cx,
                "center_y": cy,
                "first_seen": now,
                "last_seen": now,
                "state": "visible",
            }
            det_to_fid[i] = face_id
            events.append(VisualTrackEvent(
                "face_started", face_id, now,
                strong_identity_name=face_id if is_known else None,
            ))

        # Phase 3: 清理超时 entry → face_ended
        lost = [fid for fid, e in self._entries.items() if now - e["last_seen"] > self._lost_timeout]
        for fid in lost:
            events.append(VisualTrackEvent("face_ended", fid, now))
            del self._entries[fid]

        # Phase 4: 存活但本帧未见 → temporarily_lost
        for entry in self._entries.values():
            if entry["last_seen"] != now and entry["state"] == "visible":
                entry["state"] = "temporarily_lost"
                events.append(VisualTrackEvent("face_temporarily_lost", entry["face_id"], now))

        summary: dict[str, bool] = {}
        for fid, entry in self._entries.items():
            summary[fid] = entry["is_known"]

        face_ids: list[str | None] = []
        for i in range(len(detections)):
            face_ids.append(det_to_fid.get(i))

        return summary, face_ids, events

    def _assign_detection(self, fid, i, detections, now, events, matched_dets, det_to_fid):
        entry = self._entries[fid]
        cx, cy, face_id, is_known = detections[i]
        matched_dets.add(i)
        det_to_fid[i] = fid
        entry["center_x"] = cx
        entry["center_y"] = cy
        entry["display_name"] = face_id
        self._mark_seen(entry, now, events, fid)
        if not entry["is_known"] and is_known:
            entry["is_known"] = True
            events.append(VisualTrackEvent(
                "face_identity_matched", fid, now, strong_identity_name=face_id,
            ))

    @staticmethod
    def _mark_seen(entry, now, events, fid):
        if entry["state"] == "temporarily_lost":
            events.append(VisualTrackEvent("face_reappeared", fid, now))
            entry["state"] = "visible"
        entry["last_seen"] = now

    def lifecycle_snapshot(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for fid, entry in self._entries.items():
            out[fid] = {
                "display_label": entry["display_name"],
                "is_known": entry["is_known"],
                "first_seen": entry["first_seen"],
                "last_seen": entry["last_seen"],
                "state": entry["state"],
            }
        return out


class Perceiver(BasePerceiver):
    """视觉感知核心。通过 HTTP 调用 vision_infer 获取人脸检测+手势，本地做 tracking。"""

    def __init__(
        self,
        source: FrameSource,
        binder: "PersonBinderClient" = None,
        *,
        vision_endpoint: str = "http://127.0.0.1:19876",
        http_timeout: float = 2.0,
        capture_fps: float = 30.0,
        detect_fps: float = 5.0,
        face_lost_timeout: float = 1.0,
        disappear_threshold: float = 3.0,
        stranger_appear_threshold: float = 6.0,
        stranger_min_face_frac: float = 0.10,
        gesture_confirm_frames: int = 4,
        gesture_cooldown_s: float = 2.0,
        gesture_min_face_frac: float = 0.12,
        logger = None,
    ):
        self.logger = logger or logging.getLogger("Perceiver")
        self._source = source
        self._binder = binder

        self._vision_endpoint = vision_endpoint.rstrip("/")
        self._http_timeout = http_timeout

        self._capture_fps = max(1.0, float(capture_fps))
        self._detect_fps = max(1.0, float(detect_fps))
        self._latest: Perception | None = None
        self._version = 0

        self._presence_detector = PresenceDetector(
            disappear_threshold=disappear_threshold,
            stranger_appear_threshold=stranger_appear_threshold,
        )
        self._stranger_min_face_frac = stranger_min_face_frac
        self._face_tracker = FaceTracker(
            lost_timeout=face_lost_timeout,
        )

        self._events: deque[PresenceEvent] = deque(maxlen=64)
        self._events_lock = threading.Lock()

        self._last_pos_by_face: dict[str, Position] = {}
        self._face_events: deque[VisualTrackEvent] = deque(maxlen=128)
        self._face_lock = threading.Lock()

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._motion = False
        self._prev_motion = False

        self._gesture_confirm_frames = gesture_confirm_frames
        self._gesture_cooldown_s = gesture_cooldown_s
        self._gesture_min_face_frac = gesture_min_face_frac
        self._gesture_seen: dict[tuple[str, str], int] = {}
        self._gesture_cooldown: dict[tuple[str, str], float] = {}

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        self.logger.debug("Perceiver started")

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._source.close()
        self.logger.debug("Perceiver stopped")

    def get_latest(self) -> Perception | None:
        return self._latest

    def push_event(self, event: PresenceEvent) -> None:
        with self._events_lock:
            self._events.append(event)

    def drain_events(self) -> list[PresenceEvent]:
        with self._events_lock:
            events = list(self._events)
            self._events.clear()
        return events

    def get_tracks(self) -> list[VisualTrack]:
        snap = self._face_tracker.lifecycle_snapshot()
        with self._face_lock:
            tracks: list[VisualTrack] = []
            for face_id, life in snap.items():
                pos = self._last_pos_by_face.get(face_id)
                if pos is None:
                    continue
                tracks.append(VisualTrack(
                    face_id=face_id,
                    position=pos,
                    first_seen_at=life["first_seen"],
                    last_seen_at=life["last_seen"],
                    state=life["state"],
                ))
        return tracks

    def drain_track_events(self) -> list[VisualTrackEvent]:
        with self._face_lock:
            events = list(self._face_events)
            self._face_events.clear()
        return events

    def enter_motion(self) -> None:
        self._motion = True

    def exit_motion(self) -> None:
        self._motion = False

    def _call_vision_infer(
        self, jpeg_bytes: bytes, *, detect_face: bool = True, detect_gesture: bool = True,
    ) -> dict | None:
        """POST /detect to vision_infer, return parsed JSON or None on failure."""
        params = []
        if not detect_face:
            params.append("face=0")
        if not detect_gesture:
            params.append("gesture=0")
        url = f"{self._vision_endpoint}/detect"
        if params:
            url += "?" + "&".join(params)
        req = urllib.request.Request(
            url,
            data=jpeg_bytes,
            headers={"Content-Type": "application/octet-stream"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self._http_timeout) as resp:
                return json.loads(resp.read())
        except Exception:
            self.logger.debug("vision_infer HTTP call failed", exc_info=True)
            return None

    def _loop(self) -> None:
        self.logger.info(
            "Perceiver loop started, capture_fps=%.1f detect_fps=%.1f endpoint=%s",
            self._capture_fps, self._detect_fps, self._vision_endpoint,
        )
        capture_interval = 1.0 / self._capture_fps
        detect_interval = 1.0 / self._detect_fps
        last_detect_time = 0.0
        frame_count = 0
        # 最近一次检测产出的中间结果（positions / present_faces），不检测时复用
        cached_positions: list[Position] = []
        cached_hands: list[HandGesture] = []
        cached_present_faces: dict[str, tuple[str, bool]] = {}
        cached_frame_shape: tuple[int, int] = (0, 0)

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

                do_detect = (t_start - last_detect_time) >= detect_interval

                if do_detect:
                    # 同步 Ghost 侧新绑定的 face_id → name
                    if self._binder:
                        self._binder.refresh()

                    # JPEG encode → HTTP POST to vision_infer
                    _, jpeg_bytes = cv2.imencode(".jpg", frame)
                    result = self._call_vision_infer(jpeg_bytes.tobytes())
                    if result is not None:
                        last_detect_time = t_start
                        frame_h, frame_w = frame.shape[:2]
                        cached_frame_shape = (frame_h, frame_w)

                        # -- parse face results from vision_infer --
                        face_dets: list[dict] = []
                        for fd in result.get("faces", []):
                            face_id = fd["face_id"]
                            binding = self._binder.resolve(face_id) if self._binder else None
                            is_known = binding is not None or fd.get("bound", False)
                            pid, strong_name = binding if binding else (None, None)
                            bbox = np.array(fd["bbox"], dtype=np.float32)
                            cx = (bbox[0] + bbox[2]) / 2.0 / max(frame_w, 1)
                            cy = (bbox[1] + bbox[3]) / 2.0 / max(frame_h, 1)
                            face_dets.append({
                                "face_id": face_id,
                                "person_id": pid,
                                "strong_name": strong_name,
                                "is_known": is_known,
                                "center_norm": np.array([cx, cy], dtype=np.float32),
                                "bbox": bbox,
                                "confidence": 1.0,
                            })

                        # -- face tracking --
                        detections = [
                            (d["center_norm"][0], d["center_norm"][1], d["face_id"], d["is_known"])
                            for d in face_dets
                        ]
                        summary, face_ids, face_events = self._face_tracker.update(detections)

                        # -- build positions --
                        cached_positions = []
                        frame_labels: dict[str, tuple[str, bool]] = {}
                        for i, d in enumerate(face_dets):
                            fid = face_ids[i] if i < len(face_ids) else None
                            face_is_known = summary.get(fid, False) if fid else False
                            pid = d["person_id"] if face_is_known else None
                            strong_name = d["strong_name"] if face_is_known else None
                            display_name = strong_name or fid
                            pos = Position(
                                bbox=d["bbox"],
                                center=d["center_norm"],
                                confidence=d["confidence"],
                                face_id=fid,
                                person_id=pid,
                                display_label=display_name,
                                strong_identity_name=strong_name,
                                is_strong_identity=strong_name is not None,
                            )
                            cached_positions.append(pos)
                            if fid:
                                frame_labels[fid] = (display_name or fid, strong_name is not None)

                        # -- presence 挂 face 生命周期 --
                        cached_present_faces = {}
                        for fid, info in self._face_tracker.lifecycle_snapshot().items():
                            if fid in frame_labels:
                                cached_present_faces[fid] = frame_labels[fid]
                            elif info["is_known"]:
                                binding = self._binder.resolve(info["display_label"]) if self._binder else None
                                name = binding[1] if binding else None
                                cached_present_faces[fid] = (name or fid, True)
                            else:
                                cached_present_faces[fid] = (fid, False)

                        # -- face lifecycle --
                        with self._face_lock:
                            for pos in cached_positions:
                                if pos.face_id:
                                    self._last_pos_by_face[pos.face_id] = pos
                            for ev in face_events:
                                if ev.type == "face_ended":
                                    self._last_pos_by_face.pop(ev.face_id, None)
                                self._face_events.append(ev)
                        for ev in face_events:
                            self.logger.debug("Perceiver face event: %s face_id=%s strong=%s",
                                              ev.type, ev.face_id, ev.strong_identity_name)

                        # -- parse gesture from vision_infer response --
                        cached_hands = []
                        for h in result.get("gesture", []):
                            cached_hands.append(HandGesture(
                                name=h["name"],
                                bbox=np.array(h["bbox"], dtype=np.float32),
                                score=h.get("score", 0.0),
                            ))

                # -- publish Perception（每次取帧都更新 image，检测结果复用缓存） --
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self._latest = Perception(
                    image=frame_rgb,
                    positions=list(cached_positions),
                    timestamp=time.monotonic(),
                    version=self._version,
                    hands=list(cached_hands),
                )
                self._version += 1

                # -- presence detection（只在有新检测结果时驱动） --
                if do_detect and cached_present_faces:
                    frame_h, frame_w = cached_frame_shape
                    known_count = sum(1 for _, is_known in cached_present_faces.values() if is_known)
                    unknown_count = len(cached_present_faces) - known_count

                    engaged: set[str] = set()
                    if frame_w > 0:
                        for pos in cached_positions:
                            if not pos.face_id:
                                continue
                            face_w = float(pos.bbox[2]) - float(pos.bbox[0])
                            if face_w / frame_w >= self._stranger_min_face_frac:
                                engaged.add(pos.face_id)

                    if frame_count % 50 == 0:
                        self.logger.info("Perceiver frame #%d, faces=%d, known=%d, unknown=%d, version=%d",
                                         frame_count, len(cached_present_faces), known_count, unknown_count, self._version)
                    motion = self._motion
                    if motion:
                        self._presence_detector.update_silent(cached_present_faces, engaged=engaged)
                    else:
                        if self._prev_motion:
                            self._presence_detector.resume_after_motion()
                        for evt in self._presence_detector.update(cached_present_faces, engaged=engaged):
                            self.logger.info("Perceiver event: %s name=%s is_known=%s face_id=%s",
                                             evt.type, evt.name, evt.is_known, evt.face_id)
                            self.push_event(evt)
                    self._prev_motion = motion

                    # -- gesture → face 归属 + 防抖 → 事件 --
                    if cached_hands and not motion:
                        for evt in self._match_gestures(cached_hands, cached_positions, cached_frame_shape):
                            self.logger.info(
                                "Perceiver event: %s name=%s is_known=%s face_id=%s",
                                evt.type, evt.name, evt.is_known, evt.face_id,
                            )
                            self.push_event(evt)

            except Exception:
                self.logger.exception("Perceiver loop error")

            elapsed = time.monotonic() - t_start
            if elapsed < capture_interval:
                time.sleep(capture_interval - elapsed)

        self.logger.debug("Perceiver thread exited")

    def _match_gestures(
        self,
        hands: list[HandGesture],
        positions: list[Position],
        frame_shape: tuple[int, ...],
    ) -> list[PresenceEvent]:
        frame_w = frame_shape[1]
        now = time.monotonic()
        events: list[PresenceEvent] = []

        seen_keys: set[tuple[str, str]] = set()
        for hand in hands:
            face_id = associate_hand_to_face(hand.bbox, positions)
            if face_id is None:
                continue
            pos = get_position_by_face_id(positions, face_id)
            if pos is None:
                continue
            face_w = float(pos.bbox[2]) - float(pos.bbox[0])
            if frame_w <= 0 or face_w / frame_w < self._gesture_min_face_frac:
                continue

            key = (face_id, hand.name)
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
                    pos.display_label or face_id,
                    now,
                    is_known=pos.is_strong_identity,
                    face_id=face_id,
                )
            )

        for stale in [k for k in self._gesture_seen if k not in seen_keys]:
            del self._gesture_seen[stale]

        return events
