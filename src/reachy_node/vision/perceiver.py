import json
import logging
import threading
import time
import urllib.request
from collections import deque

import cv2
import numpy as np

from reachy_node.vision.base import BasePerceiver
from reachy_node.vision.frame_source import FrameSource
from reachy_node.vision.models import (
    HandGesture,
    Perception,
    Position,
    VisualTrack,
    VisualTrackEvent,
)


class FaceTracker:
    """Lightweight face tracker. Keyed by the face_id assigned by vision_infer, using
    spatial distance for cross-frame matching.

    face_id is kept stable across frames by vision_infer's AnonymousFaceMatcher.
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

        # Phase 0: exact match by face_id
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

        # Phase 1: remaining entries × remaining detections, greedy matching by spatial distance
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

        # Phase 2: unmatched detections → new entry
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

        # Phase 3: clean up timed-out entries → face_ended
        lost = [fid for fid, e in self._entries.items() if now - e["last_seen"] > self._lost_timeout]
        for fid in lost:
            events.append(VisualTrackEvent("face_ended", fid, now))
            del self._entries[fid]

        # Phase 4: still alive but not seen this frame → temporarily_lost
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
    """Core visual perception. Calls vision_infer over HTTP for face detection + gesture, and does tracking locally."""

    def __init__(
        self,
        source: FrameSource,
        *,
        vision_endpoint: str = "http://127.0.0.1:19876",
        http_timeout: float = 2.0,
        capture_fps: float = 30.0,
        detect_fps: float = 5.0,
        face_lost_timeout: float = 1.0,
        logger = None,
        detector = None,
    ):
        self.logger = logger or logging.getLogger("Perceiver")
        self._source = source
        self._detector = detector

        self._vision_endpoint = vision_endpoint.rstrip("/")
        self._http_timeout = http_timeout

        self._capture_fps = max(1.0, float(capture_fps))
        self._detect_fps = max(1.0, float(detect_fps))
        self._latest: Perception | None = None
        self._version = 0

        self._face_tracker = FaceTracker(
            lost_timeout=face_lost_timeout,
        )

        self._last_pos_by_face: dict[str, Position] = {}
        self._face_events: deque[VisualTrackEvent] = deque(maxlen=128)
        self._face_lock = threading.Lock()

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._capture_thread: threading.Thread | None = None
        self._frame_lock = threading.Lock()
        self._captured: tuple[np.ndarray, float] | None = None
        self._detected_at = 0.0
        self._positions: list[Position] = []
        self._hands: list[HandGesture] = []
        self._detection_max_age = max(1.0, face_lost_timeout)

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_event.clear()
        self._capture_thread = threading.Thread(
            target=self._capture_loop, name="reachy-camera", daemon=True,
        )
        self._capture_thread.start()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        self.logger.debug("Perceiver started")

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=self._http_timeout + 1.0)
        if self._capture_thread is not None:
            self._capture_thread.join(timeout=2.0)
        self._source.close()
        self.logger.debug("Perceiver stopped")

    def get_latest(self) -> Perception | None:
        return self._latest

    def get_tracks(self) -> list[VisualTrack]:
        with self._face_lock:
            snap = self._face_tracker.lifecycle_snapshot()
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

    def _capture_loop(self) -> None:
        """Only the camera reader publishes images; HTTP never holds up capture."""
        interval = 1.0 / self._capture_fps
        last_frame_at = time.monotonic()
        stalled = False
        while not self._stop_event.is_set():
            started = time.monotonic()
            try:
                frame = self._source.get_frame()
                read_at = time.monotonic()
                if frame is not None:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    if self._version == 0 or stalled:
                        self.logger.info("Perceiver receiving camera frames: %s", frame.shape)
                    last_frame_at, stalled = read_at, False
                    with self._frame_lock:
                        self._captured = (frame, read_at)
                        fresh_detection = read_at - self._detected_at <= self._detection_max_age
                        self._latest = Perception(
                            image=frame_rgb,
                            positions=list(self._positions) if fresh_detection else [],
                            hands=list(self._hands) if fresh_detection else [],
                            timestamp=read_at, version=self._version,
                        )
                        self._version += 1
                elif not stalled and read_at - last_frame_at >= 10.0:
                    stalled = True
                    self.logger.warning("Perceiver: no camera frames for 10s; check SDK/daemon media backend")
            except Exception:
                self.logger.exception("Perceiver camera read failed")
            self._stop_event.wait(max(0.005, interval - (time.monotonic() - started)))

    def _loop(self) -> None:
        self.logger.info(
            "Perceiver loop started, capture_fps=%.1f detect_fps=%.1f endpoint=%s",
            self._capture_fps, self._detect_fps, self._vision_endpoint,
        )
        detect_interval = 1.0 / self._detect_fps
        last_detect_time = 0.0
        failed = False
        # Intermediate results produced by the most recent detection (positions / hands), reused when not detecting
        cached_positions: list[Position] = []
        cached_hands: list[HandGesture] = []

        while not self._stop_event.is_set():
            t_start = time.monotonic()
            try:
                with self._frame_lock:
                    captured = self._captured
                if captured is None or t_start - captured[1] > self._detection_max_age:
                    self._stop_event.wait(detect_interval)
                    continue
                frame, frame_read_at = captured

                do_detect = (t_start - last_detect_time) >= detect_interval

                if do_detect:
                    # Limit attempts too, so a refused connection is not retried at camera FPS.
                    last_detect_time = t_start
                    if self._detector is not None:
                        result = self._detector.detect(frame)
                    else:
                        _, jpeg_bytes = cv2.imencode(".jpg", frame)
                        result = self._call_vision_infer(jpeg_bytes.tobytes())
                    if result is None:
                        if not failed:
                            self.logger.warning("vision_infer unavailable; camera continues without annotations")
                        failed = True
                        result = {}
                    elif failed:
                        self.logger.info("vision_infer recovered")
                        failed = False
                    if result is not None:
                        frame_h, frame_w = frame.shape[:2]

                        # -- parse face results from vision_infer --
                        face_dets: list[dict] = []
                        for fd in result.get("faces", []):
                            face_id = fd["face_id"]
                            pid = fd.get("person_id")
                            strong_name = fd.get("name")
                            is_known = bool(strong_name)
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
                        with self._face_lock:
                            summary, face_ids, face_events = self._face_tracker.update(detections)

                        # -- build positions --
                        cached_positions = []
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

                # Results carry the age of the frame sent to inference, not response time.
                # The next capture publishes them alongside its own fresh image.
                if do_detect:
                    with self._frame_lock:
                        self._positions = list(cached_positions)
                        self._hands = list(cached_hands)
                        self._detected_at = frame_read_at

            except Exception:
                self.logger.exception("Perceiver loop error")

            elapsed = time.monotonic() - t_start
            if elapsed < detect_interval:
                self._stop_event.wait(detect_interval - elapsed)

        self.logger.debug("Perceiver thread exited")
