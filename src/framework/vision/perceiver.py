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
from framework.vision.gesture_backend import GestureBackend
from framework.vision.models import Perception, Position
from framework.vision.presence_detector import PresenceDetector, PresenceEvent
from framework.vision.recognizer import FaceRecognizer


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
    ):
        self._max_dist = max_match_distance
        self._lost_timeout = lost_timeout
        self._w_space = w_space
        # 当某 (entry, det) 对的 spatial_d 小于此阈值时，空间信号已不可分辨，
        # 退化为纯 embedding 决断（防交叉互换）。
        self._swap_guard_margin = swap_guard_margin
        self._next_id = 0
        # tid -> {track_id, display_name, is_known, center_x, center_y, embedding, last_seen}
        self._entries: dict[int, dict] = {}

    def update(
        self,
        detections: list[tuple[float, float, str | None, Optional[NDArray[np.float32]]]],
    ) -> tuple[dict[str, bool], list[str | None], list[str | None], list[tuple[str, str, bool]]]:
        """处理一帧检测结果。

        detections: [(center_x, center_y, name_or_none, embedding_or_none), ...]
        返回:
          - {display_name: is_known}            当前帧所有人的显示名和是否认识
          - [display_name_or_none]              与 detections 一一对应的跟踪显示名
          - [track_id_or_none]                  与 detections 一一对应的稳定 track_id
          - [(old_name, new_name, is_known)]    合并事件（visitor 被识别为已知人时）
        """
        now = time.monotonic()
        matched_dets: set[int] = set()
        det_to_tid: dict[int, int] = {}  # det index → internal tid
        merges: list[tuple[str, str, bool]] = []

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
                    entry["last_seen"] = now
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
            entry = self._entries[tid]
            cx, cy, name, emb = detections[i]
            matched_dets.add(i)
            det_to_tid[i] = tid
            entry["center_x"] = cx
            entry["center_y"] = cy
            if emb is not None:
                entry["embedding"] = emb
            entry["last_seen"] = now
            if not entry["is_known"] and name is not None:
                old_name = entry["display_name"]
                entry["display_name"] = name
                entry["is_known"] = True
                merges.append((old_name, name, True))

        # Phase 3: 未匹配的检测 → 新 entry
        for i, (cx, cy, name, emb) in enumerate(detections):
            if i in matched_dets:
                continue
            tid = self._next_id
            self._next_id += 1
            is_known = name is not None
            display_name = name if name is not None else f"visitor_{tid}"
            self._entries[tid] = {
                "track_id": f"track_{tid}",
                "display_name": display_name,
                "is_known": is_known,
                "center_x": cx,
                "center_y": cy,
                "embedding": emb,
                "last_seen": now,
            }
            det_to_tid[i] = tid

        # Phase 4: 清理超时 entry
        lost = [tid for tid, e in self._entries.items() if now - e["last_seen"] > self._lost_timeout]
        for tid in lost:
            del self._entries[tid]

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

        return summary, display_names, track_ids, merges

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
        recognizer: FaceRecognizer,
        *,
        face_backend: FaceBackend,
        gesture_backend: GestureBackend,
        fps: float = 15.0,
        face_lost_timeout: float = 1.0,
        disappear_threshold: float = 3.0,
        w_space: float = 0.7,
        swap_guard_margin: float = 0.03,
        logger = None,
    ):
        self.logger = logger or logging.getLogger("Perceiver")
        self._source = source
        self.recognizer = recognizer

        self._face_backend = face_backend
        self._gesture_backend = gesture_backend

        self._fps = max(1.0, float(fps))
        self._latest: Perception | None = None
        self._version = 0

        # -- detectors (阈值可由 mode 注入，见 visual-track-foundation Key Decision #7) --
        self._presence_detector = PresenceDetector(disappear_threshold=disappear_threshold)
        self._face_tracker = FaceTracker(
            lost_timeout=face_lost_timeout,
            w_space=w_space,
            swap_guard_margin=swap_guard_margin,
        )

        # -- event queue (thread-safe) --
        self._events: deque[PresenceEvent] = deque(maxlen=64)
        self._events_lock = threading.Lock()

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        # -- motion gate --
        self._motion = False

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

                # -- extract face info: (name, bbox, embedding, confidence) --
                face_dets: list[dict] = []
                for face in face_results:
                    name, _score = self.recognizer.match(face.embedding)
                    face_dets.append({
                        "name": name,
                        "center": face.center_norm,
                        "bbox": face.bbox,
                        "embedding": face.embedding,
                        "confidence": face.confidence,
                    })

                # -- face tracking: assign stable track_id + display name --
                detections = [
                    (d["center"][0], d["center"][1], d["name"], d["embedding"])
                    for d in face_dets
                ]
                _summary, display_names, track_ids, merges = self._face_tracker.update(detections)

                # Handle merges (visitor → known): 迁移 PresenceDetector 状态。
                # track_id 不变，仅显示名变化（Phase 2 起删除此迁移路径）。
                for old_id, new_id, is_known in merges:
                    self._presence_detector.replace_id(old_id, new_id, is_known)

                # Build positions with tracked track_id / display label / strong identity
                positions = []
                for i, d in enumerate(face_dets):
                    display_name = (display_names[i] if i < len(display_names) else None) or d["name"]
                    track_id = track_ids[i] if i < len(track_ids) else None
                    strong_name = d["name"]  # recognizer 命中的强身份
                    positions.append(Position(
                        bbox=d["bbox"],
                        center=d["center"],
                        confidence=d["confidence"],
                        embedding=d["embedding"],
                        track_id=track_id,
                        display_label=display_name,
                        strong_identity_name=strong_name,
                        is_strong_identity=strong_name is not None,
                    ))

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self._latest = Perception(
                    image=frame_rgb,
                    positions=positions,
                    timestamp=time.monotonic(),
                    version=self._version,
                )
                self._version += 1

                # -- presence detection: all faces (known + unknown) --
                all_ids = set(_summary.keys())
                known_names = {name for name, k in _summary.items() if k}
                unknown_count = len(all_ids) - len(known_names)

                if frame_count % 50 == 0:
                    self.logger.info("Perceiver frame #%d, faces=%d, known=%d, unknown=%d, version=%d",
                                     frame_count, len(all_ids), len(known_names), unknown_count, self._version)
                if self._motion:
                    self._presence_detector.update_silent(all_ids, known_names)
                else:
                    for evt in self._presence_detector.update(all_ids, known_names):
                        self.logger.info("Perceiver event: %s name=%s is_known=%s", evt.type, evt.name, evt.is_known)
                        self.push_event(evt)

                # -- gesture detection (static hand-shape, every frame) --
                try:
                    gesture = self._gesture_backend.detect(frame)
                    if gesture:
                        self.logger.info("Perceiver event: gesture_%s", gesture)
                        self.push_event(PresenceEvent(f"gesture_{gesture}", "", time.monotonic()))
                except Exception:
                    self.logger.warning("gesture_backend.detect() crashed!")
                    self.logger.exception("GestureBackend crash in loop")

            except Exception:
                self.logger.exception("Perceiver loop error")

            elapsed = time.monotonic() - t_start
            if elapsed < interval:
                time.sleep(interval - elapsed)

        self.logger.debug("Perceiver thread exited")
