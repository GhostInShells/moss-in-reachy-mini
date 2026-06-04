import logging
import threading
import time
from collections import deque
from typing import Optional, Tuple

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from insightface.data import image as insight_image
from numpy.typing import NDArray

from framework.vision.frame_source import FrameSource
from framework.vision.models import Perception, Position
from framework.vision.presence_detector import PresenceDetector, PresenceEvent
from framework.vision.recognizer import FaceRecognizer
from framework.vision.wave_detector import WaveDetector


class FaceTracker:
    """轻量人脸空间追踪器。为每张脸分配跨帧稳定的显示名。

    认识的人直接用名字，陌生人分配 visitor_1, visitor_2 等临时 ID。
    通过 bounding box 中心点的空间临近度做跨帧匹配。
    """

    def __init__(self, max_match_distance: float = 0.15, lost_timeout: float = 1.0):
        self._max_dist = max_match_distance
        self._lost_timeout = lost_timeout
        self._next_id = 0
        # tid -> {display_name, is_known, center_x, center_y, last_seen}
        self._entries: dict[int, dict] = {}

    def update(self, detections: list[tuple[float, float, str | None]]) -> tuple[dict[str, bool], list[str | None], list[tuple[str, str, bool]]]:
        """处理一帧检测结果。

        detections: [(center_x, center_y, name_or_none), ...]
        返回:
          - {display_name: is_known}  当前帧所有人的显示名和是否认识
          - [display_name_or_none]  与 detections 一一对应的跟踪显示名
          - [(old_id, new_id, is_known)]  合并事件（visitor 被识别为已知人时）
        """
        now = time.monotonic()
        matched_dets: set[int] = set()
        det_to_tid: dict[int, int] = {}  # det index → internal tid
        merges: list[tuple[str, str, bool]] = []

        # Phase 1: 已知人按名字精确匹配
        for tid, entry in self._entries.items():
            if not entry["is_known"]:
                continue
            for i, (cx, cy, name) in enumerate(detections):
                if i in matched_dets:
                    continue
                if name is not None and name == entry["display_name"]:
                    matched_dets.add(i)
                    det_to_tid[i] = tid
                    entry["center_x"] = cx
                    entry["center_y"] = cy
                    entry["last_seen"] = now
                    break

        # Phase 2: 剩余 entry 按空间临近度匹配
        for tid, entry in self._entries.items():
            if entry["last_seen"] == now:
                continue
            best_i = -1
            best_d = float("inf")
            for i, (cx, cy, name) in enumerate(detections):
                if i in matched_dets:
                    continue
                # 已知人允许空间匹配 detection name=None（识别暂时失败），
                # 但跳过 detection 有不同已知名的情况（不同的人）
                if entry["is_known"] and name is not None and name != entry["display_name"]:
                    continue
                d = ((cx - entry["center_x"]) ** 2 + (cy - entry["center_y"]) ** 2) ** 0.5
                if d < self._max_dist and d < best_d:
                    best_d = d
                    best_i = i

            if best_i >= 0:
                cx, cy, name = detections[best_i]
                matched_dets.add(best_i)
                det_to_tid[best_i] = tid
                entry["center_x"] = cx
                entry["center_y"] = cy
                entry["last_seen"] = now
                if not entry["is_known"] and name is not None:
                    old_name = entry["display_name"]
                    entry["display_name"] = name
                    entry["is_known"] = True
                    merges.append((old_name, name, True))

        # Phase 3: 未匹配的检测 → 新 entry
        for i, (cx, cy, name) in enumerate(detections):
            if i in matched_dets:
                continue
            tid = self._next_id
            self._next_id += 1
            is_known = name is not None
            display_name = name if name is not None else f"visitor_{tid}"
            self._entries[tid] = {
                "display_name": display_name,
                "is_known": is_known,
                "center_x": cx,
                "center_y": cy,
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
        for i in range(len(detections)):
            tid = det_to_tid.get(i)
            if tid is not None and tid in self._entries:
                display_names.append(self._entries[tid]["display_name"])
            else:
                display_names.append(None)

        return summary, display_names, merges


class Perceiver:
    """视觉感知核心。持有 InsightFace + MediaPipe 等模型，独立线程做人脸检测/识别/手势/存在感，产出 Perception 快照。"""

    def __init__(
        self,
        source: FrameSource,
        recognizer: FaceRecognizer,
        *,
        model_name: str = "buffalo_l",
        det_thresh: float = 0.5,
        det_size: Tuple[int, int] = (480, 480),
        fps: float = 8.0,
        logger = None,
    ):
        self.logger = logger or logging.getLogger("Perceiver")
        self._source = source
        self.recognizer = recognizer

        providers = ['CPUExecutionProvider']
        self._app = FaceAnalysis(name=model_name, providers=providers)
        self._app.prepare(ctx_id=-1, det_thresh=det_thresh, det_size=det_size)
        self.logger.info(f"InsightFace model '{model_name}' loaded")

        self._fps = max(1.0, float(fps))
        self._latest: Perception | None = None
        self._version = 0

        # -- detectors --
        self._presence_detector = PresenceDetector(disappear_threshold=3.0)
        self._wave_detector = WaveDetector()
        self._face_tracker = FaceTracker()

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
        self._wave_detector.ensure_loaded_async()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        self.logger.debug("Perceiver started")

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._wave_detector.close()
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
        try:
            bgr_img = cv2.cvtColor(face_img, cv2.COLOR_RGB2BGR)
            faces = self._app.get(bgr_img)
            insight_image.ImageCache.data.clear()
            if len(faces) > 0:
                return faces[0].normed_embedding.astype(np.float32)
            return None
        except Exception:
            self.logger.exception("Error extracting face embedding")
            return None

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
        print("[Perceiver] loop started, fps=%.1f" % self._fps)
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
                    print("[Perceiver] first frame: %s" % shape_str)
                if frame is None:
                    time.sleep(0.01)
                    continue

                faces = self._app.get(frame.copy())
                insight_image.ImageCache.data.clear()

                # -- extract face info: (center_x, center_y, name, bbox, embedding, confidence) --
                h, w = frame.shape[:2]
                face_dets: list[dict] = []
                for face in faces:
                    embedding = face.normed_embedding.astype(np.float32)
                    name, _score = self.recognizer.match(embedding)
                    center_x = (face.bbox[0] + face.bbox[2]) / 2.0
                    center_y = (face.bbox[1] + face.bbox[3]) / 2.0
                    norm_x = (center_x / w) * 2.0 - 1.0
                    norm_y = (center_y / h) * 2.0 - 1.0
                    face_dets.append({
                        "name": name,
                        "center": np.array([norm_x, norm_y], dtype=np.float32),
                        "bbox": face.bbox,
                        "embedding": embedding,
                        "confidence": face.det_confidence,
                    })

                # -- face tracking: assign stable IDs to all faces --
                detections = [(d["center"][0], d["center"][1], d["name"]) for d in face_dets]
                face_ids, display_names, merges = self._face_tracker.update(detections)

                # Handle merges (visitor → known)
                for old_id, new_id, is_known in merges:
                    self._presence_detector.replace_id(old_id, new_id, is_known)

                # Build positions with tracked display names
                positions = []
                for i, d in enumerate(face_dets):
                    tracked_name = display_names[i] if i < len(display_names) else None
                    display_name = tracked_name or d["name"]
                    is_recognized = d["name"] is not None  # recognizer matched
                    positions.append(Position(
                        bbox=d["bbox"],
                        center=d["center"],
                        confidence=d["confidence"],
                        name=display_name,
                        embedding=d["embedding"],
                        is_recognized=is_recognized,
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
                all_ids = set(face_ids.keys())
                known_names = {name for name, k in face_ids.items() if k}
                unknown_count = len(all_ids) - len(known_names)

                if frame_count % 50 == 0:
                    self.logger.info("Perceiver frame #%d, faces=%d, known=%d, unknown=%d, version=%d",
                                     frame_count, len(all_ids), len(known_names), unknown_count, self._version)
                    print("[Perceiver] frame #%d, faces=%d, known=%d, unknown=%d" % (
                        frame_count, len(all_ids), len(known_names), unknown_count))
                if self._motion:
                    self._presence_detector.update_silent(all_ids, known_names)
                else:
                    for evt in self._presence_detector.update(all_ids, known_names):
                        self.logger.info("Perceiver event: %s name=%s is_known=%s", evt.type, evt.name, evt.is_known)
                        print("[Perceiver] event: %s name=%s is_known=%s" % (evt.type, evt.name, evt.is_known))
                        self.push_event(evt)

                # -- wave detection (every frame for FFT sample density) --
                if self._wave_detector.is_ready:
                    try:
                        print("[Perceiver] calling wave_detector.detect(), version=%d" % self._version)
                        if self._wave_detector.detect(frame):
                            self.logger.info("Perceiver event: user_waving")
                            print("[Perceiver] event: user_waving")
                            self.push_event(PresenceEvent("user_waving", "", time.monotonic()))
                    except Exception:
                        print("[Perceiver] wave_detector.detect() crashed!")
                        self.logger.exception("WaveDetector crash in loop")

            except Exception:
                self.logger.exception("Perceiver loop error")

            elapsed = time.monotonic() - t_start
            if elapsed < interval:
                time.sleep(interval - elapsed)

        self.logger.debug("Perceiver thread exited")
