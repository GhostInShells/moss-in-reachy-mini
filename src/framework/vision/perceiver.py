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

                positions = []
                h, w = frame.shape[:2]
                for face in faces:
                    embedding = face.normed_embedding.astype(np.float32)
                    name, _score = self.recognizer.match(embedding)

                    center_x = (face.bbox[0] + face.bbox[2]) / 2.0
                    center_y = (face.bbox[1] + face.bbox[3]) / 2.0
                    norm_x = (center_x / w) * 2.0 - 1.0
                    norm_y = (center_y / h) * 2.0 - 1.0
                    center = np.array([norm_x, norm_y], dtype=np.float32)

                    positions.append(Position(
                        bbox=face.bbox,
                        center=center,
                        confidence=face.det_confidence,
                        name=name,
                        embedding=embedding,
                        is_recognized=name is not None,
                    ))

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self._latest = Perception(
                    image=frame_rgb,
                    positions=positions,
                    timestamp=time.monotonic(),
                    version=self._version,
                )
                self._version += 1

                # -- presence detection --
                recognized = {p.name for p in positions if p.is_recognized and p.name}

                if frame_count % 50 == 0:
                    self.logger.info("Perceiver frame #%d, faces=%d, recognized=%d, version=%d",
                                     frame_count, len(positions), len(recognized), self._version)
                    print("[Perceiver] frame #%d, faces=%d, recognized=%d" % (
                        frame_count, len(positions), len(recognized)))
                if self._motion:
                    self._presence_detector.update_silent(recognized)
                else:
                    for evt in self._presence_detector.update(recognized):
                        self.logger.info("Perceiver event: %s name=%s", evt.type, evt.name)
                        print("[Perceiver] event: %s name=%s" % (evt.type, evt.name))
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
