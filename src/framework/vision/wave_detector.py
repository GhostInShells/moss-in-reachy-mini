import logging
import os
import time
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

logger = logging.getLogger(__name__)

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
_DEFAULT_CACHE_DIR = Path.home() / ".cache" / "moss_in_reachy_mini"


def _download_model(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / "hand_landmarker.task"
    if dest.exists():
        return dest
    logger.info("Downloading hand_landmarker model to %s ...", dest)
    urllib.request.urlretrieve(_MODEL_URL, dest)
    logger.info("Model downloaded to %s", dest)
    return dest


class WaveDetector:
    """基于 MediaPipe HandLandmarker 的挥手检测。

    跟踪手腕 landmark 的 x 坐标轨迹，检测水平方向往复运动（waving），
    连续 confirm_frames 帧确认后触发，触发后冷却 cooldown_s 秒。

    HandLandmarker 在首次 detect() 时懒加载（含模型下载）。
    """

    def __init__(
        self,
        confirm_frames: int = 5,
        cooldown_s: float = 30.0,
        direction_changes_min: int = 3,
        hand_roi_top: float = 0.0,
        hand_roi_bottom: float = 0.7,
        model_cache_dir: str | Path | None = None,
    ):
        self._confirm_frames = confirm_frames
        self._cooldown_s = cooldown_s
        self._direction_changes_min = direction_changes_min
        self._hand_roi_top = hand_roi_top
        self._hand_roi_bottom = hand_roi_bottom
        self._model_cache_dir = Path(model_cache_dir) if model_cache_dir else _DEFAULT_CACHE_DIR

        self._hand_landmarker = None  # 懒加载

        self._wrist_history: deque[float] = deque(maxlen=15)
        self._waving_counter: int = 0
        self._cooldown_until: float = 0.0

    def _ensure_loaded(self) -> None:
        if self._hand_landmarker is not None:
            return
        from mediapipe.tasks.python.vision import HandLandmarker

        model_path = _download_model(self._model_cache_dir)
        self._hand_landmarker = HandLandmarker.create_from_model_path(str(model_path))
        logger.info("HandLandmarker loaded")

    def detect(self, frame_bgr: np.ndarray) -> bool:
        now = time.monotonic()
        if now < self._cooldown_until:
            self._wrist_history.clear()
            self._waving_counter = 0
            return False

        h, w = frame_bgr.shape[:2]
        roi_top = int(h * self._hand_roi_top)
        roi_bottom = int(h * self._hand_roi_bottom)
        roi = frame_bgr[roi_top:roi_bottom, :]

        if roi.size == 0:
            return False

        self._ensure_loaded()

        frame_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = self._hand_landmarker.detect(mp_image)

        if not result.hand_landmarks:
            self._wrist_history.clear()
            self._waving_counter = 0
            return False

        # wrist = landmark 0
        wrist_x = result.hand_landmarks[0][0].x
        self._wrist_history.append(wrist_x)

        if self._is_waving():
            self._waving_counter += 1
        else:
            self._waving_counter = max(0, self._waving_counter - 1)

        if self._waving_counter >= self._confirm_frames:
            self._waving_counter = 0
            self._wrist_history.clear()
            self._cooldown_until = now + self._cooldown_s
            return True

        return False

    def _is_waving(self) -> bool:
        """判断手腕轨迹是否表现为 waving（水平往复运动）。"""
        if len(self._wrist_history) < 5:
            return False

        history = list(self._wrist_history)
        changes = 0
        prev_direction = 0
        for i in range(1, len(history)):
            diff = history[i] - history[i - 1]
            direction = 1 if diff > 0.005 else -1 if diff < -0.005 else 0
            if direction != 0 and direction != prev_direction:
                changes += 1
            if direction != 0:
                prev_direction = direction

        return changes >= self._direction_changes_min

    def close(self) -> None:
        if self._hand_landmarker is not None:
            self._hand_landmarker.close()
            self._hand_landmarker = None
