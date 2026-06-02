import logging
import os
import time
import urllib.request
import zipfile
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
        try:
            with zipfile.ZipFile(dest, "r"):
                return dest
        except zipfile.BadZipFile:
            logger.warning("Existing model file is corrupted, re-downloading")
            dest.unlink()
    logger.info("Downloading hand_landmarker model to %s ...", dest)
    urllib.request.urlretrieve(_MODEL_URL, dest)
    try:
        with zipfile.ZipFile(dest, "r"):
            pass
    except zipfile.BadZipFile:
        dest.unlink()
        raise RuntimeError(f"Downloaded model file is not a valid zip. Please check network and retry.")
    logger.info("Model downloaded to %s (%d bytes)", dest, dest.stat().st_size)
    return dest


class WaveDetector:
    """基于 MediaPipe HandLandmarker 的挥手检测。

    跟踪手腕 landmark 的 x 坐标轨迹，检测水平方向往复运动（waving），
    连续 confirm_frames 帧确认后触发，触发后冷却 cooldown_s 秒。

    HandLandmarker 在首次 detect() 时懒加载（含模型下载）。
    """

    def __init__(
        self,
        confirm_frames: int = 3,
        cooldown_s: float = 30.0,
        direction_changes_min: int = 2,
        hand_roi_top: float = 0.0,
        hand_roi_bottom: float = 1.0,
        model_cache_dir: str | Path | None = None,
    ):
        self._confirm_frames = confirm_frames
        self._cooldown_s = cooldown_s
        self._direction_changes_min = direction_changes_min
        self._hand_roi_top = hand_roi_top
        self._hand_roi_bottom = hand_roi_bottom
        self._model_cache_dir = Path(model_cache_dir) if model_cache_dir else _DEFAULT_CACHE_DIR

        self._hand_landmarker = None  # 懒加载

        self._wrist_history: deque[float] = deque(maxlen=20)
        self._waving_counter: int = 0
        self._cooldown_until: float = 0.0
        self._detect_count: int = 0  # 临时诊断用

    def _ensure_loaded(self) -> None:
        if self._hand_landmarker is not None:
            return
        from mediapipe.tasks.python.vision import HandLandmarker

        print("[WaveDetector] downloading model...")
        model_path = _download_model(self._model_cache_dir)
        print("[WaveDetector] model ready: %s" % model_path)
        self._hand_landmarker = HandLandmarker.create_from_model_path(str(model_path))
        print("[WaveDetector] HandLandmarker loaded OK")
        logger.info("HandLandmarker loaded")

    @property
    def is_ready(self) -> bool:
        return self._hand_landmarker is not None

    def ensure_loaded_async(self) -> None:
        """在后台线程中预加载模型，不阻塞调用者。"""
        if self._hand_landmarker is not None:
            return
        import threading
        t = threading.Thread(target=self._ensure_loaded, daemon=True)
        t.start()

    def detect(self, frame_bgr: np.ndarray) -> bool:
        now = time.monotonic()
        self._detect_count += 1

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

        # 每隔 30 次检测打一次状态
        if self._detect_count % 30 == 0:
            has_hand = bool(result.hand_landmarks)
            print("[WaveDetector] detect #%d, hand_found=%s, waving_counter=%d, wrist_history=%d" % (
                self._detect_count, has_hand, self._waving_counter, len(self._wrist_history)))

        if not result.hand_landmarks:
            self._wrist_history.clear()
            self._waving_counter = max(0, self._waving_counter - 1)  # 没手时缓慢衰减
            return False

        # wrist = landmark 0
        wrist_x = result.hand_landmarks[0][0].x
        self._wrist_history.append(wrist_x)

        if self._is_waving():
            self._waving_counter += 1
            print("[WaveDetector] waving! counter=%d/%d" % (self._waving_counter, self._confirm_frames))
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

        # 整体振幅不够 → 过滤打字等小范围动作
        if max(history) - min(history) < 0.05:
            return False

        changes = 0
        prev_direction = 0
        for i in range(1, len(history)):
            diff = history[i] - history[i - 1]
            direction = 1 if diff > 0.008 else -1 if diff < -0.008 else 0
            if direction != 0 and direction != prev_direction:
                changes += 1
            if direction != 0:
                prev_direction = direction

        return changes >= self._direction_changes_min

    def close(self) -> None:
        if self._hand_landmarker is not None:
            self._hand_landmarker.close()
            self._hand_landmarker = None
