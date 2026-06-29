import logging
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from numpy.typing import NDArray

from framework.vision.gesture_backend import GestureBackend

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task"
)
_DEFAULT_CACHE_DIR = Path.home() / ".cache" / "moss_in_reachy_mini"

# MediaPipe 的 category_name → 我们对外的小写手型名。"None"/"" 视为无手型。
_GESTURE_NAMES = {
    "Open_Palm": "open_palm",
    "Thumb_Up": "thumb_up",
    "Thumb_Down": "thumb_down",
    "Victory": "victory",
    "Pointing_Up": "pointing_up",
    "Closed_Fist": "closed_fist",
    "ILoveYou": "iloveyou",
}


def _download_model(cache_dir: Path, logger: logging.Logger) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / "gesture_recognizer.task"
    if dest.exists():
        try:
            with zipfile.ZipFile(dest, "r"):
                return dest
        except zipfile.BadZipFile:
            logger.warning("Existing gesture model is corrupted, re-downloading")
            dest.unlink()
    logger.info("Downloading gesture_recognizer model to %s ...", dest)
    urllib.request.urlretrieve(_MODEL_URL, dest)
    try:
        with zipfile.ZipFile(dest, "r"):
            pass
    except zipfile.BadZipFile:
        dest.unlink()
        raise RuntimeError("Downloaded gesture model is not a valid zip. Check network and retry.")
    logger.info("Gesture model downloaded to %s (%d bytes)", dest, dest.stat().st_size)
    return dest


class MediaPipeGestureBackend(GestureBackend):
    """MediaPipe Gesture Recognizer 后端，识别静态手型。

    每帧返回手型名(小写)或 None。内部做防抖：同一手型连续 ``confirm_frames``
    帧确认后才触发一次，且每手型有 ``cooldown_s`` 冷却，避免 perceiver 每帧刷事件。
    """

    def __init__(
        self,
        *,
        min_score: float = 0.5,
        confirm_frames: int = 3,
        cooldown_s: float = 3.0,
        model_cache_dir: str | Path | None = None,
        logger: logging.Logger | None = None,
    ):
        self._logger = logger or logging.getLogger("MediaPipeGestureBackend")
        self._min_score = min_score
        self._confirm_frames = confirm_frames
        self._cooldown_s = cooldown_s
        self._model_cache_dir = Path(model_cache_dir) if model_cache_dir else _DEFAULT_CACHE_DIR

        self._recognizer = None  # lazy

        # debounce state
        self._pending: str | None = None
        self._pending_count: int = 0
        self._cooldown_until: dict[str, float] = {}

    # ------------------------------------------------------------------
    # model loading
    # ------------------------------------------------------------------

    def _ensure_loaded(self) -> None:
        if self._recognizer is not None:
            return
        from mediapipe.tasks.python.vision import GestureRecognizer

        self._logger.info("MediaPipeGestureBackend downloading model...")
        model_path = _download_model(self._model_cache_dir, self._logger)
        self._recognizer = GestureRecognizer.create_from_model_path(str(model_path))
        self._logger.info("MediaPipeGestureBackend GestureRecognizer loaded OK")

    @property
    def is_ready(self) -> bool:
        return self._recognizer is not None

    def prepare_async(self) -> None:
        if self._recognizer is not None:
            return
        t = threading.Thread(target=self._ensure_loaded, daemon=True)
        t.start()

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def detect(self, frame_bgr: NDArray[np.uint8]) -> str | None:
        if self._recognizer is None:
            return None
        try:
            return self._detect(frame_bgr)
        except Exception:
            self._logger.warning("MediaPipeGestureBackend.detect() crashed!")
            self._logger.exception("MediaPipeGestureBackend crash in detect")
            return None

    def _detect(self, frame_bgr: NDArray[np.uint8]) -> str | None:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = self._recognizer.recognize(mp_image)

        gesture = self._top_gesture(result)

        if gesture is None:
            self._pending = None
            self._pending_count = 0
            return None

        if gesture == self._pending:
            self._pending_count += 1
        else:
            self._pending = gesture
            self._pending_count = 1

        if self._pending_count < self._confirm_frames:
            return None

        now = time.monotonic()
        if now < self._cooldown_until.get(gesture, 0.0):
            return None

        self._cooldown_until[gesture] = now + self._cooldown_s
        self._logger.info("MediaPipeGestureBackend gesture: %s", gesture)
        return gesture

    def _top_gesture(self, result) -> str | None:
        """取所有手中得分最高、且超过阈值的已知手型。"""
        gestures = getattr(result, "gestures", None)
        if not gestures:
            return None
        best_name: str | None = None
        best_score = self._min_score
        for hand in gestures:
            if not hand:
                continue
            cat = hand[0]
            name = _GESTURE_NAMES.get(cat.category_name)
            if name is not None and cat.score >= best_score:
                best_name = name
                best_score = cat.score
        return best_name

    def close(self) -> None:
        if self._recognizer is not None:
            self._recognizer.close()
            self._recognizer = None
