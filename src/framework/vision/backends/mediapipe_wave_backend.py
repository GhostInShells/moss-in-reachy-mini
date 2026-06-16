import logging

import numpy as np
from numpy.typing import NDArray

from framework.vision.wave_detector import WaveDetector


class MediaPipeWaveBackend:
    """Thin proxy over WaveDetector implementing the GestureBackend interface."""

    def __init__(self, *, logger: logging.Logger | None = None):
        self._logger = logger or logging.getLogger("MediaPipeWaveBackend")
        self._wave_detector = WaveDetector(logger=self._logger)

    def detect(self, frame_bgr: NDArray[np.uint8]) -> bool:
        if not self._wave_detector.is_ready:
            return False
        try:
            return self._wave_detector.detect(frame_bgr)
        except Exception:
            self._logger.warning("MediaPipeWaveBackend.detect() crashed!")
            self._logger.exception("MediaPipeWaveBackend crash in detect")
            return False

    def prepare_async(self) -> None:
        self._wave_detector.ensure_loaded_async()

    def close(self) -> None:
        self._wave_detector.close()
