import logging
import os
import time
import urllib.request
import zipfile
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
_DEFAULT_CACHE_DIR = Path.home() / ".cache" / "moss_in_reachy_mini"


def _download_model(cache_dir: Path, _logger: logging.Logger) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / "hand_landmarker.task"
    if dest.exists():
        try:
            with zipfile.ZipFile(dest, "r"):
                return dest
        except zipfile.BadZipFile:
            _logger.warning("Existing model file is corrupted, re-downloading")
            dest.unlink()
    _logger.info("Downloading hand_landmarker model to %s ...", dest)
    urllib.request.urlretrieve(_MODEL_URL, dest)
    try:
        with zipfile.ZipFile(dest, "r"):
            pass
    except zipfile.BadZipFile:
        dest.unlink()
        raise RuntimeError(f"Downloaded model file is not a valid zip. Please check network and retry.")
    _logger.info("Model downloaded to %s (%d bytes)", dest, dest.stat().st_size)
    return dest


class _HandState:
    """Per-hand tracking state."""

    __slots__ = ("handedness", "samples", "last_x", "last_y", "lost_since")

    def __init__(self, handedness: str, x: float, y: float, t: float):
        self.handedness = handedness
        self.samples: list[tuple[float, float, float]] = [(t, x, y)]
        self.last_x = x
        self.last_y = y
        self.lost_since: float = 0.0  # monotonic timestamp when first lost, 0 = visible


class WaveDetector:
    """Multi-hand hybrid wave detection.

    Tracks every hand independently using (handedness + spatial proximity)
    as an identity key.  Each hand maintains its own sample buffer and is
    checked for waving on every frame.  ANY hand waving triggers detection.

    Detection pipeline per hand:
    1. Spatial bounding-box: reject too small (jitter) or too large (walking)
    2. Centroid drift: reject if hand translates across frame (walking person)
    3. FFT periodicity (primary): spectral peak + concentration in 1.5–5 Hz band
    4. Direction changes (confirmation): loose count of reversals
    """

    def __init__(
        self,
        # -- legacy params kept for API compatibility --
        confirm_frames: int = 3,
        cooldown_s: float = 3.0,
        direction_changes_min: int = 2,
        # -- ROI --
        hand_roi_top: float = 0.0,
        hand_roi_bottom: float = 1.0,
        # -- model --
        model_cache_dir: str | Path | None = None,
        # -- spatial --
        window_s: float = 2.0,
        min_displacement: float = 0.02,
        max_displacement: float = 0.45,
        max_centroid_drift: float = 0.15,
        # -- direction changes (loose confirmation) --
        min_direction_changes: int = 3,
        direction_dead_zone: float = 0.02,
        # -- FFT (primary periodicity check) --
        use_fft: bool = True,
        min_freq: float = 1.5,
        max_freq: float = 5.0,
        min_spectral_ratio: float = 2.0,
        min_spectral_concentration: float = 0.35,
        # -- hand tracking --
        hand_lost_timeout: float = 0.5,
        max_match_distance: float = 0.20,
        salience_ratio: float = 2.0,
        # -- logging --
        logger: logging.Logger | None = None,
    ):
        self._logger = logger or logging.getLogger(__name__)

        # legacy
        self._cooldown_s = cooldown_s
        # ROI
        self._hand_roi_top = hand_roi_top
        self._hand_roi_bottom = hand_roi_bottom
        self._model_cache_dir = Path(model_cache_dir) if model_cache_dir else _DEFAULT_CACHE_DIR

        # spatial
        self._window_s = window_s
        self._min_displacement = min_displacement
        self._max_displacement = max_displacement
        self._max_centroid_drift = max_centroid_drift

        # direction changes
        self._min_direction_changes = min_direction_changes
        self._direction_dead_zone = direction_dead_zone

        # FFT
        self._use_fft = use_fft
        self._min_freq = min_freq
        self._max_freq = max_freq
        self._min_spectral_ratio = min_spectral_ratio
        self._min_spectral_concentration = min_spectral_concentration

        # hand tracking
        self._hand_lost_timeout = hand_lost_timeout
        self._max_match_distance = max_match_distance
        self._salience_ratio = salience_ratio

        self._hand_landmarker = None  # lazy

        self._hands: list[_HandState] = []
        self._cooldown_until: float = 0.0
        self._detect_count: int = 0

        # diagnostics (reflect the last hand that was checked for waving)
        self._last_direction_changes: int = 0
        self._last_displacement: float = 0.0
        self._last_drift: float = 0.0
        self._last_amp: float = 0.0
        self._last_peak_freq: float = 0.0
        self._last_ratio: float = 0.0
        self._last_num_hands: int = -1  # track transitions

    def _ensure_loaded(self) -> None:
        if self._hand_landmarker is not None:
            return
        from mediapipe.tasks.python.vision import HandLandmarker

        self._logger.info("WaveDetector downloading model...")
        model_path = _download_model(self._model_cache_dir, self._logger)
        self._logger.info("WaveDetector model ready: %s", model_path)
        self._hand_landmarker = HandLandmarker.create_from_model_path(str(model_path))
        self._logger.info("WaveDetector HandLandmarker loaded OK")

    @property
    def is_ready(self) -> bool:
        return self._hand_landmarker is not None

    def ensure_loaded_async(self) -> None:
        if self._hand_landmarker is not None:
            return
        import threading
        t = threading.Thread(target=self._ensure_loaded, daemon=True)
        t.start()

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def detect(self, frame_bgr: np.ndarray) -> bool:
        now = time.monotonic()
        self._detect_count += 1

        if now < self._cooldown_until:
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

        num_hands = len(result.hand_landmarks) if result.hand_landmarks else 0

        # Log hand-count transitions at INFO level
        if num_hands != self._last_num_hands:
            self._logger.info("WaveDetector hands: %d -> %d (frame #%d, tracked=%d)",
                             self._last_num_hands, num_hands, self._detect_count, len(self._hands))
            self._last_num_hands = num_hands

        if num_hands == 0:
            # Mark all hands as lost
            for st in self._hands:
                if st.lost_since == 0.0:
                    st.lost_since = now
            self._purge_lost_hands(now)
            return False

        # -- extract detected hands --
        detected = self._extract_detections(result)

        # -- match to existing tracked hands --
        matched = self._match_hands(detected, now)

        # -- create new states for unmatched detections --
        for i, (hand_lm, handedness, wx, wy, _area) in enumerate(detected):
            if i not in matched:
                self._hands.append(_HandState(handedness, wx, wy, now))

        # -- mark unmatched tracked hands as lost --
        matched_states = {matched[i] for i in matched}
        for st in self._hands:
            if st not in matched_states and st.lost_since == 0.0:
                st.lost_since = now

        self._purge_lost_hands(now)

        # -- prune old samples --
        cutoff = now - self._window_s
        for st in self._hands:
            st.samples = [(t, x, y) for t, x, y in st.samples if t >= cutoff]

        # -- check each hand for waving --
        for st in self._hands:
            if len(st.samples) >= 8:
                if self._is_waving(st.samples):
                    self._logger.info("WaveDetector WAVING by %s hand! disp=%.4f drift=%.4f dir=%d",
                                       st.handedness, self._last_displacement,
                                       self._last_drift, self._last_direction_changes)
                    self._cooldown_until = now + self._cooldown_s
                    self._hands.clear()
                    return True

        # Periodic INFO-level summary
        if self._detect_count % 60 == 0:
            sample_info = ", ".join(
                f"{st.handedness}#{i}={len(st.samples)}" for i, st in enumerate(self._hands)
            ) if self._hands else "none"
            self._logger.info("WaveDetector summary frame=%d mp_hands=%d tracked=%d samples=[%s]",
                             self._detect_count, num_hands, len(self._hands), sample_info)

        return False

    # ------------------------------------------------------------------
    # detection pipeline (per-hand)
    # ------------------------------------------------------------------

    def _is_waving(self, samples: list[tuple[float, float, float]]) -> bool:
        """Run the hybrid detection pipeline on a hand's samples.

        Order: spatial → drift → FFT (primary periodicity) → direction changes (loose confirm).
        """
        xs = np.array([s[1] for s in samples])
        ys = np.array([s[2] for s in samples])
        n = len(samples)
        dur = samples[-1][0] - samples[0][0]

        # ---- 1. Spatial displacement ----
        x_range = float(np.max(xs) - np.min(xs))
        y_range = float(np.max(ys) - np.min(ys))
        displacement = max(x_range, y_range)
        self._last_displacement = displacement

        if displacement < self._min_displacement:
            self._logger.info("WaveDetector REJECT disp=%.4f < min=%.2f (samples=%d dur=%.1fs)",
                              displacement, self._min_displacement, n, dur)
            return False
        if displacement > self._max_displacement:
            self._logger.info("WaveDetector REJECT disp=%.4f > max=%.2f (walking?)",
                              displacement, self._max_displacement)
            return False

        # ---- 2. Centroid drift ----
        mid = n // 2
        cx1 = float(np.mean(xs[:mid]))
        cy1 = float(np.mean(ys[:mid]))
        cx2 = float(np.mean(xs[mid:]))
        cy2 = float(np.mean(ys[mid:]))
        drift = np.sqrt((cx2 - cx1) ** 2 + (cy2 - cy1) ** 2)
        self._last_drift = drift

        if drift > self._max_centroid_drift:
            self._logger.info("WaveDetector REJECT drift=%.4f > max=%.2f",
                              drift, self._max_centroid_drift)
            return False

        # ---- 3. FFT periodicity (primary) ----
        if self._use_fft:
            is_periodic, amp, peak_freq, ratio = self._fft_check(samples)
            self._last_amp = amp
            self._last_peak_freq = peak_freq
            self._last_ratio = ratio
            if not is_periodic:
                self._logger.info(
                    "WaveDetector REJECT FFT amp=%.4f peak_freq=%.1fHz ratio=%.2f "
                    "(need ratio>=%.1f conc>=%.2f) samples=%d dur=%.1fs disp=%.4f",
                    amp, peak_freq, ratio,
                    self._min_spectral_ratio, self._min_spectral_concentration,
                    n, dur, displacement)
                return False

        # ---- 4. Direction changes (loose confirmation) ----
        primary = xs if x_range >= y_range else ys
        primary = self._median_filter(primary)
        direction_changes = self._count_direction_changes(primary, self._direction_dead_zone)
        self._last_direction_changes = direction_changes

        if direction_changes < self._min_direction_changes:
            self._logger.info("WaveDetector REJECT dir_changes=%d < min=%d (dz=%.3f) disp=%.4f",
                              direction_changes, self._min_direction_changes,
                              self._direction_dead_zone, displacement)
            return False

        self._logger.info("WaveDetector WAVE DETECTED! disp=%.4f drift=%.4f "
                          "fft_freq=%.1fHz fft_ratio=%.2f dir_changes=%d samples=%d dur=%.1fs",
                          displacement, drift, self._last_peak_freq, self._last_ratio,
                          direction_changes, n, dur)
        return True

    @staticmethod
    def _median_filter(signal: np.ndarray, kernel: int = 3) -> np.ndarray:
        if len(signal) < kernel:
            return signal.copy()
        half = kernel // 2
        padded = np.pad(signal, half, mode='edge')
        windows = np.lib.stride_tricks.sliding_window_view(padded, kernel)
        return np.median(windows, axis=1)

    @staticmethod
    def _count_direction_changes(signal: np.ndarray, dead_zone: float) -> int:
        """Count direction reversals with hysteresis dead-zone."""
        if len(signal) < 3:
            return 0

        changes = 0
        state = None  # 'up' or 'down'
        extremum = signal[0]

        for v in signal[1:]:
            if state is None:
                if v > extremum + dead_zone:
                    state = 'up'
                    extremum = v
                elif v < extremum - dead_zone:
                    state = 'down'
                    extremum = v
                continue

            if state == 'up':
                if v > extremum:
                    extremum = v
                elif v < extremum - dead_zone:
                    state = 'down'
                    extremum = v
                    changes += 1
            else:  # down
                if v < extremum:
                    extremum = v
                elif v > extremum + dead_zone:
                    state = 'up'
                    extremum = v
                    changes += 1

        return changes

    def _fft_check(self, samples: list[tuple[float, float, float]]) -> tuple[bool, float, float, float]:
        """Run FFT on the dominant axis. Returns (is_periodic, amp, peak_freq, ratio).

        Two criteria must both pass:
        - Spectral ratio: peak power / mean power >= min_spectral_ratio
        - Spectral concentration: fraction of band power near the peak >= min_spectral_concentration

        Concentration prevents broadband noise (which lacks a single dominant frequency)
        from passing the ratio check alone.
        """
        ts = np.array([s[0] for s in samples])
        xs = np.array([s[1] for s in samples])
        ys = np.array([s[2] for s in samples])

        xs -= np.mean(xs)
        ys -= np.mean(ys)

        if np.max(np.abs(xs)) >= np.max(np.abs(ys)):
            signal = xs
        else:
            signal = ys

        amp = float(np.max(np.abs(signal)))

        n_orig = len(signal)
        n_interp = max(n_orig, 32)
        t_uniform = np.linspace(ts[0], ts[-1], n_interp)
        signal_uniform = np.interp(t_uniform, ts, signal)

        dt = (ts[-1] - ts[0]) / (n_interp - 1)
        freqs = np.fft.rfftfreq(n_interp, dt)
        fft = np.abs(np.fft.rfft(signal_uniform))

        band = (freqs >= self._min_freq) & (freqs <= self._max_freq)
        if not np.any(band):
            return False, amp, 0.0, 0.0

        band_peak = float(np.max(fft[band]))
        peak_idx = int(np.argmax(fft[band]))
        peak_freq = float(freqs[band][peak_idx])
        mean_power = float(np.mean(fft[1:]))
        ratio = band_peak / (mean_power + 1e-10)

        if ratio < self._min_spectral_ratio:
            return False, amp, peak_freq, ratio

        # Spectral concentration: how much band power is near the peak frequency.
        # Periodic signals concentrate power; noise spreads it across the band.
        narrow = (freqs >= peak_freq * 0.65) & (freqs <= peak_freq * 1.35)
        narrow_power = float(np.sum(fft[narrow]))
        band_power = float(np.sum(fft[band]))
        concentration = narrow_power / (band_power + 1e-10)

        if concentration < self._min_spectral_concentration:
            return False, amp, peak_freq, ratio

        return True, amp, peak_freq, ratio

    # ------------------------------------------------------------------
    # hand tracking
    # ------------------------------------------------------------------

    @staticmethod
    def _hand_area(hand_lm) -> float:
        xs = [lm.x for lm in hand_lm]
        ys = [lm.y for lm in hand_lm]
        return (max(xs) - min(xs)) * (max(ys) - min(ys))

    def _extract_detections(self, result) -> list[tuple]:
        """Extract (hand_lm, handedness, wrist_x, wrist_y, area) for each hand."""
        hands = result.hand_landmarks
        handedness_list = result.handedness
        out = []
        for i, h in enumerate(hands):
            handedness = handedness_list[i][0].category_name if handedness_list else "Unknown"
            wx, wy = float(h[0].x), float(h[0].y)
            area = self._hand_area(h)
            out.append((h, handedness, wx, wy, area))
        return out

    def _match_hands(self, detected: list, now: float) -> dict[int, _HandState]:
        """Match detected hands to existing tracked states.

        Returns dict: detection_index -> _HandState that was updated.

        A tracked hand is matched to the closest detected hand of the same
        handedness within ``_max_match_distance``.  If the closest match is
        too far, the tracked hand is NOT matched (treated as lost).
        """
        matched: dict[int, _HandState] = {}
        max_dist_sq = self._max_match_distance ** 2

        for st in self._hands:
            best_idx = -1
            best_dist = float("inf")
            for i, (_hlm, handedness, wx, wy, _area) in enumerate(detected):
                if i in matched:
                    continue
                if handedness == st.handedness:
                    d = (wx - st.last_x) ** 2 + (wy - st.last_y) ** 2
                    if d < best_dist:
                        best_dist = d
                        best_idx = i

            if best_idx >= 0 and best_dist < max_dist_sq:
                matched[best_idx] = st
                _hlm, _hn, wx, wy, _area = detected[best_idx]
                st.last_x = wx
                st.last_y = wy
                st.samples.append((now, wx, wy))
                st.lost_since = 0.0

        return matched

    def _purge_lost_hands(self, now: float) -> None:
        self._hands = [st for st in self._hands
                       if st.lost_since == 0.0 or (now - st.lost_since) <= self._hand_lost_timeout]

    # ------------------------------------------------------------------
    # public accessors (for debug / visualization)
    # ------------------------------------------------------------------

    @property
    def hands(self) -> list[_HandState]:
        return self._hands

    @property
    def samples(self) -> list[tuple[float, float, float]]:
        """Concatenated samples from all tracked hands (for backward compat)."""
        out = []
        for st in self._hands:
            out.extend(st.samples)
        return out

    @property
    def tracked_handedness(self) -> str | None:
        """Handedness of the first tracked hand, if any."""
        return self._hands[0].handedness if self._hands else None

    @property
    def last_direction_changes(self) -> int:
        return self._last_direction_changes

    @property
    def last_displacement(self) -> float:
        return self._last_displacement

    @property
    def last_drift(self) -> float:
        return self._last_drift

    @property
    def last_fft_amp(self) -> float:
        return self._last_amp

    @property
    def last_fft_peak_freq(self) -> float:
        return self._last_peak_freq

    @property
    def last_fft_ratio(self) -> float:
        return self._last_ratio

    @property
    def cooldown_remaining(self) -> float:
        return max(0.0, self._cooldown_until - time.monotonic())

    def close(self) -> None:
        if self._hand_landmarker is not None:
            self._hand_landmarker.close()
            self._hand_landmarker = None
