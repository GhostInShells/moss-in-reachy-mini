"""Wave detection debug — multi-hand tracking + hybrid detection.

Press 'q' quit, 'r' reset cooldown, 't' toggle FFT requirement.
"""

import sys
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

_HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

_HAND_COLORS = [
    (0, 255, 0),    # green
    (255, 0, 255),  # magenta
    (0, 255, 255),  # yellow
    (255, 128, 0),  # orange
    (128, 255, 0),  # lime
    (0, 128, 255),  # blue
    (255, 0, 128),  # pink
    (128, 0, 255),  # purple
]


def draw_landmarks(frame, hand_landmarks, color=(0, 255, 0)):
    h, w = frame.shape[:2]
    points = []
    for lm in hand_landmarks:
        x, y = int(lm.x * w), int(lm.y * h)
        points.append((x, y))
        cv2.circle(frame, (x, y), 3, color, -1)
    for s, e in _HAND_CONNECTIONS:
        if s < len(points) and e < len(points):
            cv2.line(frame, points[s], points[e], color, 2)


class DebugWaveDetector:
    """Hybrid wave detection matching WaveDetector algorithm (synced)."""

    def __init__(
        self,
        window_s: float = 2.0,
        min_displacement: float = 0.02,
        max_displacement: float = 0.45,
        max_centroid_drift: float = 0.15,
        min_direction_changes: int = 3,
        direction_dead_zone: float = 0.02,
        use_fft: bool = True,
        min_freq: float = 1.5,
        max_freq: float = 5.0,
        min_spectral_ratio: float = 2.0,
        min_spectral_concentration: float = 0.35,
        cooldown_s: float = 3.0,
    ):
        self._window_s = window_s
        self._min_displacement = min_displacement
        self._max_displacement = max_displacement
        self._max_centroid_drift = max_centroid_drift
        self._min_direction_changes = min_direction_changes
        self._direction_dead_zone = direction_dead_zone
        self._use_fft = use_fft
        self._min_freq = min_freq
        self._max_freq = max_freq
        self._min_spectral_ratio = min_spectral_ratio
        self._min_spectral_concentration = min_spectral_concentration
        self._cooldown_s = cooldown_s

        self._samples: list[tuple[float, float, float]] = []  # (t, x, y)
        self._cooldown_until = 0.0

        # diagnostics
        self._last_direction_changes: int = 0
        self._last_displacement: float = 0.0
        self._last_drift: float = 0.0
        self._last_fft_amp: float = 0.0
        self._last_fft_peak: float = 0.0
        self._last_fft_ratio: float = 0.0
        self._last_fft_concentration: float = 0.0
        self._fft_passed: bool = False
        self._last_reject_reason: str = ""

    @property
    def sample_count(self) -> int:
        return len(self._samples)

    @property
    def samples(self) -> list:
        return self._samples

    def feed(self, t: float, x: float, y: float) -> bool:
        if t < self._cooldown_until:
            return False

        self._samples.append((t, x, y))

        cutoff = t - self._window_s
        self._samples = [(st, sx, sy) for st, sx, sy in self._samples if st >= cutoff]

        if len(self._samples) < 8:
            return False

        return self._analyze(t)

    def _analyze(self, t: float) -> bool:
        """Pipeline: displacement → drift → FFT (primary) → direction changes (confirm)."""
        xs = np.array([s[1] for s in self._samples])
        ys = np.array([s[2] for s in self._samples])
        n = len(self._samples)
        dur = self._samples[-1][0] - self._samples[0][0]

        # ---- 1. Spatial displacement ----
        x_range = float(np.max(xs) - np.min(xs))
        y_range = float(np.max(ys) - np.min(ys))
        displacement = max(x_range, y_range)
        self._last_displacement = displacement

        if displacement < self._min_displacement:
            self._last_reject_reason = f"displacement too small ({displacement:.4f}<{self._min_displacement})"
            return False
        if displacement > self._max_displacement:
            self._last_reject_reason = f"displacement too large ({displacement:.4f}>{self._max_displacement})"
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
            self._last_reject_reason = f"centroid drift ({drift:.4f}>{self._max_centroid_drift})"
            return False

        # ---- 3. FFT periodicity (primary) ----
        if self._use_fft:
            fft_ok, amp, peak_freq, ratio, concentration = self._fft_check()
            self._last_fft_amp = amp
            self._last_fft_peak = peak_freq
            self._last_fft_ratio = ratio
            self._last_fft_concentration = concentration
            self._fft_passed = fft_ok
            if not fft_ok:
                self._last_reject_reason = (
                    f"FFT fail: amp={amp:.4f} peak={peak_freq:.1f}Hz "
                    f"ratio={ratio:.2f}(need>={self._min_spectral_ratio}) "
                    f"conc={concentration:.2f}(need>={self._min_spectral_concentration}) "
                    f"n={n} dur={dur:.1f}s disp={displacement:.4f}"
                )
                return False
        else:
            self._fft_passed = True

        # ---- 4. Direction changes (loose confirmation) ----
        primary = xs if x_range >= y_range else ys
        primary = self._median_filter(primary)
        direction_changes = self._count_direction_changes(primary, self._direction_dead_zone)
        self._last_direction_changes = direction_changes

        if direction_changes < self._min_direction_changes:
            self._last_reject_reason = (
                f"dir_changes={direction_changes}<{self._min_direction_changes} "
                f"(dz={self._direction_dead_zone}) disp={displacement:.4f}"
            )
            return False

        self._cooldown_until = t + self._cooldown_s
        self._samples.clear()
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
        if len(signal) < 3:
            return 0

        changes = 0
        state = None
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
            else:
                if v < extremum:
                    extremum = v
                elif v > extremum + dead_zone:
                    state = 'up'
                    extremum = v
                    changes += 1

        return changes

    def _fft_check(self) -> tuple:
        """Returns (is_periodic, amp, peak_freq, ratio, concentration)."""
        ts = np.array([s[0] for s in self._samples])
        xs = np.array([s[1] for s in self._samples])
        ys = np.array([s[2] for s in self._samples])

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
            return False, amp, 0.0, 0.0, 0.0

        band_peak = float(np.max(fft[band]))
        peak_idx = int(np.argmax(fft[band]))
        peak_freq = float(freqs[band][peak_idx])
        mean_power = float(np.mean(fft[1:]))
        ratio = band_peak / (mean_power + 1e-10)

        if ratio < self._min_spectral_ratio:
            return False, amp, peak_freq, ratio, 0.0

        # Spectral concentration
        narrow = (freqs >= peak_freq * 0.65) & (freqs <= peak_freq * 1.35)
        narrow_power = float(np.sum(fft[narrow]))
        band_power = float(np.sum(fft[band]))
        concentration = narrow_power / (band_power + 1e-10)

        if concentration < self._min_spectral_concentration:
            return False, amp, peak_freq, ratio, concentration

        return True, amp, peak_freq, ratio, concentration


class HandTracker:
    """Multi-hand identity tracker."""

    def __init__(self, max_match_distance: float = 0.20, lost_timeout: float = 0.5):
        self._max_match_dist_sq = max_match_distance ** 2
        self._lost_timeout = lost_timeout
        self._tracked: dict[int, dict] = {}  # id -> state
        self._next_id = 0

    def update(self, detections: list[tuple], now: float) -> dict[int, dict]:
        """Match detections to tracked hands, return {id: state}.

        Each detection: (hand_lm, handedness, wrist_x, wrist_y, area)
        Each state: {id, handedness, samples, last_x, last_y, lost_since, color_idx}
        """
        # Match
        matched_dets: set[int] = set()
        for tid, st in self._tracked.items():
            best_idx = -1
            best_dist = float("inf")
            for i, (_hlm, handedness, wx, wy, _area) in enumerate(detections):
                if i in matched_dets:
                    continue
                if handedness == st["handedness"]:
                    d = (wx - st["last_x"]) ** 2 + (wy - st["last_y"]) ** 2
                    if d < best_dist:
                        best_dist = d
                        best_idx = i

            if best_idx >= 0 and best_dist < self._max_match_dist_sq:
                matched_dets.add(best_idx)
                _hlm, _hn, wx, wy, _area = detections[best_idx]
                st["last_x"] = wx
                st["last_y"] = wy
                st["samples"].append((now, wx, wy))
                st["lost_since"] = 0.0

        # Mark unmatched tracked as lost
        matched_states = set()
        # Re-match to find which states were matched
        for tid, st in self._tracked.items():
            for i in matched_dets:
                _hlm, handedness, wx, wy, _area = detections[i]
                if handedness == st["handedness"] and st["lost_since"] == 0.0:
                    # Check if this state matched this detection
                    d = (wx - st["last_x"]) ** 2 + (wy - st["last_y"]) ** 2
                    if d < self._max_match_dist_sq:
                        matched_states.add(tid)
                        break

        for tid, st in self._tracked.items():
            if tid not in matched_states and st["lost_since"] == 0.0:
                st["lost_since"] = now

        # Create new states for unmatched detections
        for i, (_hlm, handedness, wx, wy, _area) in enumerate(detections):
            if i not in matched_dets:
                tid = self._next_id
                self._next_id += 1
                self._tracked[tid] = {
                    "id": tid,
                    "handedness": handedness,
                    "samples": [(now, wx, wy)],
                    "last_x": wx,
                    "last_y": wy,
                    "lost_since": 0.0,
                    "color_idx": tid % len(_HAND_COLORS),
                }

        # Purge lost
        to_remove = []
        for tid, st in self._tracked.items():
            if st["lost_since"] > 0.0 and (now - st["lost_since"]) > self._lost_timeout:
                to_remove.append(tid)
        for tid in to_remove:
            del self._tracked[tid]

        # Prune old samples
        cutoff = now - 2.0  # window_s
        for st in self._tracked.values():
            st["samples"] = [(t, x, y) for t, x, y in st["samples"] if t >= cutoff]

        return self._tracked

    def clear_all_samples(self):
        for st in self._tracked.values():
            st["samples"].clear()

    def reset(self):
        self._tracked.clear()


def _load_hand_landmarker():
    import urllib.request
    from pathlib import Path

    cache_dir = Path.home() / ".cache" / "moss_in_reachy_mini"
    cache_dir.mkdir(parents=True, exist_ok=True)
    model_path = cache_dir / "hand_landmarker.task"

    if not model_path.exists():
        url = ("https://storage.googleapis.com/mediapipe-models/"
               "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task")
        print("Downloading hand_landmarker model...")
        urllib.request.urlretrieve(url, model_path)

    from mediapipe.tasks.python.vision import HandLandmarker
    return HandLandmarker.create_from_model_path(str(model_path))


def _hand_area(hlm) -> float:
    xs = [lm.x for lm in hlm]
    ys = [lm.y for lm in hlm]
    return (max(xs) - min(xs)) * (max(ys) - min(ys))


def main():
    print("Loading MediaPipe HandLandmarker...")
    hand_landmarker = _load_hand_landmarker()
    print("Ready.")

    detector = DebugWaveDetector()
    tracker = HandTracker()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open webcam (index 0)")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("Multi-Hand Wave Detector — 'q' quit, 'r' reset, 't' toggle FFT")
    time.sleep(0.5)

    wave_trigger_count = 0
    last_wave = 0.0

    cv2.namedWindow("Multi-Hand Wave Detector", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Multi-Hand Wave Detector", 960, 720)

    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        frame_idx += 1
        now = time.monotonic()

        # -- hand detection --
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        mp_result = hand_landmarker.detect(mp_image)

        num_hands = len(mp_result.hand_landmarks) if mp_result.hand_landmarks else 0

        # -- extract detections --
        detections = []
        if num_hands >= 1:
            handedness_list = mp_result.handedness
            for _di, _dh in enumerate(mp_result.hand_landmarks):
                _hn = handedness_list[_di][0].category_name if handedness_list else "?"
                _wx = float(_dh[0].x)
                _wy = float(_dh[0].y)
                _area = _hand_area(_dh)
                detections.append((_dh, _hn, _wx, _wy, _area))

        # -- update tracker --
        tracked = tracker.update(detections, now)

        # -- check each tracked hand for waving --
        any_waving = False
        for tid, st in tracked.items():
            if len(st["samples"]) >= 8:
                detector._samples = list(st["samples"])
                if now >= detector._cooldown_until and detector._analyze(now):
                    any_waving = True
                    break

        if any_waving:
            wave_trigger_count += 1
            last_wave = now
            tracker.clear_all_samples()
            detector._cooldown_until = now + detector._cooldown_s
            detector._samples.clear()

        # -- draw all hands --
        img_h, img_w = h, w  # capture before loop shadows them
        for _i, (_hlm, _hn, _wx, _wy, _area) in enumerate(detections):
            # Find which tracked state this belongs to
            color = (80, 80, 80)  # default dim
            for tid, st in tracked.items():
                if (st["handedness"] == _hn and
                        st["lost_since"] == 0.0 and
                        abs(st["last_x"] - _wx) < 0.01 and
                        abs(st["last_y"] - _wy) < 0.01):
                    color = _HAND_COLORS[st["color_idx"]]
                    break
            draw_landmarks(frame, _hlm, color)
            px, py = int(float(_wx) * img_w), int(float(_wy) * img_h)
            cv2.drawMarker(frame, (px, py), (255, 255, 255), cv2.MARKER_CROSS, 12, 1)
            cv2.putText(frame, f"{_hn}#{tid if 'tid' in dir() else '?'}",
                        (px + 15, py), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        # -- draw wrist trajectories for all tracked hands --
        for tid, st in tracked.items():
            if len(st["samples"]) >= 2:
                color = _HAND_COLORS[st["color_idx"]]
                pts = [(int(sx * w), int(sy * h)) for _, sx, sy in st["samples"]]
                for i in range(1, len(pts)):
                    alpha = i / len(pts)
                    c = tuple(int(cv * alpha) for cv in color)
                    cv2.line(frame, pts[i - 1], pts[i], c, 2)

        # -- status panel (left side) --
        y0 = 35
        lines = [
            ("HANDS", str(num_hands), (255, 255, 255)),
            ("tracked", str(len(tracked)), (255, 255, 255)),
            ("", "", (255, 255, 255)),
        ]
        # Per-hand status
        for tid, st in tracked.items():
            c = _HAND_COLORS[st["color_idx"]]
            lines.append((f"  [{st['handedness']}#{tid}]", f"samples={len(st['samples'])}", c))
            if st["lost_since"] > 0:
                lines.append(("", f"  LOST {now - st['lost_since']:.1f}s", (0, 0, 255)))

        lines += [
            ("", "", (255, 255, 255)),
            ("-- Detector State --", "", (200, 200, 200)),
            ("cooldown", f"{max(0, detector._cooldown_until - now):.1f}s", (255, 255, 255)),
            ("FFT", str(detector._use_fft), (255, 255, 255)),
            ("triggers", str(wave_trigger_count), (0, 255, 0)),
            ("samples", str(detector.sample_count), (255, 255, 255)),
            ("reject", detector._last_reject_reason[:60] if detector._last_reject_reason else "-", (0, 165, 255)),
        ]
        if detector._last_fft_peak > 0:
            lines += [
                ("  FFT peak", f"{detector._last_fft_peak:.1f}Hz", (255, 255, 255)),
                ("  FFT ratio", f"{detector._last_fft_ratio:.2f}", (255, 255, 255)),
                ("  FFT conc", f"{detector._last_fft_concentration:.2f}", (255, 255, 255)),
            ]
        lines += [
            ("  disp", f"{detector._last_displacement:.4f}", (255, 255, 255)),
            ("  drift", f"{detector._last_drift:.4f}", (255, 255, 255)),
            ("  dir_chg", str(detector._last_direction_changes), (255, 255, 255)),
        ]
        for label, value, color in lines:
            if label:
                cv2.putText(frame, f"{label}: {value}", (10, y0),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
            y0 += 18

        # -- big WAVE banner --
        if any_waving or (now - last_wave < 1.0):
            cv2.putText(frame, "WAVE DETECTED!", (w // 2 - 150, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

        cv2.imshow("Multi-Hand Wave Detector", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            detector._cooldown_until = 0.0
            detector._samples.clear()
            tracker.reset()
            print("[Debug] reset")
        elif key == ord('t'):
            detector._use_fft = not detector._use_fft
            print("[Debug] FFT: %s" % detector._use_fft)

    hand_landmarker.close()
    cap.release()
    cv2.destroyAllWindows()
    print(f"Done. Wave triggers: {wave_trigger_count}")


if __name__ == "__main__":
    main()
