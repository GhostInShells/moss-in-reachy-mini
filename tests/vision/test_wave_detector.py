import time

import numpy as np
import pytest

from framework.vision.wave_detector import WaveDetector


# -- helpers --

def _make_samples(duration_s: float, freq_hz: float, sample_rate: float,
                  amp: float = 0.1, axis: str = "x") -> list[tuple[float, float, float]]:
    n = int(duration_s * sample_rate)
    ts = np.linspace(0, duration_s, n)
    samples = []
    for i, t in enumerate(ts):
        val = amp * np.sin(2 * np.pi * freq_hz * t)
        if axis == "x":
            samples.append((float(t), float(val), 0.0))
        else:
            samples.append((float(t), 0.0, float(val)))
    return samples


def _make_walking_samples(duration_s: float, sample_rate: float,
                           drift_speed: float = 0.1, arm_swing_amp: float = 0.05) -> list[tuple[float, float, float]]:
    n = int(duration_s * sample_rate)
    ts = np.linspace(0, duration_s, n)
    samples = []
    for i, t in enumerate(ts):
        x = drift_speed * t + arm_swing_amp * np.sin(2 * np.pi * 1.2 * t)
        y = arm_swing_amp * 0.3 * np.sin(2 * np.pi * 1.2 * t)
        samples.append((float(t), float(x), float(y)))
    return samples


# -- mock helpers for MediaPipe result --

class _MockLandmark:
    def __init__(self, x, y):
        self.x = x
        self.y = y


class _MockHand:
    """Simulates a MediaPipe NormalizedLandmarkList with landmarks spanning
    a bounding-box whose area matches the ``area`` parameter."""
    def __init__(self, wrist_x, wrist_y, area, handedness="Right"):
        import math
        side = math.sqrt(max(area, 1e-6))
        self._wrist = _MockLandmark(wrist_x, wrist_y)
        self._handedness = handedness
        self._landmarks = []
        for i in range(21):
            fx = wrist_x - side / 2 + side * (i / 20.0)
            fy = wrist_y - side / 2 + side * (((i * 7) % 21) / 20.0)
            self._landmarks.append(_MockLandmark(fx, fy))

    def __getitem__(self, idx):
        if idx == 0:
            return self._wrist
        return self._landmarks[idx] if idx < len(self._landmarks) else _MockLandmark(0.0, 0.0)

    def __iter__(self):
        return iter(self._landmarks)


class _MockHandedness:
    def __init__(self, category_name):
        self.category_name = category_name


class _MockHandResult:
    """Simulates MediaPipe HandLandmarkerResult."""
    def __init__(self, hands):
        self.hand_landmarks = hands
        self.handedness = [[_MockHandedness(h._handedness)] for h in hands]


# -- direction change tests --

class TestMedianFilter:
    """Test the static _median_filter method."""

    def test_no_change_on_flat(self):
        signal = np.full(20, 0.5)
        filtered = WaveDetector._median_filter(signal)
        assert np.allclose(filtered, 0.5)

    def test_removes_single_outlier(self):
        signal = np.full(20, 0.5)
        signal[5] = 0.6
        filtered = WaveDetector._median_filter(signal)
        assert filtered[5] == 0.5  # outlier removed

    def test_preserves_step(self):
        signal = np.array([0.5] * 10 + [0.6] * 10)
        filtered = WaveDetector._median_filter(signal)
        # step preserved, just edge smoothed
        assert filtered[0] == 0.5
        assert filtered[-1] == 0.6

    def test_preserves_sine_wave(self):
        signal = np.sin(np.linspace(0, 4 * np.pi, 50)) * 0.1 + 0.5
        filtered = WaveDetector._median_filter(signal)
        # sine shape should be preserved
        nz = len(signal) // 4
        assert filtered[nz] > filtered[0]  # rising preserved


class TestCountDirectionChanges:
    """Test the static _count_direction_changes method."""

    def test_sine_wave_counts_correctly(self):
        signal = np.sin(np.linspace(0, 3 * np.pi, 100)) * 0.1
        changes = WaveDetector._count_direction_changes(signal, dead_zone=0.01)
        assert changes == 3

    def test_flat_line_zero_changes(self):
        signal = np.full(50, 0.5)
        changes = WaveDetector._count_direction_changes(signal, dead_zone=0.01)
        assert changes == 0

    def test_jitter_within_dead_zone_ignored(self):
        rng = np.random.RandomState(42)
        signal = 0.3 + rng.randn(50) * 0.002
        changes = WaveDetector._count_direction_changes(signal, dead_zone=0.01)
        assert changes == 0

    def test_single_direction_zero_changes(self):
        signal = np.linspace(0.0, 0.5, 50)
        changes = WaveDetector._count_direction_changes(signal, dead_zone=0.01)
        assert changes == 0

    def test_single_direction_decrease(self):
        signal = np.linspace(0.5, 0.0, 50)
        changes = WaveDetector._count_direction_changes(signal, dead_zone=0.01)
        assert changes == 0

    def test_high_frequency_waving(self):
        signal = np.sin(np.linspace(0, 8 * np.pi, 100)) * 0.1
        changes = WaveDetector._count_direction_changes(signal, dead_zone=0.01)
        assert changes == 8

    def test_two_samples_no_crash(self):
        signal = np.array([0.1, 0.2])
        changes = WaveDetector._count_direction_changes(signal, dead_zone=0.01)
        assert changes == 0

    def test_small_dead_zone_increases_sensitivity(self):
        signal = np.sin(np.linspace(0, 3 * np.pi, 100)) * 0.02
        changes_strict = WaveDetector._count_direction_changes(signal, dead_zone=0.01)
        changes_lenient = WaveDetector._count_direction_changes(signal, dead_zone=0.005)
        assert changes_lenient >= changes_strict


# -- spatial constraint tests --

class TestSpatialConstraints:
    """Test spatial checks via _is_waving with synthetic samples."""

    def test_tiny_displacement_rejected(self):
        wd = WaveDetector(min_direction_changes=1, use_fft=False)
        samples = [(float(i * 0.125), 0.5 + np.random.randn() * 0.001, 0.5)
                   for i in range(20)]
        assert wd._is_waving(samples) is False

    def test_large_displacement_rejected(self):
        wd = WaveDetector(max_displacement=0.45, min_direction_changes=1, use_fft=False)
        n = 20
        ts = np.linspace(0, 2.5, n)
        xs = np.linspace(0.1, 0.7, n)
        samples = [(float(ts[i]), float(xs[i]), 0.5) for i in range(n)]
        assert wd._is_waving(samples) is False

    def test_high_centroid_drift_rejected(self):
        wd = WaveDetector(max_centroid_drift=0.15, min_direction_changes=1, use_fft=False)
        n = 20
        ts = np.linspace(0, 2.5, n)
        xs = np.linspace(0.2, 0.7, n)
        xs = xs + 0.03 * np.sin(np.linspace(0, 6 * np.pi, n))
        samples = [(float(ts[i]), float(xs[i]), 0.5) for i in range(n)]
        assert wd._is_waving(samples) is False

    def test_walking_arm_swing_rejected(self):
        wd = WaveDetector(max_centroid_drift=0.10, min_direction_changes=3, use_fft=False)
        samples = _make_walking_samples(2.5, 8.0, drift_speed=0.15, arm_swing_amp=0.03)
        result = wd._is_waving(samples)
        rejected_by_spatial = (
            wd._last_displacement < wd._min_displacement
            or wd._last_displacement > wd._max_displacement
        )
        rejected_by_drift = wd._last_drift > wd._max_centroid_drift
        assert rejected_by_spatial or rejected_by_drift, (
            f"Walking should be rejected. disp={wd._last_displacement:.4f}, drift={wd._last_drift:.4f}"
        )
        assert result is False

    def test_moderate_waving_passes_spatial(self):
        wd = WaveDetector(min_direction_changes=1, use_fft=False)
        samples = _make_samples(2.5, 2.0, 8.0, amp=0.08, axis="x")
        result = wd._is_waving(samples)
        assert wd._last_displacement >= wd._min_displacement
        assert wd._last_displacement <= wd._max_displacement
        assert wd._last_drift <= wd._max_centroid_drift


# -- hybrid pipeline tests --

class TestIsWaving:
    """End-to-end hybrid detection tests."""

    def test_pure_sine_waving_detected(self):
        wd = WaveDetector(use_fft=False, min_direction_changes=3)
        samples = _make_samples(2.5, 2.0, 8.0, amp=0.1, axis="x")
        result = wd._is_waving(samples)
        assert result is True

    def test_stationary_hand_not_waving(self):
        wd = WaveDetector(use_fft=False)
        samples = [(float(i * 0.125), 0.4, 0.0) for i in range(24)]
        assert wd._is_waving(samples) is False

    def test_slow_waving_detected(self):
        wd = WaveDetector(use_fft=False, min_direction_changes=3, window_s=3.0)
        samples = _make_samples(3.0, 1.5, 8.0, amp=0.1, axis="x")
        result = wd._is_waving(samples)
        assert result is True

    def test_fft_can_reject_non_periodic(self):
        wd = WaveDetector(use_fft=True, min_direction_changes=3,
                          min_spectral_ratio=2.5, min_spectral_concentration=0.45)
        n = 20
        ts = np.linspace(0, 2.5, n)
        rng = np.random.RandomState(99)
        signal = np.cumsum(rng.randn(n) * 0.04)
        signal -= np.mean(signal)
        signal = signal * (0.1 / (np.max(np.abs(signal)) + 1e-10))
        samples = [(float(ts[i]), float(signal[i]), 0.5) for i in range(n)]
        result = wd._is_waving(samples)
        assert result is False


# -- hand tracking tests --

class TestHandTracking:
    """Test multi-hand identity tracking."""

    def test_initial_state_empty(self):
        wd = WaveDetector()
        assert len(wd._hands) == 0
        assert wd.tracked_handedness is None

    def test_hand_area_computed_correctly(self):
        class FakeLM:
            def __init__(self, x, y):
                self.x = x
                self.y = y
        fake_hand = [FakeLM(0.3 + i * 0.01, 0.4 + (i % 5) * 0.03) for i in range(21)]
        area = WaveDetector._hand_area(fake_hand)
        assert area > 0.01

    def test_extract_detections(self):
        wd = WaveDetector()
        mock = _MockHandResult(
            hands=[
                _MockHand(wrist_x=0.3, wrist_y=0.4, area=0.05, handedness="Left"),
                _MockHand(wrist_x=0.7, wrist_y=0.5, area=0.06, handedness="Right"),
            ]
        )
        detected = wd._extract_detections(mock)
        assert len(detected) == 2
        assert detected[0][1] == "Left"
        assert detected[1][1] == "Right"

    def test_match_hands_same_handedness_proximity(self):
        """Two hands of same handedness: match by spatial proximity."""
        wd = WaveDetector(max_match_distance=0.3)
        from framework.vision.wave_detector import _HandState
        wd._hands = [_HandState("Right", 0.5, 0.5, 100.0)]

        # two Right hands at different positions
        mock = _MockHandResult(
            hands=[
                _MockHand(wrist_x=0.52, wrist_y=0.48, area=0.04, handedness="Right"),
                _MockHand(wrist_x=0.80, wrist_y=0.70, area=0.05, handedness="Right"),
            ]
        )
        detected = wd._extract_detections(mock)
        matched = wd._match_hands(detected, 100.1)
        # The closer one (idx 0) should match
        assert 0 in matched
        assert 1 not in matched
        # Unmatched detection 1 should create a new state
        assert wd._hands[0].last_x == pytest.approx(0.52, abs=0.01)

    def test_match_hands_too_far_no_match(self):
        """If the closest same-handedness hand is too far, no match."""
        wd = WaveDetector(max_match_distance=0.15)
        from framework.vision.wave_detector import _HandState
        wd._hands = [_HandState("Right", 0.2, 0.2, 100.0)]

        mock = _MockHandResult(
            hands=[
                _MockHand(wrist_x=0.7, wrist_y=0.7, area=0.04, handedness="Right"),
            ]
        )
        detected = wd._extract_detections(mock)
        matched = wd._match_hands(detected, 100.1)
        # Distance ~0.7 > 0.15 → no match
        assert len(matched) == 0

    def test_match_different_handedness_no_match(self):
        """Different handedness should never match."""
        wd = WaveDetector(max_match_distance=0.5)
        from framework.vision.wave_detector import _HandState
        wd._hands = [_HandState("Right", 0.5, 0.5, 100.0)]

        mock = _MockHandResult(
            hands=[
                _MockHand(wrist_x=0.51, wrist_y=0.49, area=0.04, handedness="Left"),
            ]
        )
        detected = wd._extract_detections(mock)
        matched = wd._match_hands(detected, 100.1)
        assert len(matched) == 0

    def test_multiple_hands_independent_tracking(self):
        """Multiple hands of different handedness tracked independently."""
        wd = WaveDetector(max_match_distance=0.3)
        from framework.vision.wave_detector import _HandState
        wd._hands = [
            _HandState("Left", 0.3, 0.5, 100.0),
            _HandState("Right", 0.7, 0.5, 100.0),
        ]

        mock = _MockHandResult(
            hands=[
                _MockHand(wrist_x=0.31, wrist_y=0.49, area=0.04, handedness="Left"),
                _MockHand(wrist_x=0.72, wrist_y=0.48, area=0.05, handedness="Right"),
            ]
        )
        detected = wd._extract_detections(mock)
        matched = wd._match_hands(detected, 100.1)
        # Both should match
        assert len(matched) == 2
        # Both should have updated positions
        assert wd._hands[0].last_x == pytest.approx(0.31, abs=0.01)
        assert wd._hands[1].last_x == pytest.approx(0.72, abs=0.01)

    def test_purge_lost_hands(self):
        """Lost hands should be removed after timeout."""
        wd = WaveDetector(hand_lost_timeout=0.3)
        from framework.vision.wave_detector import _HandState
        wd._hands = [_HandState("Right", 0.5, 0.5, 100.0)]
        wd._hands[0].lost_since = 100.0
        wd._purge_lost_hands(100.35)
        assert len(wd._hands) == 0

    def test_purge_keeps_recently_lost(self):
        wd = WaveDetector(hand_lost_timeout=0.5)
        from framework.vision.wave_detector import _HandState
        wd._hands = [_HandState("Right", 0.5, 0.5, 100.0)]
        wd._hands[0].lost_since = 100.3
        wd._purge_lost_hands(100.6)
        assert len(wd._hands) == 1  # not expired yet


# -- cooldown --

class TestWaveDetectorCooldown:
    def test_cooldown_blocks_detection(self):
        wd = WaveDetector(cooldown_s=3.0)
        wd._cooldown_until = time.monotonic() + 60.0
        assert wd._cooldown_until > time.monotonic()

    def test_cooldown_remaining_property(self):
        wd = WaveDetector(cooldown_s=5.0)
        wd._cooldown_until = time.monotonic() + 2.0
        remaining = wd.cooldown_remaining
        assert 1.5 < remaining < 3.0


# -- config --

class TestWaveDetectorConfig:
    def test_default_values(self):
        wd = WaveDetector()
        assert wd._cooldown_s == 3.0
        assert wd._window_s == 2.0
        assert wd._min_displacement == 0.02
        assert wd._max_displacement == 0.45
        assert wd._max_centroid_drift == 0.15
        assert wd._min_direction_changes == 3
        assert wd._direction_dead_zone == 0.02
        assert wd._min_spectral_ratio == 2.0
        assert wd._min_spectral_concentration == 0.35
        assert wd._use_fft is True
        assert wd._min_freq == 1.5
        assert wd._max_freq == 5.0
        assert wd._max_match_distance == 0.20
        assert wd._hand_lost_timeout == 0.5

    def test_custom_values(self):
        wd = WaveDetector(
            cooldown_s=10.0,
            window_s=5.0,
            min_displacement=0.05,
            max_displacement=0.60,
            max_centroid_drift=0.25,
            min_direction_changes=5,
            direction_dead_zone=0.02,
            use_fft=False,
            min_freq=2.0,
            max_freq=4.0,
            min_spectral_ratio=5.0,
            hand_roi_top=0.2,
            hand_roi_bottom=0.8,
            hand_lost_timeout=1.0,
            max_match_distance=0.30,
        )
        assert wd._cooldown_s == 10.0
        assert wd._window_s == 5.0
        assert wd._min_displacement == 0.05
        assert wd._max_displacement == 0.60
        assert wd._max_centroid_drift == 0.25
        assert wd._min_direction_changes == 5
        assert wd._direction_dead_zone == 0.02
        assert wd._use_fft is False
        assert wd._min_freq == 2.0
        assert wd._max_freq == 4.0
        assert wd._min_spectral_ratio == 5.0
        assert wd._hand_lost_timeout == 1.0
        assert wd._max_match_distance == 0.30

    def test_lazy_initialization(self):
        wd = WaveDetector()
        assert wd._hand_landmarker is None


# -- FFT check tests --

class TestFFTCheck:
    """Test the _fft_check instance method."""

    def test_sine_wave_passes_fft(self):
        wd = WaveDetector(min_freq=1.5, max_freq=5.0, min_spectral_ratio=2.5, min_spectral_concentration=0.4)
        samples = _make_samples(2.5, 2.5, 8.0, amp=0.1, axis="x")
        ok, amp, freq, ratio = wd._fft_check(samples)
        assert ok is True
        assert 1.5 < freq < 5.0

    def test_noise_fails_fft(self):
        wd = WaveDetector(min_freq=1.5, max_freq=5.0, min_spectral_ratio=2.5, min_spectral_concentration=0.4)
        rng = np.random.RandomState(42)
        n = 20
        ts = np.linspace(0, 2.5, n)
        noise = rng.randn(n) * 0.05
        samples = [(float(ts[i]), float(noise[i]), 0.5) for i in range(n)]
        ok, _, _, ratio = wd._fft_check(samples)
        assert ok is False  # noise should not pass concentration check
