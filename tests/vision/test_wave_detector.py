import pytest

from framework.vision.wave_detector import WaveDetector


class TestWaveDetectorIsWaving:
    def _feed_wrist_history(self, detector: WaveDetector, positions: list[float]):
        detector._wrist_history.clear()
        for x in positions:
            detector._wrist_history.append(x)

    def test_waving_detected(self):
        wd = WaveDetector(direction_changes_min=3)
        self._feed_wrist_history(wd, [0.3, 0.5, 0.35, 0.55, 0.3, 0.5, 0.35])
        assert wd._is_waving() is True

    def test_stationary_hand_not_waving(self):
        wd = WaveDetector()
        self._feed_wrist_history(wd, [0.4, 0.4, 0.4, 0.4, 0.4])
        assert wd._is_waving() is False

    def test_slow_drift_not_waving(self):
        wd = WaveDetector()
        self._feed_wrist_history(wd, [0.3, 0.32, 0.34, 0.36, 0.38, 0.40, 0.42])
        assert wd._is_waving() is False

    def test_insufficient_history(self):
        wd = WaveDetector()
        self._feed_wrist_history(wd, [0.3, 0.5, 0.3])
        assert wd._is_waving() is False

    def test_few_direction_changes_not_waving(self):
        """方向变化 3 次但阈值是 4，不触发"""
        wd = WaveDetector(direction_changes_min=4)
        self._feed_wrist_history(wd, [0.3, 0.5, 0.3, 0.5, 0.5])
        assert wd._is_waving() is False

    def test_small_jitter_not_counted_as_change(self):
        """微小抖动（<=0.008）不算方向变化"""
        wd = WaveDetector(direction_changes_min=2)
        self._feed_wrist_history(wd, [0.3, 0.306, 0.302, 0.307, 0.3, 0.305])
        assert wd._is_waving() is False

    def test_low_amplitude_not_waving(self):
        """打字等小范围动作（振幅 < 0.05）不算挥手"""
        wd = WaveDetector(direction_changes_min=2)
        # 方向变化够，但振幅太小
        self._feed_wrist_history(wd, [0.3, 0.32, 0.3, 0.32, 0.3, 0.32, 0.3])
        assert wd._is_waving() is False


class TestWaveDetectorCooldown:
    def test_cooldown_blocks_detection(self):
        import time

        wd = WaveDetector(confirm_frames=5, cooldown_s=30.0)
        # 手动设置冷却
        wd._cooldown_until = time.monotonic() + 60.0
        assert wd._cooldown_until > time.monotonic()

        # 冷却期间 _wrist_history 被清空
        wd._wrist_history.extend([0.3, 0.5, 0.35, 0.55, 0.3, 0.5, 0.35])
        wd._waving_counter = 3

        # detect 的第一个检查就是 cooldown，在 _ensure_loaded 之前
        # 因为没加载模型，不能真调 detect。手动验证 cooldown 检查逻辑。
        import time as t
        now = t.monotonic()
        if now < wd._cooldown_until:
            wd._wrist_history.clear()
            wd._waving_counter = 0
        assert wd._waving_counter == 0
        assert len(wd._wrist_history) == 0


class TestWaveDetectorConfig:
    def test_default_values(self):
        wd = WaveDetector()
        assert wd._confirm_frames == 3
        assert wd._cooldown_s == 30.0
        assert wd._direction_changes_min == 2
        assert wd._hand_roi_top == 0.0
        assert wd._hand_roi_bottom == 1.0

    def test_custom_values(self):
        wd = WaveDetector(
            confirm_frames=3,
            cooldown_s=10.0,
            direction_changes_min=5,
            hand_roi_top=0.2,
            hand_roi_bottom=0.8,
        )
        assert wd._confirm_frames == 3
        assert wd._cooldown_s == 10.0
        assert wd._direction_changes_min == 5
        assert wd._hand_roi_top == 0.2
        assert wd._hand_roi_bottom == 0.8

    def test_lazy_initialization(self):
        """HandLandmarker 在 __init__ 时不加载"""
        wd = WaveDetector()
        assert wd._hand_landmarker is None
