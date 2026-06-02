import numpy as np
import pytest

from moss_in_reachy_mini.video.recorder_worker import float32_to_int16_bytes


class TestFloat32ToInt16:
    """Tests for float32_to_int16_bytes — pure function, no mocks needed."""

    # -- basic conversion ---------------------------------------------------

    def test_mono_conversion(self):
        arr = np.array([[0.5], [-0.5], [0.0]], dtype=np.float32)
        result = float32_to_int16_bytes(arr)
        i16 = np.frombuffer(result, dtype=np.int16).reshape((3, 1))
        assert i16[0, 0] == pytest.approx(16384, abs=1)   # 0.5 * 32767
        assert i16[1, 0] == pytest.approx(-16384, abs=1)  # -0.5 * 32767
        assert i16[2, 0] == 0

    def test_stereo_conversion(self):
        arr = np.ones((2, 2), dtype=np.float32) * 0.25
        result = float32_to_int16_bytes(arr)
        i16 = np.frombuffer(result, dtype=np.int16).reshape((2, 2))
        expected = int(0.25 * 32767)
        assert np.allclose(i16, expected, atol=1)

    def test_silence(self):
        arr = np.zeros((100, 1), dtype=np.float32)
        result = float32_to_int16_bytes(arr)
        i16 = np.frombuffer(result, dtype=np.int16)
        assert np.all(i16 == 0)

    # -- clipping ----------------------------------------------------------

    def test_clips_above_one(self):
        arr = np.array([[1.5], [2.0]], dtype=np.float32)
        result = float32_to_int16_bytes(arr)
        i16 = np.frombuffer(result, dtype=np.int16).reshape((2, 1))
        assert np.all(i16 <= 32767)

    def test_clips_below_negative_one(self):
        arr = np.array([[-1.5], [-2.0]], dtype=np.float32)
        result = float32_to_int16_bytes(arr)
        i16 = np.frombuffer(result, dtype=np.int16).reshape((2, 1))
        assert np.all(i16 >= -32767)

    # -- shape preservation ------------------------------------------------

    def test_preserves_frame_count(self):
        arr = np.random.randn(500, 2).astype(np.float32) * 0.5
        result = float32_to_int16_bytes(arr)
        i16 = np.frombuffer(result, dtype=np.int16).reshape((500, 2))
        assert i16.shape == (500, 2)

    def test_2d_input_from_1d(self):
        arr = np.array([0.5, -0.5, 0.25], dtype=np.float32)
        result = float32_to_int16_bytes(arr)
        i16 = np.frombuffer(result, dtype=np.int16)
        assert len(i16) == 3
