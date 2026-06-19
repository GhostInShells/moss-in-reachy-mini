import numpy as np
import pytest

from moss_in_reachy_mini.audio.mixer import AudioMixer


class TestMixChunks:
    """Tests for AudioMixer._mix_chunks — pure static method, no mocks needed."""

    def _call(self, chunks, *, frames=None, ch=None, gain=1.0):
        if frames is None:
            frames = max((c.shape[0] for c in chunks), default=320)
        if ch is None:
            ch = max((c.shape[1] for c in chunks), default=2)
        return AudioMixer._mix_chunks(chunks, frames=frames, ch=ch, gain=gain)

    # -- basic mixing --------------------------------------------------------

    def test_single_source(self):
        chunk = np.ones((320, 2), dtype=np.float32) * 0.5
        mixed = self._call([chunk])
        assert mixed.shape == (320, 2)
        assert np.allclose(mixed, 0.5)

    def test_multiple_sources_sum(self):
        a = np.full((320, 2), 0.3, dtype=np.float32)
        b = np.full((320, 2), 0.2, dtype=np.float32)
        mixed = self._call([a, b])
        assert mixed.shape == (320, 2)
        assert np.allclose(mixed, 0.5)

    def test_three_sources(self):
        a = np.full((160, 1), 0.1, dtype=np.float32)
        b = np.full((160, 1), 0.1, dtype=np.float32)
        c = np.full((160, 1), 0.1, dtype=np.float32)
        mixed = self._call([a, b, c], frames=160, ch=1)
        assert np.allclose(mixed, 0.3)

    # -- gain ----------------------------------------------------------------

    def test_gain_attenuates(self):
        chunk = np.ones((320, 2), dtype=np.float32)
        mixed = self._call([chunk], gain=0.5)
        assert np.allclose(mixed, 0.5)

    def test_gain_unity_is_noop(self):
        chunk = np.ones((320, 2), dtype=np.float32) * 0.7
        mixed = self._call([chunk], gain=1.0)
        assert np.allclose(mixed, 0.7)

    # -- silence ------------------------------------------------------------

    def test_empty_chunks_yields_silence(self):
        mixed = self._call([], frames=320, ch=2)
        assert mixed.shape == (320, 2)
        assert np.all(mixed == 0.0)

    def test_zero_filled_chunk_yields_silence(self):
        chunk = np.zeros((320, 2), dtype=np.float32)
        mixed = self._call([chunk])
        assert np.all(mixed == 0.0)

    # -- shape consistency --------------------------------------------------

    def test_mismatched_frame_counts_raises(self):
        # _mix_chunks expects all chunks to be pre-padded to `frames` by _take_frames.
        a = np.ones((320, 2), dtype=np.float32)
        b = np.ones((100, 2), dtype=np.float32)
        with pytest.raises(ValueError):
            self._call([a, b], frames=320, ch=2)

    # -- clipping -----------------------------------------------------------

    def test_clips_above_one(self):
        chunk = np.full((320, 2), 1.5, dtype=np.float32)
        mixed = self._call([chunk])
        assert np.all(mixed <= 1.0)
        assert np.allclose(mixed, 1.0)

    def test_clips_below_negative_one(self):
        chunk = np.full((320, 2), -1.5, dtype=np.float32)
        mixed = self._call([chunk])
        assert np.all(mixed >= -1.0)
        assert np.allclose(mixed, -1.0)

    # -- channel dimension --------------------------------------------------

    def test_mono(self):
        chunk = np.ones((160, 1), dtype=np.float32) * 0.5
        mixed = self._call([chunk], frames=160, ch=1)
        assert mixed.shape == (160, 1)

    def test_stereo(self):
        chunk = np.ones((320, 2), dtype=np.float32) * 0.5
        mixed = self._call([chunk], frames=320, ch=2)
        assert mixed.shape == (320, 2)
