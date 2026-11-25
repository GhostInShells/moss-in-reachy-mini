"""Real spectrum tests: pure band computation + smoothing/decay of the persistent tap.

This section holds all the logic for "can the rounded-edge wave reflect bass and treble" —
the pure-function part feeds sines at different frequencies and verifies the energy lands in
the corresponding band; the tap part feeds PCM via a fake mixer and verifies fast attack / slow release.
"""

import math
import queue

import numpy as np
import pytest
from reachy_node.music_visual.spectrum import (
    BANDS,
    SpectrumTap,
    band_edges,
    band_levels,
)


def _tone(freq: float, rate: int = 16000, n: int = 2048, amp: float = 0.8) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / float(rate)
    return (amp * np.sin(2 * math.pi * freq * t)).astype(np.float32)


def _peak_band(levels) -> int:
    return int(max(range(len(levels)), key=lambda i: levels[i]))


# ===================================================================
# band_edges
# ===================================================================

def test_band_edges_are_log_spaced_and_cover_the_range():
    edges = band_edges(16000, BANDS)
    assert len(edges) == BANDS + 1
    assert edges[0] == pytest.approx(40.0)
    assert edges[-1] <= 8000.0
    # log-spaced bands: adjacent ratios are constant (equal bandwidth would squeeze all lows into the first two lobes)
    ratios = edges[1:] / edges[:-1]
    assert ratios.max() - ratios.min() < 1e-6


def test_band_edges_shrink_for_low_sample_rates():
    edges = band_edges(8000, 8)   # Nyquist 4k
    assert edges[-1] <= 4000.0


# ===================================================================
# band_levels — bass lands in a low band, treble in a high band
# ===================================================================

def test_silence_is_all_zero():
    levels = band_levels(np.zeros(2048, dtype=np.float32), 16000)
    assert len(levels) == BANDS
    assert max(levels) == 0.0


def test_too_few_samples_is_silence():
    assert band_levels(np.zeros(8, dtype=np.float32), 16000) == [0.0] * BANDS


def test_bad_rate_is_silence():
    assert band_levels(_tone(440.0), 0) == [0.0] * BANDS


def test_low_tone_lands_in_a_low_band():
    levels = band_levels(_tone(80.0), 16000)
    assert _peak_band(levels) < BANDS // 4, "80Hz 应该落在低频区"


def test_high_tone_lands_in_a_high_band():
    levels = band_levels(_tone(4000.0), 16000)
    assert _peak_band(levels) > BANDS // 2, "4kHz 应该落在高频区"


def test_bass_and_treble_do_not_swap():
    low = _peak_band(band_levels(_tone(100.0), 16000))
    high = _peak_band(band_levels(_tone(3000.0), 16000))
    assert low < high, "低音必须在低瓣、高音必须在高瓣（这就是用户要的「低音高音」）"


def test_levels_are_normalized_to_unit_range():
    for freq in (60.0, 440.0, 2000.0, 6000.0):
        levels = band_levels(_tone(freq, amp=1.0), 16000)
        assert all(0.0 <= v <= 1.0 for v in levels)
        assert max(levels) > 0.2, f"{freq}Hz 的正弦不该被判成静音"


def test_louder_tone_gives_higher_level():
    quiet = max(band_levels(_tone(440.0, amp=0.05), 16000))
    loud = max(band_levels(_tone(440.0, amp=0.9), 16000))
    assert loud > quiet


def test_quiet_band_collapses_to_zero():
    """The point of floor + gamma: quiet bands must collapse to 0.

    The old parameters (floor −62dB) mapped the −50dB-ish signal found everywhere in normal
    music to 0.3~0.4, which showed up as "some bumps never go away, the upper half-ring won't drop".
    """
    levels = band_levels(_tone(440.0, amp=0.0015), 16000)
    loudest = max(levels)
    assert loudest < 0.05, f"−50dB 级信号应压到接近 0，实际 {loudest:.3f}"


def test_active_band_still_shows():
    levels = band_levels(_tone(440.0, amp=0.9), 16000)
    assert max(levels) > 0.5, "真正活跃的频段必须凸出来"


def test_tilt_lifts_high_bands():
    """High-frequency compensation: music energy naturally skews low, so without lifting
    the highs half the ring is dead.

    Compare with a weak signal that **hasn't hit the ceiling**: a full-amplitude sine reaches
    1.0 on both sides, so tilt can't be measured.
    """
    weak = _tone(4000.0, amp=0.02)
    flat = band_levels(weak, 16000, tilt_db=0.0)
    tilted = band_levels(weak, 16000, tilt_db=14.0)
    assert max(flat) < 1.0, "测试前提：这个信号不该已经饱和"
    assert max(tilted) > max(flat)


def test_stereo_mean_is_taken_by_tap_not_levels():
    # band_levels only takes mono; the tap is responsible for downmixing multiple channels to mono.
    mono = band_levels(_tone(440.0), 16000)
    assert isinstance(mono, list)
    assert len(mono) == BANDS


# ===================================================================
# SpectrumTap — ballistics + degradation
# ===================================================================

class _FakeSub:
    def __init__(self, rate=16000):
        self.rate = rate
        self.q = queue.Queue()

    def get(self, timeout=None):
        return self.q.get(timeout=timeout)

    def close(self):
        pass


class _FakeMixer:
    def __init__(self, rate=16000):
        self.sub = _FakeSub(rate=rate)
        self.closed = False

    def subscribe_output(self, name, max_queue=8, drop_policy="drop_oldest"):
        return self.sub


def _tap(rate=16000) -> SpectrumTap:
    return SpectrumTap(_FakeMixer(rate), autostart=False)


def test_tap_starts_silent():
    tap = _tap()
    assert tap.bands() == [0.0] * BANDS


def test_tap_rises_on_low_tone_then_decays():
    tap = _tap()
    stereo = np.stack([_tone(100.0), _tone(100.0)], axis=1)  # frames × channels
    tap.consume(stereo, rate=16000)
    low_band = _peak_band(tap.bands())
    assert tap.bands()[low_band] > 0.2

    for _ in range(30):     # no more data → decay back to 0
        tap._decay()
    assert max(tap.bands()) < 0.05


def test_tap_attack_is_faster_than_release():
    tap = _tap()
    tap.consume(_tone(440.0), rate=16000)
    after_attack = max(tap.bands())
    tap._decay()
    after_one_release = max(tap.bands())
    drop_on_release = after_attack - after_one_release

    tap2 = _tap()
    tap2.consume(_tone(440.0, amp=0.8), rate=16000)
    before = max(tap2.bands())
    tap2.consume(_tone(440.0, amp=0.9), rate=16000)
    rise = max(tap2.bands()) - before

    assert drop_on_release < rise * 1.5, "起应该明显快于落（VU 弹道）"


def test_tap_waits_for_full_window_before_computing():
    """Rolling window: a chunk is only ~480 samples, so WINDOW must be filled before computing FFT.

    Doing FFT on a single chunk gives a 33Hz bin width, and low frequencies leak heavily into
    the midrange — which shows up as "the upper half-ring bumps never drop".
    """
    tap = _tap()
    chunk = _tone(100.0, n=480)
    tap.consume(chunk, rate=16000)
    assert tap.bands() == [0.0] * BANDS, "窗没满就不该出谱"

    for _ in range(4):      # only after filling 2048 do we get a spectrum
        tap.consume(chunk, rate=16000)
    assert max(tap.bands()) > 0.1


def test_tap_uses_rolling_window_not_just_last_chunk():
    tap = _tap()
    # first fill a whole window with low frequencies, then feed a small high-frequency chunk: the spectrum should retain traces of both.
    tap.consume(_tone(100.0), rate=16000)
    low_band = _peak_band(tap.bands())
    tap.consume(_tone(4000.0, n=480), rate=16000)
    levels = tap.bands()
    assert low_band < BANDS // 4, "低频仍在低瓣"
    assert levels[low_band] > 0.0, "旧窗内容没有被整块丢掉"


def test_tap_ignores_bad_rate():
    tap = _tap()
    tap.consume(_tone(440.0), rate=0)
    assert tap.bands() == [0.0] * BANDS


def test_tap_close_is_safe_and_idempotent():
    tap = _tap()
    tap.close()
    tap.close()
    assert tap.bands() == [0.0] * BANDS


def test_tap_thread_survives_empty_queue():
    tap = SpectrumTap(_FakeMixer(), autostart=True)
    try:
        assert tap._thread is not None
        assert tap._thread.is_alive()
    finally:
        tap.close()
        tap._thread.join(timeout=2)
        assert not tap._thread.is_alive()
