"""Music spectrum — pull PCM from the mix output, compute log-band energy for the groove page's ring-edge waveform.

Why it must be real: users want the distribution of "low and high frequencies" around the
ring edge, and that can only come from real audio; a "fake spectrum" synthesized from
beat points only yields an overall pulse and cannot produce the difference between big
low-frequency lobes and fine high-frequency ripples.

The data source is ``AudioMixer.subscribe_output`` (the same subscription surface as
VideoRecorder): the queue is bounded with drop_oldest, so this slow consumer **will not
slow down playback**; when no data is available it decays on its own.
It takes the **post-mix** output—including TTS. That is "the ring edge also moves when the
robot speaks", which is intentional: it reflects the sound actually playing right now.
"""

from __future__ import annotations

import logging
import queue
import threading

import numpy as np

BANDS = 64
F_MIN = 40.0            # Below 40Hz is basically DC/noise; don't give it a lobe
F_MAX = 7500.0          # Output is 16kHz → Nyquist 8k, leave some margin
WINDOW = 2048           # ≈128ms@16k: **must accumulate a full window before computing**, otherwise low-frequency leakage lights up the midrange
ATTACK = 0.55           # VU ballistics: rise fast
RELEASE = 0.10          # Fall slow—most of the "bouncing feel" comes from this asymmetry
DB_FLOOR = -46.0        # Noise floor: set too low (e.g. -62) and quiet bands stay bulging all the time
DB_CEIL = -6.0
GAMMA = 1.6             # Push down the lower half: only genuinely active bands bulge out (too large and amplitudes look small)
TILT_DB = 14.0          # High-frequency compensation: music energy is naturally low-heavy; without lifting highs the ring is half dead


def band_edges(rate: int, bands: int = BANDS) -> np.ndarray:
    """Log-spaced band edges (Hz). Equal bandwidth squeezes all low frequencies into the first two lobes, so it must be split logarithmically."""
    top = min(F_MAX, max(F_MIN * 2.0, rate / 2.0 * 0.94))
    return np.geomspace(F_MIN, top, int(bands) + 1)


def band_levels(
    samples: np.ndarray,
    rate: int,
    *,
    bands: int = BANDS,
    tilt_db: float = TILT_DB,
) -> list[float]:
    """A chunk of mono PCM → 0~1 energy per band (pure function, easy to unit test).

    Three deliberate choices, all driven by how it actually looks on site:

    1. **Take the peak within the window** rather than the mean—the ring edge wants "which
       band is bulging", and the mean gets flattened by neighboring quiet bins, so it
       always looks like a uniformly bulging ring.
    2. **Floor + gamma**: `DB_FLOOR` is set to −46dB (not −62). When set too low, quiet
       bands in normal music also land near −50dB → mapping to 0.3~0.4, so the ring has
       "some bumps that never come down". Then apply a `GAMMA=1.8` to flatten the lower
       half, so only genuinely active bands bulge.
    3. **High-frequency compensation (tilt)**: music energy is naturally low-heavy; without
       lifting highs, half the ring is dead ("the lower part's fluctuation is not obvious").
       Add dB linearly by band index.
    """
    if samples is None or rate <= 0:
        return [0.0] * int(bands)

    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    n = int(min(WINDOW, arr.size))
    if n < 64:
        return [0.0] * int(bands)

    seg = arr[-n:]
    window = np.hanning(n).astype(np.float32)
    spectrum = np.abs(np.fft.rfft(seg * window))
    freqs = np.fft.rfftfreq(n, 1.0 / float(rate))

    # Hann window coherent gain ≈ n/2; a sine peak of amplitude A gives |X| ≈ A·n/4 → a full-scale sine ≈ 0dB.
    ref = max(1.0, float(n) / 4.0)
    edges = band_edges(rate, bands)
    span = float(DB_CEIL - DB_FLOOR)
    count = int(bands)

    out: list[float] = []
    for idx, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        mask = (freqs >= lo) & (freqs < hi)
        if not mask.any():
            out.append(0.0)
            continue
        mag = float(spectrum[mask].max())
        db = 20.0 * float(np.log10(mag / ref + 1e-9)) + tilt_db * (idx / max(1, count - 1))
        level = (db - DB_FLOOR) / span
        if level <= 0.0:
            out.append(0.0)
            continue
        out.append(float(min(1.0, level) ** GAMMA))
    return out


class SpectrumTap:
    """A resident subscriber to the mix output, maintaining a "current energy per band".

    Runs on its own daemon thread; ``bands()`` is the synchronous surface for the HTTP
    thread to read. When the queue yields no data (silence/pause), it decays toward 0 per
    RELEASE and the ring edge naturally retracts.
    """

    def __init__(
        self,
        mixer=None,
        *,
        bands: int = BANDS,
        name: str = "music_groove_spectrum",
        autostart: bool = True,
        logger=None,
    ):
        self._bands_n = int(bands)
        self._logger = logger or logging.getLogger("MusicSpectrum")
        self._levels = np.zeros(self._bands_n, dtype=np.float32)
        # Rolling window: the mixer gives only ~480 samples (~30ms) at a time; doing an FFT on
        # that directly gives a frequency resolution of only 33Hz, and low frequencies leak
        # heavily into the midrange (symptom = the upper-half bumps never come down). Must
        # accumulate a full WINDOW before computing, which lowers the bin width to ~8Hz.
        self._buffer = np.zeros(0, dtype=np.float32)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._sub = None
        self._thread: threading.Thread | None = None
        if mixer is not None:
            # Shallow queue + drop_oldest: the spectrum only cares about the latest; backlog is meaningless.
            self._sub = mixer.subscribe_output(name, max_queue=8, drop_policy="drop_oldest")
            if autostart:
                self.start()

    # -- Lifecycle ------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None or self._sub is None:
            return
        self._thread = threading.Thread(
            target=self._loop, name="MusicSpectrumTap", daemon=True
        )
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._sub is not None:
            try:
                self._sub.close()
            except Exception:
                self._logger.warning("spectrum unsubscribe failed", exc_info=True)
            self._sub = None

    # -- Read surface ---------------------------------------------------

    def bands(self) -> list[float]:
        """Current energy per band (0~1). Read by the HTTP thread; synchronous, no blocking lock."""
        with self._lock:
            return [round(float(v), 3) for v in self._levels]

    # -- Internals ------------------------------------------------------

    def _loop(self) -> None:
        sub = self._sub
        while not self._stop.is_set() and sub is not None:
            try:
                chunk = sub.get(timeout=0.4)
            except queue.Empty:
                self._decay()      # No sound (paused/silent) → ring edge retracts
                continue
            except Exception:
                if self._stop.is_set():
                    return
                self._logger.warning("spectrum tap read failed", exc_info=True)
                continue
            self.consume(chunk, rate=getattr(sub, "rate", 0))

    def consume(self, chunk, *, rate: int = 0) -> None:
        """Consume a chunk of mix output (frames × channels or 1D) and update band energies.

        The chunk first goes into the rolling window, and the **FFT is computed only after
        a full WINDOW is accumulated**—this is the prerequisite for frequency resolution.
        Kept as a separate public method: tests can feed PCM directly without spawning a
        thread or wiring up a real mixer.
        """
        if rate <= 0:
            return
        data = np.asarray(chunk, dtype=np.float32)
        if data.ndim == 2 and data.shape[1] > 1:
            data = data.mean(axis=1)
        mono = np.asarray(data, dtype=np.float32).reshape(-1)
        if mono.size == 0:
            return
        self._buffer = np.concatenate([self._buffer, mono])[-WINDOW:]
        if self._buffer.size < WINDOW:
            return
        target = band_levels(self._buffer, rate, bands=self._bands_n)
        self._apply(target)

    def _decay(self) -> None:
        self._apply([0.0] * self._bands_n)

    def _apply(self, target: list[float]) -> None:
        with self._lock:
            for i, want in enumerate(target):
                cur = float(self._levels[i])
                k = ATTACK if want > cur else RELEASE
                self._levels[i] = cur + (want - cur) * k
