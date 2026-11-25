"""ReachyMini onboard microphone capture source.

The capture thread outputs 16kHz mono int16 and fans out to recording, sound-pressure
observation and the runtime's PCM publisher. The host receives it through ReachyStreamCapture
and feeds the official HostListener; ASR stays on the host.

Echo cancellation is handled by ReachyMini hardware; this node installs no software AEC by
default (``set_aec`` is the surface the contract requires, and only takes effect once set).

Shaped like the wheel's ``MiniAudioCaptureSource`` (that one binds a miniaudio device, this one
binds ReachyMini's ``media.audio``), with one extra public surface beyond the contract,
``on_audio_chunk``: the recorder worker runs on a thread and needs a synchronous subscription point.

Lifecycle is owned by the runtime; the host's stream subscription never starts or stops the
robot's capture device.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.contracts.audio import (
    AcousticEchoCanceller,
    AudioCaptureSource,
    AudioChunk,
    AudioFrameMeta,
    AudioPullLatest,
    AudioSequentialConsumer,
    compute_spectrum,
    resample,
)

if TYPE_CHECKING:
    from reachy_mini import ReachyMini

#: Silence threshold (dBFS) matching the wheel capture; the listener's gate reads meta.is_silent.
_SILENCE_THRESHOLD_DB = -50.0

#: Onboard mic is fixed at 16kHz mono — no resampling needed on the ASR side.
_RATE = 16000
_CHANNELS = 1

#: Polling interval (seconds) of the capture thread when there is no data.
_IDLE_POLL_SECONDS = 0.005

#: Emit a diagnostic log every N frames.
_DIAG_REPORT_EVERY = 400


def _frame_meta(samples: np.ndarray) -> AudioFrameMeta:
    """rms / three-band energy / silence flag for one frame — computed with the wheel's public compute_spectrum.

    Must be called after AEC: the silence gate should read the echo-cancelled signal.
    """
    spectrum = compute_spectrum(samples)
    bins = spectrum.spectrum_bins
    third = max(1, len(bins) // 3)
    bands = {
        "bass": round(float(np.mean(bins[:third])), 1),
        "mid": round(float(np.mean(bins[third:2 * third])), 1),
        "high": round(float(np.mean(bins[2 * third:])), 1),
    }
    return AudioFrameMeta(
        rms_db=spectrum.rms_db,
        bands=bands,
        is_silent=spectrum.rms_db < _SILENCE_THRESHOLD_DB,
    )


class BodyMicCapture(AudioCaptureSource):
    """Onboard mic capture source: capture thread reads frames → AEC → meta → fan-out to in-process consumers."""

    def __init__(
        self,
        *,
        mini: ReachyMini,
        logger: LoggerItf | None = None,
        sample_rate: int = _RATE,
        channels: int = _CHANNELS,
    ) -> None:
        self._mini = mini
        self._logger = logger or logging.getLogger("moss")
        self._sample_rate = sample_rate
        self._channels = channels
        self._observers: list[Callable[[AudioChunk], None]] = []
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._aec: AcousticEchoCanceller | None = None
        self._seq = 0

    # -- contract: format --

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def channels(self) -> int:
        return self._channels

    def device_explain(self) -> str:
        return "ReachyMini onboard microphone (WebRTC, 16kHz mono)"

    # -- contract: lifecycle --

    async def start(self) -> None:
        if self.is_running():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._capture_loop, name="reachy-mini-mic", daemon=True)
        self._thread.start()
        self._logger.info("BodyMicCapture started (device=%s)", self.device_explain())

    async def close(self) -> None:
        if self._thread is None:
            return
        self._stop_event.set()
        self._thread.join(timeout=2.0)
        self._thread = None
        self._logger.info("BodyMicCapture closed")

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # -- contract: consumers --

    def on_audio_chunk(self, callback: Callable[[AudioChunk], None]) -> Callable[[], None]:
        """Register a synchronous observer (used by the recorder worker) and return a disposer. The callback must not block."""
        self._observers.append(callback)

        def _dispose() -> None:
            with contextlib.suppress(ValueError):
                self._observers.remove(callback)

        return _dispose

    def new_consumer(self, ring_buffer_frames: int = 64) -> AudioPullLatest:
        return BodyMicPullLatest(capture=self, maxlen=ring_buffer_frames)

    def new_sequential_consumer(
        self,
        max_queue_frames: int = 128,
        target_sample_rate: int | None = None,
    ) -> AudioSequentialConsumer:
        return BodyMicSequentialConsumer(
            capture=self,
            maxsize=max_queue_frames,
            target_sample_rate=target_sample_rate,
            logger=self._logger,
        )

    def set_aec(self, aec: AcousticEchoCanceller | None) -> None:
        self._aec = aec

    # -- capture thread --

    def _capture_loop(self) -> None:
        diag_intervals: list[float] = []
        diag_last_ts: float | None = None
        last_data_at = time.monotonic()
        stalled = False
        try:
            if self._mini.media.audio is None:
                raise RuntimeError("Reachy Mini audio backend is unavailable")
            self._mini.media.audio.start_recording()
            while not self._stop_event.is_set():
                raw = self._mini.media.audio.get_audio_sample()
                if raw is None or raw.size == 0:
                    if not stalled and time.monotonic() - last_data_at >= 10.0:
                        stalled = True
                        self._logger.warning(
                            "BodyMicCapture: no audio frames for 10s; check SDK/daemon media backend"
                        )
                    self._stop_event.wait(_IDLE_POLL_SECONDS)
                    continue
                now = time.monotonic()
                if self._seq == 0 or stalled:
                    self._logger.info("BodyMicCapture receiving audio (16kHz mono)")
                stalled = False
                last_data_at = now
                if diag_last_ts is not None:
                    diag_intervals.append(now - diag_last_ts)
                diag_last_ts = now
                self._fan_out(self._build_chunk(raw))
                if self._seq % _DIAG_REPORT_EVERY == 0 and diag_intervals:
                    gaps = np.array(diag_intervals, dtype=np.float64) * 1000.0
                    diag_intervals.clear()
                    self._logger.debug(
                        "BodyMicCapture diag: %d frames | gap: min=%.1fms median=%.1fms max=%.1fms",
                        self._seq, gaps.min(), float(np.median(gaps)), gaps.max(),
                    )
        except Exception:
            self._logger.exception("BodyMicCapture capture loop failed")
        finally:
            with contextlib.suppress(Exception):
                self._mini.media.audio.stop_recording()

    def _build_chunk(self, raw: np.ndarray) -> AudioChunk:
        """Device frame (float32 stereo) → mono int16 → AEC → meta."""
        mono = raw[:, 0] if raw.ndim == 2 else raw
        samples = (np.clip(mono.astype(np.float64), -1.0, 1.0) * 32767).astype(np.int16)
        samples = self._apply_aec(samples)
        chunk = AudioChunk(
            seq=self._seq,
            timestamp=time.time(),
            samples=samples.reshape(-1, self._channels),
            meta=_frame_meta(samples),
        )
        self._seq += 1
        return chunk

    def _apply_aec(self, samples: np.ndarray) -> np.ndarray:
        """int16 → float32 → aec.process → int16. Returns as-is when there is no AEC."""
        aec = self._aec
        if aec is None:
            return samples
        processed = aec.process(samples.astype(np.float32) / 32768.0)
        return np.clip(processed * 32768.0, -32768.0, 32767.0).astype(np.int16)

    def _fan_out(self, chunk: AudioChunk) -> None:
        for callback in list(self._observers):
            try:
                callback(chunk)
            except Exception:
                self._logger.exception("Error in audio capture observer")


class BodyMicPullLatest(AudioPullLatest):
    """Ring-buffer consumer: non-blocking, latest frame wins."""

    def __init__(self, *, capture: BodyMicCapture, maxlen: int):
        self._ring: deque[AudioChunk] = deque(maxlen=maxlen)
        self._closed = False
        self._dispose = capture.on_audio_chunk(self._on_chunk)

    def _on_chunk(self, chunk: AudioChunk) -> None:
        self._ring.append(chunk)

    def pull_latest(self) -> AudioChunk | None:
        if self._closed or not self._ring:
            return None
        return self._ring[-1]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._dispose()


class BodyMicSequentialConsumer(AudioSequentialConsumer):
    """Ordered consumer: the capture thread enqueues, the event loop side dequeues. A full queue drops the newest frame (audio cannot backpressure)."""

    def __init__(
        self,
        *,
        capture: BodyMicCapture,
        maxsize: int,
        target_sample_rate: int | None,
        logger: LoggerItf,
    ):
        self._capture = capture
        self._maxsize = maxsize
        self._target_sample_rate = target_sample_rate
        self._logger = logger
        self._queue: asyncio.Queue[AudioChunk | None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._dispose: Callable[[], None] | None = None
        self._started = False
        self._shutdown = False

    def shutdown(self, immediately: bool = False) -> None:
        self._shutdown = True
        loop, queue = self._loop, self._queue
        if loop is not None and queue is not None:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._finish)

    def _finish(self) -> None:
        queue = self._queue
        if queue is None:
            return
        # A full queue must still wake a pending reader during listener teardown.
        if queue.full():
            queue.get_nowait()
        queue.put_nowait(None)

    async def __aenter__(self) -> "BodyMicSequentialConsumer":
        if not self._started:
            self._loop = asyncio.get_running_loop()
            self._queue = asyncio.Queue(maxsize=self._maxsize)
            self._dispose = self._capture.on_audio_chunk(self._on_chunk)
            self._started = True
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self._dispose is not None:
            self._dispose()
            self._dispose = None
        self._started = False

    def _on_chunk(self, chunk: AudioChunk) -> None:
        """Capture-thread side: only hand off, do no work."""
        loop, queue = self._loop, self._queue
        if loop is None or queue is None or self._shutdown:
            return
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(self._enqueue, chunk)

    def _enqueue(self, chunk: AudioChunk) -> None:
        """Event-loop side: drop this frame if the queue is full."""
        queue = self._queue
        if queue is None or self._shutdown:
            return
        with contextlib.suppress(asyncio.QueueFull):
            queue.put_nowait(chunk)

    async def __anext__(self) -> AudioChunk:
        queue = self._queue
        if self._shutdown or queue is None:
            raise StopAsyncIteration
        item = await queue.get()
        if item is None or self._shutdown:
            raise StopAsyncIteration
        return self._maybe_resample(item)

    def _maybe_resample(self, chunk: AudioChunk) -> AudioChunk:
        target = self._target_sample_rate
        origin = self._capture.sample_rate
        if target is None or target == origin:
            return chunk
        samples = resample(chunk.samples.reshape(-1), origin_rate=origin, target_rate=target)
        return AudioChunk(
            seq=chunk.seq,
            timestamp=chunk.timestamp,
            samples=samples.reshape(-1, self._capture.channels),
            meta=chunk.meta,
        )
