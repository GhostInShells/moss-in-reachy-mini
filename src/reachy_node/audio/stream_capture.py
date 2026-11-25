"""Bridge the body's PCM stream to the official HostListener capture contract."""

from __future__ import annotations

import contextlib
import logging
import math
import threading
import time
from collections.abc import Callable

import numpy as np
from ghoshell_container import IoCContainer, Provider
from ghoshell_moss.contracts.audio import (
    AcousticEchoCanceller, AudioCaptureSource, AudioChunk,
    AudioPullLatest, AudioSequentialConsumer,
)
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.session import Sample, Session

from reachy_node.audio.body_mic_capture import (
    BodyMicPullLatest, BodyMicSequentialConsumer, _frame_meta,
)
from reachy_node.integration.audio_wire import unpack_chunk_v2

REACHY_PCM_STREAM = "audio/pcm/reachy_mini"


class _FreshPullLatest(BodyMicPullLatest):
    def pull_latest(self) -> AudioChunk | None:
        chunk = super().pull_latest()
        if chunk is None or time.time() - chunk.timestamp > 3.0:
            return None
        return chunk


class ReachyStreamCapture(AudioCaptureSource):
    """Subscribe only; no Mac microphone, SDK connection, or playback device."""

    sample_rate = 16000
    channels = 1

    def __init__(self, session: Session, *, logger=None):
        self._session = session
        self._logger = logger or logging.getLogger("reachy-stream-mic")
        self._unsubscribe: Callable[[], None] | None = None
        self._running = False
        self._lock = threading.RLock()
        self._observers: list[Callable[[AudioChunk], None]] = []
        self._aec: AcousticEchoCanceller | None = None
        self._last_timestamp = float("-inf")
        self._received = 0
        self._rejected = 0

    def device_explain(self) -> str:
        return f"Reachy Mini onboard microphone via session/{REACHY_PCM_STREAM} (16kHz mono)"

    async def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._last_timestamp = float("-inf")
            self._running = True
            try:
                self._unsubscribe = self._session.sub_stream(REACHY_PCM_STREAM, self._on_sample)
            except Exception:
                self._running = False
                raise
        self._logger.info("ReachyStreamCapture subscribed: %s", REACHY_PCM_STREAM)

    async def close(self) -> None:
        with self._lock:
            self._running = False
            unsubscribe, self._unsubscribe = self._unsubscribe, None
        if unsubscribe:
            unsubscribe()

    def is_running(self) -> bool:
        return self._running

    def on_audio_chunk(self, callback: Callable[[AudioChunk], None]) -> Callable[[], None]:
        with self._lock:
            self._observers.append(callback)

        def dispose() -> None:
            with self._lock, contextlib.suppress(ValueError):
                self._observers.remove(callback)
        return dispose

    def new_consumer(self, ring_buffer_frames: int = 64) -> AudioPullLatest:
        return _FreshPullLatest(capture=self, maxlen=ring_buffer_frames)

    def new_sequential_consumer(
        self, max_queue_frames: int = 128, target_sample_rate: int | None = None,
    ) -> AudioSequentialConsumer:
        return BodyMicSequentialConsumer(
            capture=self, maxsize=max_queue_frames,
            target_sample_rate=target_sample_rate, logger=self._logger,
        )

    def set_aec(self, aec: AcousticEchoCanceller | None) -> None:
        self._aec = aec

    def _on_sample(self, sample: Sample) -> None:
        with self._lock:
            if not self._running:
                return
            try:
                packet = unpack_chunk_v2(sample.payload)
                chunk, fmt = packet.chunk, packet.format
                if (fmt.rate, fmt.channels, fmt.dtype) != (16000, 1, "s16le"):
                    raise ValueError("unexpected Reachy PCM format")
                age = time.time() - chunk.timestamp
                if not math.isfinite(age) or age > 3.0 or age < -1.0:
                    raise ValueError("stale or future audio")
                if chunk.timestamp <= self._last_timestamp or chunk.samples.size == 0:
                    raise ValueError("duplicate, reordered or empty audio")
                samples = chunk.samples.reshape(-1, 1).copy()
                if self._aec is not None:
                    processed = self._aec.process(samples.reshape(-1).astype(np.float32) / 32768.0)
                    samples = np.clip(processed * 32768.0, -32768, 32767).astype(np.int16).reshape(-1, 1)
                # Compute locally: loudness and gating describe the received PCM after AEC.
                chunk = AudioChunk(
                    seq=chunk.seq, timestamp=chunk.timestamp, samples=samples,
                    meta=_frame_meta(samples.reshape(-1)),
                )
                self._last_timestamp = chunk.timestamp
            except Exception:
                self._rejected += 1
                if self._rejected == 1 or self._rejected % 100 == 0:
                    self._logger.warning("ReachyStreamCapture rejected PCM packet (count=%d)", self._rejected)
                return
            self._received += 1
            if self._received == 1:
                self._logger.info("ReachyStreamCapture receiving robot audio")
            for callback in list(self._observers):
                try:
                    callback(chunk)
                except Exception:
                    self._logger.exception("ReachyStreamCapture observer failed")


class ReachyStreamCaptureProvider(Provider[AudioCaptureSource]):
    def singleton(self) -> bool:
        return True

    def contract(self):
        return AudioCaptureSource

    def factory(self, con: IoCContainer) -> AudioCaptureSource:
        matrix = con.force_fetch(Matrix)
        return ReachyStreamCapture(matrix.session, logger=matrix.logger)
