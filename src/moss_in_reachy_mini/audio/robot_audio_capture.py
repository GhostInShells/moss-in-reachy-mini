"""ReachyMini WebRTC audio capture — robot onboard mic → AudioChunk → Zenoh.

Drop-in replacement for ``MiniAudioCaptureSource`` when the Reachy Mini is
connected via WiFi (``connection_mode == "network"``).  Reads float32 stereo
from the robot's WebRTC audio stream, converts to int16 mono, computes FFT
metadata, and publishes through the same ``AudioTransport`` so downstream
consumers (listener / waveform) work unchanged.
"""

import logging
import math
import threading
import time

import numpy as np
import scipy.signal as sig

from ghoshell_moss.contracts.audio import (
    AudioCaptureConfig,
    AudioCaptureSource,
    AudioChunk,
    AudioFrameMeta,
    AudioPullLatest,
    AudioSequentialConsumer,
)
from ghoshell_moss.host.speech.capture.audio_transport import AudioTransport
from ghoshell_moss.host.speech.capture.miniaudio_capture import (
    pack_chunk,
    MiniAudioSequentialConsumer,
    _MiniAudioPullLatest,
)
from ghoshell_moss.topics.audio import AudioRuntimeTopic

logger = logging.getLogger(__name__)

_SILENCE_THRESHOLD_DB = -50.0


def _compute_frame_meta(samples: np.ndarray) -> AudioFrameMeta:
    """Compute RMS + 3-band energy + silence flag from raw PCM."""
    f32 = samples.astype(np.float64) / 32768.0
    rms = float(np.sqrt(np.mean(f32 ** 2)))
    rms_db = 20.0 * np.log10(max(rms, 1e-10))

    fft = np.abs(np.fft.rfft(f32))
    n = len(fft)
    if n >= 6:
        bass = 20.0 * np.log10(max(float(np.mean(fft[: n // 6])), 1e-10))
        mid = 20.0 * np.log10(max(float(np.mean(fft[n // 6 : 2 * n // 3])), 1e-10))
        high = 20.0 * np.log10(max(float(np.mean(fft[2 * n // 3 :])), 1e-10))
    else:
        bass = mid = high = rms_db

    return AudioFrameMeta(
        rms_db=round(rms_db, 1),
        bands={"bass": round(bass, 1), "mid": round(mid, 1), "high": round(high, 1)},
        is_silent=rms_db < _SILENCE_THRESHOLD_DB,
    )


class ReachyMiniAudioCaptureSource(AudioCaptureSource):
    """Capture audio from a Reachy Mini robot's onboard microphone via WebRTC.

    Shares the same ``AudioTransport`` and consumer model as
    ``MiniAudioCaptureSource`` so no downstream changes are needed.
    """

    def __init__(
        self,
        *,
        mini: "ReachyMini",  # noqa: F821
        transport: AudioTransport,
        config: AudioCaptureConfig,
    ) -> None:
        self._mini = mini
        self._transport = transport
        self._config = config
        self._logger = transport.logger

        self._started = False
        self._closing = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._device_name = f"reachy-mini@{mini.host}"

    # -- lifecycle ------------------------------------------------------------

    async def start(self) -> None:
        if self._started:
            return

        if not self._transport.acquire_lock():
            self._logger.warning(
                "Audio capture lock held by another process, skipping start"
            )
            self._started = True
            return

        self._logger.info(
            "ReachyMiniAudioCaptureSource: starting WebRTC recording on %s",
            self._device_name,
        )
        self._mini.media.audio.start_recording()

        self._stop.clear()
        self._thread = threading.Thread(
            target=self._capture_loop,
            name="ReachyMiniAudioCapture",
            daemon=True,
        )
        self._thread.start()

        self._started = True
        self._transport.pub_topic(
            AudioRuntimeTopic(
                running=True,
                device_name=self._device_name,
                device_explain=self.device_explain(),
                started_at=time.time(),
                last_heartbeat=time.time(),
            )
        )
        self._logger.info("ReachyMiniAudioCaptureSource started")

    def device_explain(self) -> str:
        return (
            f"reachy-mini WebRTC mic @ {self._device_name}, "
            f"{self._config.sample_rate}Hz, {self._config.channels}ch, "
            f"{self._config.format}"
        )

    async def close(self) -> None:
        if self._closing:
            return
        self._closing = True

        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

        try:
            self._mini.media.audio.stop_recording()
        except Exception:
            pass

        self._transport.pub_topic(
            AudioRuntimeTopic(running=False, last_heartbeat=time.time())
        )
        self._transport.release_lock()
        self._started = False
        self._logger.info("ReachyMiniAudioCaptureSource closed")

    # -- consumer factories (identical to miniaudio version) ------------------

    def new_consumer(self, ring_buffer_frames: int = 64) -> AudioPullLatest:
        return _MiniAudioPullLatest(
            transport=self._transport,
            maxlen=ring_buffer_frames,
            logger=self._logger,
        )

    def new_sequential_consumer(
        self, max_queue_frames: int = 128
    ) -> AudioSequentialConsumer:
        return MiniAudioSequentialConsumer(
            transport=self._transport,
            maxsize=max_queue_frames,
            logger=self._logger,
        )

    # -- internals ------------------------------------------------------------

    def _capture_loop(self) -> None:
        """Poll robot WebRTC audio, pack chunks, publish through transport.

        The robot's onboard mic outputs 16 kHz audio, but the listener
        (``sensors/listener``) hardcodes ``AudioCaptureConfig.sample_rate``
        to 44100.  We upsample 16k → 44.1k here so the listener's own
        44.1k → 16k resampler produces the correct result.
        """
        ROBOT_SR = 16000
        target_sr = self._config.sample_rate  # typically 44100
        channels = self._config.channels
        frames_per_chunk = int(target_sr * self._config.frame_duration_ms / 1000)
        chunk_bytes = frames_per_chunk * 2  # int16 = 2 bytes per sample
        buffer = bytearray()
        seq = 0
        pub = self._transport.pub_pcm
        empty_polls = 0
        last_heartbeat = time.time()

        # Precompute resample ratio (16k → target_sr).
        _need_resample = target_sr != ROBOT_SR
        if _need_resample:
            _g = math.gcd(ROBOT_SR, target_sr)
            _up = target_sr // _g
            _down = ROBOT_SR // _g

        self._logger.info(
            "Capture loop started: robot_sr=%s target_sr=%sHz ch=%s "
            "frames_per_chunk=%s chunk_bytes=%s resample=%s",
            ROBOT_SR, target_sr, channels, frames_per_chunk, chunk_bytes,
            f"{_up}/{_down}" if _need_resample else "no-op",
        )

        while not self._stop.is_set():
            # Accumulate enough bytes for one chunk.
            deadline = time.time() + 0.5
            while len(buffer) < chunk_bytes and time.time() < deadline:
                try:
                    raw = self._mini.media.audio.get_audio_sample()
                except Exception:
                    time.sleep(0.002)
                    continue
                if raw is None:
                    empty_polls += 1
                    time.sleep(0.002)
                    continue

                # raw: float32 (N, 2) stereo → mono float32
                if raw.ndim == 2 and raw.shape[1] >= 1:
                    mono = raw[:, 0]
                else:
                    mono = np.asarray(raw).ravel()

                mono = np.clip(mono, -1.0, 1.0)

                # Upsample 16k → target_sr (44.1k) so the listener gets
                # audio at the rate it expects.
                if _need_resample:
                    resampled = sig.resample_poly(mono.astype(np.float32), _up, _down)
                    int16_data = (np.clip(resampled, -1.0, 1.0) * 32767).astype(np.int16)
                else:
                    int16_data = (mono * 32767).astype(np.int16)

                buffer.extend(int16_data.tobytes())

            if self._stop.is_set():
                break

            if len(buffer) < chunk_bytes:
                # Not enough data — pad with silence but KEEP partial data
                # to avoid gaps when WebRTC audio comes in irregular bursts.
                samples = np.zeros(frames_per_chunk, dtype=np.int16)
            else:
                chunk = bytes(buffer[:chunk_bytes])
                del buffer[:chunk_bytes]
                samples = np.frombuffer(chunk, dtype=np.int16)

            # Periodic heartbeat: log stats so we know the loop is alive.
            now = time.time()
            if now - last_heartbeat > 10.0:
                buf_ms = len(buffer) * 1000 / (target_sr * 2) if target_sr else 0
                self._logger.info(
                    "Capture loop alive: seq=%s buf=%.0fms empty_polls=%s",
                    seq, buf_ms, empty_polls,
                )
                last_heartbeat = now
                empty_polls = 0

            try:
                ts = time.time()
                meta = _compute_frame_meta(samples)
                audio_chunk = AudioChunk(
                    seq=seq, timestamp=ts, samples=samples, meta=meta
                )
                seq += 1
                packed = pack_chunk(audio_chunk)
                pub(packed)
            except Exception:
                self._logger.exception("Error in capture loop")