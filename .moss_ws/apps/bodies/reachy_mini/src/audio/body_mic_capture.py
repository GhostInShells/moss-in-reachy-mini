"""ReachyMini body mic capture — onboard WebRTC mic → audio/pcm/reachy_mini stream.

Publishes pack_chunk_v2-format PCM (16kHz mono int16) to the Zenoh stream, so the
listener's ambient pipeline can consume it.

Lifecycle is managed by MossInReachyMini: ``start()`` is called from its ``bootstrap``
hook, ``stop()`` from its ``aclose`` hook.
"""

import asyncio
import json
import struct
import time

import numpy as np
from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.core.blueprint.matrix import Matrix
from reachy_mini import ReachyMini

_STREAM_KEY = "audio/pcm/reachy_mini"
_RATE = 16000
_CHANNELS = 1
_DTYPE = "s16le"


class BodyMicCapture:
    """Captures ReachyMini onboard microphone audio and publishes to a Zenoh PCM stream."""

    def __init__(
        self, *, mini: ReachyMini, matrix: Matrix, logger: LoggerItf | None = None
    ) -> None:
        self._mini = mini
        self._matrix = matrix
        self._logger = logger
        self._task: asyncio.Task | None = None

    # -- lifecycle -----------------------------------------------------------

    async def start(self) -> None:
        self._task = asyncio.create_task(self._capture_loop())
        if self._logger:
            self._logger.info("BodyMicCapture started (stream=%s)", _STREAM_KEY)

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        if self._logger:
            self._logger.info("BodyMicCapture stopped")

    # -- capture loop --------------------------------------------------------

    async def _capture_loop(self) -> None:
        fmt_rate, fmt_channels, fmt_dtype = _RATE, _CHANNELS, _DTYPE
        seq = 0
        # -- diagnostics: 统计 chunk 大小和间隔 --
        diag_chunk_sizes: list[int] = []       # samples each chunk
        diag_intervals: list[float] = []       # seconds since last chunk
        diag_last_ts: float | None = None
        _DIAG_REPORT_EVERY = 200               # chunks between summary print
        self._mini.media.audio.start_recording()
        try:
            while True:
                raw = self._mini.media.audio.get_audio_sample()
                if raw is None:
                    await asyncio.sleep(0.002)
                    continue
                now = time.monotonic()
                if diag_last_ts is not None:
                    diag_intervals.append(now - diag_last_ts)
                diag_last_ts = now
                # float32 (N, 2) stereo → mono int16
                diag_chunk_sizes.append(raw.shape[0])
                mono = np.clip(raw[:, 0].astype(np.float64), -1.0, 1.0)
                samples = (mono * 32767).astype(np.int16)
                # pack_chunk_v2 compatible wire format
                meta = json.dumps({
                    "seq": seq, "timestamp": time.time(),
                    "rms_db": 0.0, "bands": {}, "is_silent": False,
                    "rate": fmt_rate, "channels": fmt_channels, "dtype": fmt_dtype,
                }).encode("utf-8")
                header = struct.pack(">I", len(meta))
                self._matrix.session.pub_stream_delta(
                    _STREAM_KEY, header + meta + samples.tobytes()
                )
                seq += 1
                # periodic diagnostic summary
                if seq % _DIAG_REPORT_EVERY == 0 and diag_chunk_sizes:
                    sizes = np.array(diag_chunk_sizes, dtype=np.float64)
                    ms_arr = sizes / 16.0  # samples → ms at 16kHz
                    diag_chunk_sizes.clear()
                    gap_ms_arr = np.array(diag_intervals, dtype=np.float64) * 1000
                    diag_intervals.clear()
                    label = self._logger.info if self._logger else (lambda m, *a: print(m % a))
                    label(
                        "BodyMicCapture diag: %d chunks | "
                        "chunk: min=%dms median=%dms max=%dms | "
                        "gap: min=%.1fms median=%.1fms max=%.1fms",
                        _DIAG_REPORT_EVERY,
                        int(ms_arr.min()), int(np.median(ms_arr)), int(ms_arr.max()),
                        gap_ms_arr.min(), np.median(gap_ms_arr), gap_ms_arr.max(),
                    )
                await asyncio.sleep(0)
        except asyncio.CancelledError:
            pass
        finally:
            try:
                self._mini.media.audio.stop_recording()
            except Exception:
                pass
