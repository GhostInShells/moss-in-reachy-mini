import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
from reachy_mini import ReachyMini

from moss_in_reachy_mini.audio.mixer import AudioMixer
from moss_in_reachy_mini.audio.pcm_utils import ensure_2d_f32, ensure_channels, resample_f32

@dataclass
class AudioPlaybackStatus:
    state: str = "idle"  # idle|playing|paused|stopped|error
    source: str = ""
    position_s: float = 0.0
    duration_s: float | None = None
    error: str | None = None

    def to_str(self) -> str:
        dur = "unknown" if self.duration_s is None else f"{self.duration_s:.2f}s"
        err = "" if self.error is None else f" error={self.error}"
        return f"state={self.state} source={self.source} position={self.position_s:.2f}s duration={dur}{err}"


def _ensure_2d_f32(data: np.ndarray) -> np.ndarray:
    # Keep original behavior: do not auto-transpose (channels, frames).
    return ensure_2d_f32(data, allow_transpose=False)


def _ensure_channels(data: np.ndarray, channels: int) -> np.ndarray:
    # Keep original behavior: when channels<=0 default to stereo.
    return ensure_channels(
        data,
        channels,
        default_channels=2,
        allow_transpose=False,
    )


def _resample_f32(data: np.ndarray, *, origin_rate: int, target_rate: int) -> np.ndarray:
    # Keep original behavior: do not auto-transpose (channels, frames).
    return resample_f32(data, origin_rate=origin_rate, target_rate=target_rate, allow_transpose=False)


def _normalize_pyav_audio_frame(raw: np.ndarray, out_frame, *, ch_out: int) -> np.ndarray:  # type: ignore[no-untyped-def]
    """Normalize PyAV audio frame ndarray to float32 (frames, channels).

    PyAV/FFmpeg can surface audio frames in multiple layouts depending on codec
    and build options.  Handles planar/interleaved, int/float formats.
    """

    arr = raw

    # Metadata from PyAV.
    samples: int | None
    try:
        samples = int(getattr(out_frame, "samples", 0) or 0) or None
    except Exception:
        samples = None

    ch_in: int | None
    try:
        frame_layout = getattr(out_frame, "layout", None)
        ch_in = int(getattr(frame_layout, "channels", 0) or 0) or None
    except Exception:
        ch_in = None
    if not ch_in:
        try:
            ch_in = int(getattr(out_frame, "channels", 0) or 0) or None
        except Exception:
            ch_in = None

    is_planar = None
    try:
        is_planar = getattr(getattr(out_frame, "format", None), "is_planar", None)
    except Exception:
        is_planar = None

    # -- detect integer format and normalise to [-1.0, 1.0] --
    fmt_name = ""
    try:
        fmt_name = getattr(getattr(out_frame, "format", None), "name", "")
    except Exception:
        pass
    is_s16 = "s16" in fmt_name
    is_s32 = "s32" in fmt_name
    is_u8 = "u8" in fmt_name

    def _norm(a: np.ndarray) -> np.ndarray:
        if is_s16:
            return a.astype(np.float32, copy=False) / 32768.0
        elif is_s32:
            return a.astype(np.float32, copy=False) / 2147483648.0
        elif is_u8:
            return (a.astype(np.float32, copy=False) - 128.0) / 128.0
        else:
            return a.astype(np.float32, copy=False)

    # Normalize shape.
    if arr.ndim == 2:
        # Some builds return packed audio as a 2D row/col vector,
        # e.g. (1, samples * channels) instead of (samples, channels).
        if is_planar is False and samples is not None and samples > 0:
            # Row vector case: (1, samples * channels)
            if arr.shape[0] == 1 and arr.shape[1] % samples == 0 and (arr.shape[1] // samples) <= 8:
                inferred_ch = int(arr.shape[1] // samples)
                if inferred_ch > 0:
                    ch_in = ch_in or inferred_ch
                    arr = arr.reshape((samples, inferred_ch))
            # Column vector case: (samples * channels, 1)
            elif arr.shape[1] == 1 and arr.shape[0] % samples == 0 and (arr.shape[0] // samples) <= 8:
                inferred_ch = int(arr.shape[0] // samples)
                if inferred_ch > 0:
                    ch_in = ch_in or inferred_ch
                    arr = arr.reshape((samples, inferred_ch))

        # Planar: (channels, samples)
        if is_planar is True or (ch_in and arr.shape[0] == ch_in and arr.shape[0] <= 8):
            arr = _norm(arr.T)
        else:
            arr = _norm(arr)

        if arr.shape[0] == 0:
            return np.zeros((0, max(1, ch_out)), dtype=np.float32)
    elif arr.ndim == 1:
        arr = _norm(arr)
        # Packed interleaved: reshape to (samples, channels).
        if ch_in and ch_in > 1:
            if samples and arr.size == samples * ch_in:
                arr = arr.reshape((samples, ch_in))
            elif arr.size % ch_in == 0:
                arr = arr.reshape((arr.size // ch_in, ch_in))
            else:
                arr = arr[:, None]
        else:
            arr = arr[:, None]
    else:
        raise ValueError(f"Unsupported PyAV audio ndarray shape: {arr.shape}")

    arr = _ensure_channels(arr, ch_out)
    arr = np.clip(arr, -1.0, 1.0)
    return np.ascontiguousarray(arr)


class ReachyMiniAudioFilePlayer:
    """Decode audio and stream PCM to ReachyMini audio output.

    This class is intentionally conservative:
    - A single playback at a time (new `play` stops previous).
    - pause/resume only affects pushing new PCM (buffered audio may still play).
    """

    def __init__(
        self,
        mini: ReachyMini,
        *,
        mixer: AudioMixer,
        chunk_ms: int = 40,
        safety_delay_s: float = 0.2,
        logger: logging.Logger | None = None,
    ) -> None:
        self._mini = mini
        self._mixer = mixer
        self._logger = logger or logging.getLogger(__name__)
        self._chunk_ms = int(chunk_ms)
        self._safety_delay_s = float(safety_delay_s)

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._pause_gate = threading.Event()
        self._pause_gate.set()
        self._thread: threading.Thread | None = None
        self._status = AudioPlaybackStatus()
        self._target_buffer_s = 0.5

        # Timing model for status + pacing.
        # We estimate played time from a monotonic clock, excluding user-triggered pause time.
        # (Buffered audio may still play briefly while paused; we treat pause as "time freezes".)
        self._timing_start_ts: float | None = None
        self._pause_started_ts: float | None = None
        self._paused_accum_s: float = 0.0

        self._debug = os.getenv("REACHY_MINI_AUDIO_DEBUG", "").lower() in {"1", "true", "yes"}

        # Optional callback invoked (from worker thread) when playback finishes
        # normally (state transitions to "idle").  Signature: callback(source: str).
        self._on_finish: Callable[[str], None] | None = None

    def status(self) -> AudioPlaybackStatus:
        with self._lock:
            return AudioPlaybackStatus(**self._status.__dict__)

    def pause(self) -> None:
        with self._lock:
            self._status.state = "paused"
            if self._pause_started_ts is None and self._timing_start_ts is not None:
                self._pause_started_ts = time.monotonic()
        self._pause_gate.clear()
        self._mixer.clear("music")
        self._mixer.set_enabled("music", False)

    def resume(self) -> None:
        with self._lock:
            self._status.state = "playing"
            if self._pause_started_ts is not None:
                self._paused_accum_s += max(0.0, time.monotonic() - self._pause_started_ts)
                self._pause_started_ts = None
        self._pause_gate.set()
        self._mixer.set_enabled("music", True)

    def stop(self, *, join_timeout_s: float = 1.0) -> None:
        self._stop.set()
        self._pause_gate.set()

        self._mixer.clear("music")
        self._mixer.set_enabled("music", False)

        th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=float(join_timeout_s))

        with self._lock:
            if self._status.state in {"playing", "paused"}:
                self._status.state = "stopped"
            self._pause_started_ts = None

    def play(self, source: str) -> None:
        # Stop previous playback first.
        self.stop(join_timeout_s=1.0)

        self._mixer.set_enabled("music", True)

        with self._lock:
            self._stop.clear()
            self._pause_gate.set()
            self._status = AudioPlaybackStatus(state="playing", source=source, position_s=0.0)
            self._timing_start_ts = None
            self._pause_started_ts = None
            self._paused_accum_s = 0.0

        self._thread = threading.Thread(target=self._worker, args=(source,), daemon=True, name="ReachyMiniAudioFile")
        self._thread.start()

    def _worker(self, source: str) -> None:
        started = False
        t0 = time.monotonic()
        self._logger.info("[audio] _worker START source=%s", source)
        try:
            started = self._stream_source(source)
            elapsed = time.monotonic() - t0
            with self._lock:
                if self._status.state not in {"stopped", "error"}:
                    self._status.state = "idle"
            self._logger.info(
                "[audio] _worker DONE source=%s elapsed=%.2fs started=%s state=%s",
                source, elapsed, started, self._status.state,
            )
        except Exception as e:
            elapsed = time.monotonic() - t0
            self._logger.exception(
                "[audio] _worker ERROR source=%s elapsed=%.2fs error=%s",
                source, elapsed, e,
            )
            with self._lock:
                self._status.state = "error"
                self._status.error = str(e)
        finally:
            cb = self._on_finish
            if started and cb is not None:
                with self._lock:
                    state = self._status.state
                if state == "idle":
                    self._logger.info("[audio] _worker calling on_finish source=%s", source)
                    try:
                        cb(source)
                    except Exception:
                        self._logger.exception("[audio] on_finish callback failed")

    def _stream_source(self, source: str) -> bool:
        # Prefer PyAV when available (supports many codecs and URLs).
        # Can be disabled for troubleshooting dylib conflicts (e.g. macOS cv2 vs av).
        disable_pyav = os.getenv("REACHY_MINI_AUDIO_DISABLE_PYAV", "").lower() in {"1", "true", "yes"}

        sr_out = int(self._mini.media.get_output_audio_samplerate())
        ch_out = int(self._mini.media.get_output_channels())
        if sr_out <= 0:
            sr_out = 16000
        if ch_out <= 0:
            ch_out = 2

        frames_per_chunk = max(1, int(sr_out * self._chunk_ms / 1000))
        start_ts = time.monotonic()
        with self._lock:
            self._timing_start_ts = start_ts
            self._pause_started_ts = None
            self._paused_accum_s = 0.0
        pushed_frames = 0

        if self._debug:
            self._logger.debug(
                "_stream_source: source=%s sr_out=%d ch_out=%d chunk_ms=%d",
                source,
                sr_out,
                ch_out,
                self._chunk_ms,
            )

        if not disable_pyav:
            self._stream_with_pyav(
                source,
                sr_out=sr_out,
                ch_out=ch_out,
                frames_per_chunk=frames_per_chunk,
                pushed_frames_ref=[pushed_frames],
            )
            return True

        # Fallback: local files only via soundfile.
        p = Path(source)
        if not p.exists():
            raise FileNotFoundError(f"Audio source not found and PyAV is unavailable: {source}")

        # Libsndfile (soundfile) does not support m4a/aac in many builds.
        if p.suffix.lower() in {".m4a", ".aac"}:
            raise RuntimeError(
                f"PyAV ('av') is required to decode {p.suffix} files. "
                f"Please install 'av' (and ffmpeg libs) on the robot. source={source}"
            )

        import soundfile as sf

        data, sr_in = sf.read(str(p), dtype="float32", always_2d=True)
        if data.size == 0:
            return False

        self._logger.info(
            "Audio decode via soundfile: src=%s sr_in=%s shape=%s -> sr_out=%s ch_out=%s",
            source,
            sr_in,
            tuple(data.shape),
            sr_out,
            ch_out,
        )

        data = np.clip(data.astype(np.float32, copy=False), -1.0, 1.0)
        data = _resample_f32(data, origin_rate=int(sr_in), target_rate=sr_out)
        data = np.clip(data, -1.0, 1.0)
        data = _ensure_channels(data, ch_out)

        duration_s = float(data.shape[0]) / float(sr_out)
        with self._lock:
            self._status.duration_s = duration_s

        self._push_in_chunks(
            data,
            sr_out=sr_out,
            frames_per_chunk=frames_per_chunk,
            pushed_frames_ref=[pushed_frames],
        )

        return True

    def _stream_with_pyav(
        self,
        source: str,
        *,
        sr_out: int,
        ch_out: int,
        frames_per_chunk: int,
        pushed_frames_ref: list[int],
    ) -> None:  # type: ignore[no-untyped-def]
        container = av.open(source)
        try:
            stream = next((s for s in container.streams if s.type == "audio"), None)
            if stream is None:
                self._logger.warning("[audio] No audio stream found in source=%s", source)
                return

            # Source sample rate from the stream itself — never from a resampler.
            src_sr = getattr(stream, "rate", None) or getattr(stream, "sample_rate", None) or 0
            if not src_sr:
                src_sr = sr_out

            # Log stream metadata for diagnosing format issues.
            try:
                codec_name = getattr(stream.codec_context, "name", "?") if stream.codec_context else "?"
            except Exception:
                codec_name = "?"
            try:
                fmt_obj = getattr(stream.codec_context, "format", None) if stream.codec_context else None
                fmt_name = getattr(fmt_obj, "name", "?") if fmt_obj else "?"
            except Exception:
                fmt_name = "?"
            try:
                layout_obj = getattr(stream, "layout", None)
                stream_ch = int(getattr(layout_obj, "channels", 0) or 0) if layout_obj else 0
            except Exception:
                stream_ch = 0

            self._logger.info(
                "[audio] PyAV stream: src=%s codec=%s fmt=%s sr=%d ch=%d "
                "-> sr_out=%d ch_out=%d batch_frames=%d",
                source, codec_name, fmt_name, src_sr, stream_ch,
                sr_out, ch_out, max(1, int(src_sr // 2)),
            )

            if container.duration is not None:
                dur_s = float(container.duration) / 1_000_000.0
                self._logger.info("[audio] container duration=%.1fs", dur_s)
                with self._lock:
                    self._status.duration_s = dur_s

            # Resample in batches (~0.5 s of source audio) to minimise
            # FIR filter edge artefacts at chunk boundaries.
            src_batch_frames = max(1, int(src_sr // 2))  # 0.5 s at source rate

            src_buffer: list[np.ndarray] = []
            src_buffered_frames = 0
            pushed_any = False
            batch_count = 0
            frame_count = 0

            for packet in container.demux(stream):
                if self._stop.is_set():
                    self._logger.info(
                        "[audio] decode loop BREAK (_stop) after %d batches %d frames",
                        batch_count, frame_count,
                    )
                    break

                self._pause_gate.wait()
                if self._stop.is_set():
                    self._logger.info("[audio] decode loop BREAK (_stop after pause_gate)")
                    break

                for frame in packet.decode():
                    if self._stop.is_set():
                        self._logger.info("[audio] decode loop BREAK (_stop in frame loop)")
                        break
                    self._pause_gate.wait()

                    if frame is None:
                        continue

                    frame_count += 1

                    # Process raw decoded frame — no PyAV resampler.
                    raw_arr = frame.to_ndarray()
                    arr = _normalize_pyav_audio_frame(raw_arr, frame, ch_out=ch_out)

                    # Log first frame for format diagnostics.
                    if frame_count == 1:
                        self._logger.info(
                            "[audio] first frame: raw_shape=%s norm_shape=%s "
                            "min=%.4f max=%.4f mean=%.6f",
                            raw_arr.shape, arr.shape,
                            float(arr.min()), float(arr.max()), float(arr.mean()),
                        )

                    src_buffer.append(arr)
                    src_buffered_frames += int(arr.shape[0])

                    while src_buffered_frames >= src_batch_frames and not self._stop.is_set():
                        self._pause_gate.wait()

                        batch_src = self._pop_from_buffer(src_buffer, src_batch_frames)
                        src_buffered_frames -= int(batch_src.shape[0])
                        batch_count += 1

                        if src_sr != sr_out:
                            batch = _resample_f32(batch_src, origin_rate=src_sr, target_rate=sr_out)
                        else:
                            batch = batch_src

                        # Log every batch with min/max/mean — silence (mean≈0) is a red flag.
                        batch_min = float(batch.min())
                        batch_max = float(batch.max())
                        batch_mean = float(batch.mean())
                        if batch_count % 50 == 1 or abs(batch_mean) < 1e-6:
                            self._logger.info(
                                "[audio] push batch #%d: src_frames=%d out_frames=%d "
                                "shape=%s min=%.4f max=%.4f mean=%.6f%s",
                                batch_count,
                                int(batch_src.shape[0]),
                                int(batch.shape[0]),
                                batch.shape,
                                batch_min, batch_max, batch_mean,
                                " <<< NEAR-SILENCE" if abs(batch_mean) < 1e-6 else "",
                            )

                        # Push entire batch to mixer at once — do NOT split
                        # into small chunks with per-chunk pacing, which would
                        # block the decode loop and starve the buffer.
                        self._mixer.push(
                            "music",
                            batch,
                            rate=sr_out,
                            channels=ch_out,
                        )
                        pushed_any = True
                        pushed_frames_ref[0] += int(batch.shape[0])
                        self._pace(sr_out=sr_out, pushed_frames=pushed_frames_ref[0])

            # Flush remaining buffered audio.
            tail_frames = src_buffered_frames
            if not self._stop.is_set() and src_buffer:
                tail_src = np.concatenate(src_buffer, axis=0) if len(src_buffer) > 1 else src_buffer[0]
                if src_sr != sr_out:
                    tail = _resample_f32(tail_src, origin_rate=src_sr, target_rate=sr_out)
                else:
                    tail = tail_src

                self._logger.info(
                    "[audio] tail flush: src_frames=%d out_frames=%d "
                    "total_batches=%d total_frames=%d",
                    int(tail_src.shape[0]), int(tail.shape[0]),
                    batch_count, frame_count,
                )

                self._mixer.push(
                    "music",
                    tail,
                    rate=sr_out,
                    channels=ch_out,
                )
                pushed_any = pushed_any or bool(tail.size)
                pushed_frames_ref[0] += int(tail.shape[0])
            else:
                reason = "_stop" if self._stop.is_set() else "empty buffer"
                self._logger.info(
                    "[audio] no tail flush (%s): batches=%d frames=%d "
                    "pushed_frames=%d tail_frames=%d",
                    reason, batch_count, frame_count,
                    pushed_frames_ref[0], tail_frames,
                )
        finally:
            try:
                container.close()
            except Exception:
                pass

        if not pushed_any and not self._stop.is_set():
            raise RuntimeError(f"PyAV decoded no playable audio frames: source={source}")

        # Allow device buffer to finish.
        safety = max(self._safety_delay_s, float(self._target_buffer_s) + 0.2)
        self._logger.info(
            "[audio] decode done: batches=%d frames=%d pushed=%d "
            "sleeping %.2fs for buffer drain",
            batch_count, frame_count, pushed_frames_ref[0], safety,
        )
        time.sleep(safety)

    @staticmethod
    def _pop_from_buffer(buffer: list[np.ndarray], frames: int) -> np.ndarray:
        """Pop exactly `frames` from buffer list."""

        if not buffer:
            return np.zeros((0, 1), dtype=np.float32)

        out_parts: list[np.ndarray] = []
        remain = frames
        while remain > 0 and buffer:
            head = buffer[0]
            if head.shape[0] <= remain:
                out_parts.append(head)
                remain -= head.shape[0]
                buffer.pop(0)
            else:
                out_parts.append(head[:remain])
                buffer[0] = head[remain:]
                remain = 0
        return np.concatenate(out_parts, axis=0) if len(out_parts) > 1 else out_parts[0]

    def _push_in_chunks(
        self,
        data: np.ndarray,
        *,
        sr_out: int,
        frames_per_chunk: int,
        pushed_frames_ref: list[int],
    ) -> None:
        data = _ensure_2d_f32(data)
        i = 0
        total = int(data.shape[0])
        while i < total and not self._stop.is_set():
            self._pause_gate.wait()
            if self._stop.is_set():
                break
            chunk = data[i : i + frames_per_chunk]
            if chunk.size == 0:
                break
            self._mixer.push(
                "music",
                chunk,
                rate=sr_out,
                channels=int(chunk.shape[1]) if chunk.ndim == 2 else 1,
            )
            pushed_frames_ref[0] += int(chunk.shape[0])
            i += frames_per_chunk

            self._pace(sr_out=sr_out, pushed_frames=pushed_frames_ref[0])

        time.sleep(self._safety_delay_s)

    def _pace(self, *, sr_out: int, pushed_frames: int) -> None:
        """Keep a small buffer ahead of playback, avoiding underruns.

        Sleeps in small increments, checking _stop between each, so that
        stop/pause commands remain responsive even when the buffer is large.
        """

        now = time.monotonic()

        with self._lock:
            start_ts = self._timing_start_ts
            paused_accum_s = float(self._paused_accum_s)
            paused_at = self._pause_started_ts

        if start_ts is None:
            return

        # If currently paused, freeze the effective clock at the pause moment.
        effective_now = paused_at if paused_at is not None else now
        elapsed_s = max(0.0, float(effective_now - start_ts) - paused_accum_s)

        played_est = elapsed_s * float(sr_out)
        buffered = max(0.0, float(pushed_frames) - played_est)
        target = float(self._target_buffer_s) * float(sr_out)

        if self._debug:
            self._logger.debug(
                "_pace: pushed=%d played_est=%d buffered=%d target=%d elapsed=%.3f",
                pushed_frames,
                int(played_est),
                int(buffered),
                int(target),
                elapsed_s,
            )

        # Warn when buffer drops below 25% of target — underrun risk.
        if buffered < target * 0.25:
            self._logger.warning(
                "[audio] _pace LOW BUFFER: pushed=%d played_est=%d "
                "buffered=%d target=%d elapsed=%.3f",
                pushed_frames, int(played_est),
                int(buffered), int(target), elapsed_s,
            )

        if buffered > target:
            sleep_s = (buffered - target) / float(sr_out)
            if sleep_s > 0:
                # Sleep in small steps, checking _stop between each so
                # stop/pause remain responsive.
                slept = 0.0
                while sleep_s > 0 and not self._stop.is_set():
                    s = min(sleep_s, 0.1)
                    time.sleep(s)
                    sleep_s -= s
                    slept += s
                if self._stop.is_set() and sleep_s > 0:
                    self._logger.warning(
                        "[audio] _pace sleep interrupted by _stop: "
                        "slept=%.3fs remaining=%.3fs pushed=%d buffered=%d",
                        slept, sleep_s, pushed_frames, int(buffered),
                    )

        # Update status based on estimated played time (not pushed time), so we
        # don't jump to EOF instantly.
        with self._lock:
            self._status.position_s = max(self._status.position_s, elapsed_s)
