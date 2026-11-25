from __future__ import annotations

import contextlib
import datetime
import json
import logging
import os
import queue
import select
import shutil
import subprocess
import threading
import time
import wave
from concurrent.futures import Future
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import numpy as np
from ghoshell_moss.contracts import Storage
from ghoshell_moss.contracts.audio import AudioCaptureSource, AudioChunk
from ghoshell_container import Container, IoCContainer
from reachy_node.video.recorder_debug_logger import get_video_recorder_logger

if TYPE_CHECKING:
    from reachy_mini import ReachyMini
    from reachy_node.audio.mixer import OutputSubscription
    from reachy_node.vision.frame_source import FrameSource

logger = logging.getLogger(__name__)


def float32_to_int16_bytes(arr: np.ndarray) -> bytes:
    """Pure: convert float32 audio (frames, channels) to int16 PCM bytes."""
    arr = np.asarray(arr, dtype=np.float32)
    arr = np.clip(arr, -1.0, 1.0)
    i16 = (arr * 32767.0).astype(np.int16)
    return i16.tobytes()


@dataclass
class RecordingInfo:
    recording: bool
    file_name: str = ""
    started_at: float = 0.0
    note: str = ""


@dataclass
class RecordingResult:
    saved_path: str
    duration_s: int
    has_audio_out: bool
    has_audio_in: bool
    started_at_ts: int
    stopped_at_ts: int
    meta_path: str = ""


@dataclass
class _StartRequest:
    file_name: str
    include_mic: bool


class VideoRecorderWorker:
    """Background A/V recorder.

    - Video: from FrameSource (single camera capture source)
    - Audio output: subscribed from AudioMixer via OutputSubscription
    - Audio input: subscribed from the in-process ``AudioCaptureSource``
      (same source used by ASR).
    - Mux/encode: ffmpeg subprocess
    """

    def __init__(
        self,
        mini: ReachyMini,
        frame_source: FrameSource,
        storage: Storage,
        *,
        fps: int = 10,
        mic_enabled: bool = True,
        mic_rate: int = 48000,
        mic_channels: int = 1,
        mic_delay_ms: int = 0,
        x264_crf: int = 18,
        x264_preset: str = "fast",
        audio_bitrate_kbps: int = 256,
        scale: str = "",
        max_width: int = 0,
        max_height: int = 0,
        keep_tmp: bool = False,
        output_audio_sub: OutputSubscription | None = None,
        mic_capture: AudioCaptureSource | None = None,
        container: IoCContainer | None = None,
    ):
        self._mini = mini
        self._frame_source = frame_source
        self._storage = storage
        self._fps = max(1, int(fps))
        self._mic_enabled = mic_enabled
        self._mic_delay_s = max(0, int(mic_delay_ms)) / 1000.0
        self._x264_crf = int(x264_crf)
        self._x264_preset = (x264_preset or "fast").strip()
        self._audio_bitrate_kbps = int(audio_bitrate_kbps)
        self._scale = (scale or "").strip()
        self._max_width = max(0, int(max_width))
        self._max_height = max(0, int(max_height))
        self._keep_tmp = bool(keep_tmp)

        self._container = Container(parent=container)
        self._logger = get_video_recorder_logger(storage.abspath())

        self._recording_lock = threading.Lock()
        self._info = RecordingInfo(recording=False)

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._ffmpeg: subprocess.Popen | None = None
        self._ffmpeg_err: bytes = b""
        self._ffmpeg_err_thread: threading.Thread | None = None
        self._video_stdin = None

        self._rec_dir: str | None = None
        self._tmp_video_path: str | None = None
        self._audio_out_wav: wave.Wave_write | None = None
        self._audio_in_wav: wave.Wave_write | None = None
        self._audio_in_wav_path: str | None = None

        self._last_result: RecordingResult | None = None

        # Output audio: subscribed from AudioMixer (continuous stream with natural silence).
        self._output_audio_sub = output_audio_sub

        # Mic audio is timestamped for A/V alignment (only pushed when sound is present).
        self._audio_in_q: queue.Queue[tuple[float, bytes]] = queue.Queue(maxsize=400)
        self._mic_thread: threading.Thread | None = None
        self._mic_unsub: callable | None = None
        self._stop_mic_signal = threading.Event()

        # This process's capture source (the same ear as ASR); recording subscribes to it for the mic.
        self._mic_capture = mic_capture

        # Cached frame dimensions to skip camera probe on subsequent recordings.
        self._last_width: int = 0
        self._last_height: int = 0

        # Monotonic start time for A/V timeline alignment.
        self._av_start_mono: float | None = None
        self._audio_in_cursor_s: float = 0.0
        self._audio_out_cursor_s: float = 0.0
        self._audio_in_format_locked: bool = False

        # Set when the first mic chunk arrives. When mic is enabled, video
        # frames are not written until this fires — ensures A/V start from
        # the exact same moment instead of video starting before the mic
        # subscription is ready.
        self._mic_ready = threading.Event()
        self._ffmpeg_started_at: float = 0.0  # timestamp for mic-ready timeout

        # The worker owns encoder setup, writes, and finalization.
        self._requests: queue.Queue[_StartRequest | Future[str]] = queue.Queue()
        self._pending_stop: Future[str] | None = None
        self._start_failed: str = ""

        # Output audio format from subscription (fallback to mini if no subscription).
        if self._output_audio_sub is not None:
            self._audio_out_rate = self._output_audio_sub.rate
            self._audio_out_channels = self._output_audio_sub.channels
        else:
            self._audio_out_rate = int(self._mini.media.get_output_audio_samplerate())
            self._audio_out_channels = int(self._mini.media.get_output_channels())

        # Mic format (best effort; may fallback on open failure)
        self._audio_in_rate = int(mic_rate)
        self._audio_in_channels = max(1, int(mic_channels))

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        self._logger.info("worker thread started")

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._logger.info("worker thread stopped")

    def status(self) -> RecordingInfo:
        with self._recording_lock:
            return RecordingInfo(**self._info.__dict__)

    def start_recording(self, note: str = "") -> str:
        self._logger.info("start_recording note=%r", note)
        with self._recording_lock:
            if self._pending_stop is not None:
                raise RuntimeError("recording is still finalizing")
            if self._info.recording:
                self._logger.info("already recording: %s", self._info.file_name)
                return self._info.file_name

            now = time.time()
            ts = datetime.datetime.fromtimestamp(now).strftime("%Y%m%d_%H%M%S_%f")
            safe_note = "".join(c for c in note.strip().replace(" ", "_") if c.isalnum() or c in "-_")
            suffix = f"_{safe_note}" if safe_note else ""
            file_name = f"reachy_mini_{ts}{suffix}.mp4"
            self._info = RecordingInfo(recording=True, file_name=file_name, started_at=now, note=note)
            self._last_result = None

            self._start_failed = ""
            self._requests.put_nowait(_StartRequest(file_name, self._mic_enabled and self._mic_supported()))
            self.start()

        return file_name

    def stop_recording(self) -> str:
        self._logger.info("stop_recording")
        with self._recording_lock:
            pending = self._pending_stop
            if pending is None and not self._info.recording:
                return ""
            if pending is None:
                pending = self._pending_stop = Future()
                self._requests.put_nowait(pending)
        return pending.result(timeout=30)

    def _finish(self, pending: Future[str]) -> None:
        with self._recording_lock:
            info = self._info
            self._info = RecordingInfo(recording=False)
        out_path = ""
        error = None
        try:
            self._stop_mic()
            if info.recording:
                out_path = os.path.join(self._storage.abspath(), info.file_name)
                self._last_result = self._finalize_recording(out_path, started_at=info.started_at)
            elif self._start_failed:
                raise RuntimeError(self._start_failed)
        except Exception as exc:
            error = exc
            self._start_failed = str(exc)
        finally:
            self._clear_recording_files()
            with self._recording_lock:
                self._pending_stop = None
                if error is None:
                    pending.set_result(out_path)
                else:
                    pending.set_exception(error)

    def _clear_recording_files(self) -> None:
        if self._rec_dir and not self._keep_tmp:
            shutil.rmtree(self._rec_dir, ignore_errors=True)
        self._rec_dir = self._tmp_video_path = None

    def last_result(self) -> RecordingResult | None:
        return self._last_result

    def last_error(self) -> str:
        return self._start_failed

    def _mic_supported(self) -> bool:
        # Mic audio comes from the in-process capture source (same source as ASR)
        return self._mic_capture is not None

    def _get_latest_video_frame(self) -> Optional[np.ndarray]:
        """Return frame in BGR format from FrameSource (zero-copy)."""
        return self._frame_source.get_frame()

    # ---- Internals ----

    def _open_ffmpeg(self, file_name: str, *, include_mic: bool) -> None:
        # Ensure directory exists
        os.makedirs(self._storage.abspath(), exist_ok=True)
        rec_dir = os.path.join(self._storage.abspath(), ".tmp", f".{file_name}.rec")
        os.makedirs(rec_dir, exist_ok=True)
        self._rec_dir = rec_dir
        self._tmp_video_path = os.path.join(rec_dir, "video.mp4")

        # Prepare wav writers
        if self._output_audio_sub is not None:
            audio_out_wav_path = os.path.join(rec_dir, "audio_out.wav")
            self._audio_out_wav = wave.open(audio_out_wav_path, "wb")
            self._audio_out_wav.setnchannels(self._audio_out_channels)
            self._audio_out_wav.setsampwidth(2)
            self._audio_out_wav.setframerate(self._audio_out_rate)
        else:
            self._audio_out_wav = None

        if include_mic:
            self._audio_in_wav_path = os.path.join(rec_dir, "audio_in.wav")
            self._audio_in_wav = None
        else:
            self._audio_in_wav = None
            self._audio_in_wav_path = None

        # Get frame dimensions — use cached size from last recording if available,
        # otherwise wait for first frame (up to 2s, not 5s).
        width = self._last_width
        height = self._last_height
        if width <= 0 or height <= 0:
            # Wait for first frame (shorter timeout — most cameras respond fast).
            start_at = time.time()
            frame = None
            while frame is None and time.time() - start_at < 2.0:
                frame = self._get_latest_video_frame()
                if frame is None:
                    time.sleep(0.05)
            if frame is None:
                raise RuntimeError("no camera frame available for recording")
            height, width = frame.shape[0], frame.shape[1]
            waited_s = time.time() - start_at
            self._logger.info("got first frame after %.2fs", waited_s)
        else:
            waited_s = 0.0
            self._logger.info("reusing cached frame size: %dx%d", width, height)

        self._last_width = width
        self._last_height = height
        self._logger.info("frame size: %dx%d fps=%s", width, height, self._fps)

        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(self._fps),
            "-use_wallclock_as_timestamps",
            "1",
            "-i",
            "pipe:0",
        ]

        cmd.extend(["-map", "0:v"])

        # Video scaling / resizing
        vf = ""
        if self._scale:
            vf = f"scale={self._scale}"
        elif self._max_width > 0 or self._max_height > 0:
            # Preserve aspect ratio; ensure even dimensions for yuv420p with -2
            if self._max_width > 0 and self._max_height > 0:
                vf = (
                    f"scale=w={self._max_width}:h={self._max_height}:force_original_aspect_ratio=decrease,"
                    f"pad={self._max_width}:{self._max_height}:(ow-iw)/2:(oh-ih)/2"
                )
            elif self._max_width > 0:
                vf = f"scale=w={self._max_width}:h=-2"
            else:
                vf = f"scale=w=-2:h={self._max_height}"

        if vf:
            cmd.extend(["-vf", vf])

        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                self._x264_preset,
                "-crf",
                str(self._x264_crf),
                "-pix_fmt",
                "yuv420p",
                "-an",
                "-movflags",
                "+faststart",
                self._tmp_video_path,
            ]
        )

        self._logger.info("ffmpeg cmd: %s", " ".join(cmd))

        try:
            self._ffmpeg = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
        except FileNotFoundError as e:
            self._close_audio_writers()
            raise RuntimeError("ffmpeg not found in PATH") from e

        self._ffmpeg_err = b""
        self._ffmpeg_err_thread = threading.Thread(target=self._read_ffmpeg_stderr, daemon=True)
        self._ffmpeg_err_thread.start()

        self._video_stdin = self._ffmpeg.stdin
        os.set_blocking(self._video_stdin.fileno(), False)
        self._audio_in_cursor_s = 0.0
        self._audio_out_cursor_s = 0.0
        self._audio_in_format_locked = False
        self._mic_ready.clear()

        # When mic is enabled, defer _av_start_mono until the first mic chunk
        # lands so video & audio share the same time-zero.
        if not include_mic:
            self._av_start_mono = time.monotonic()
            self._mic_ready.set()
        self._ffmpeg_started_at = time.monotonic()  # for mic-ready timeout fallback
        self._logger.info("recording started: %s (mic=%s)", os.path.join(self._storage.abspath(), file_name), self._mic_enabled)

    def _ensure_audio_in_writer(self) -> None:
        if self._audio_in_wav is not None:
            return
        if self._audio_in_wav_path is None:
            return

        rate = int(self._audio_in_rate)
        channels = int(self._audio_in_channels)
        if rate <= 0:
            rate = 44100
        if channels <= 0:
            channels = 1

        self._audio_in_wav = wave.open(self._audio_in_wav_path, "wb")
        self._audio_in_wav.setnchannels(channels)
        self._audio_in_wav.setsampwidth(2)
        self._audio_in_wav.setframerate(rate)
        self._audio_in_format_locked = True
        self._logger.info("mic wav opened rate=%s channels=%s", rate, channels)

    def _write_silence_in(self, seconds: float) -> None:
        if self._audio_in_wav is None:
            return
        if seconds <= 0:
            return
        frames = int(seconds * self._audio_in_rate)
        if frames <= 0:
            return
        chunk_frames = min(frames, int(self._audio_in_rate))  # at most 1s per write
        zero = (b"\x00\x00" * (chunk_frames * self._audio_in_channels))
        remaining = frames
        while remaining > 0:
            n = min(remaining, chunk_frames)
            if n != chunk_frames:
                zero = (b"\x00\x00" * (n * self._audio_in_channels))
            self._audio_in_wav.writeframes(zero)
            remaining -= n

    def _write_input_audio_event(self, ts_mono: float, pcm: bytes) -> None:
        if not pcm:
            return
        start = self._av_start_mono
        if start is None:
            return
        if self._audio_in_wav_path is None:
            return

        # Create writer with actual mic format on first chunk.
        self._ensure_audio_in_writer()
        if self._audio_in_wav is None:
            return

        rel_s = max(0.0, ts_mono - start)
        if rel_s > self._audio_in_cursor_s:
            self._write_silence_in(rel_s - self._audio_in_cursor_s)
            self._audio_in_cursor_s = rel_s

        self._audio_in_wav.writeframes(pcm)
        bytes_per_frame = 2 * max(1, int(self._audio_in_channels))
        frames = len(pcm) // max(1, bytes_per_frame)
        self._audio_in_cursor_s += frames / float(max(1, int(self._audio_in_rate)))

    def _write_output_audio_chunk(self, chunk: np.ndarray, ts_mono: float) -> None:
        """Write a float32 audio chunk, cursor-aligned to _av_start_mono like mic."""
        if self._audio_out_wav is None:
            return
        pcm = float32_to_int16_bytes(chunk)
        start = self._av_start_mono
        if start is None:
            self._audio_out_wav.writeframes(pcm)
            return
        out_rate = max(1, int(self._audio_out_rate or 44100))
        rel_s = max(0.0, ts_mono - start)
        if rel_s > self._audio_out_cursor_s:
            # Pad silence to fill the gap between cursor and chunk arrival time
            gap_s = rel_s - self._audio_out_cursor_s
            gap_frames = int(gap_s * out_rate)
            if gap_frames > 0:
                self._audio_out_wav.writeframes(
                    b"\x00\x00" * (gap_frames * self._audio_out_channels)
                )
            self._audio_out_cursor_s = rel_s
        self._audio_out_wav.writeframes(pcm)
        bytes_per_frame = 2 * max(1, int(self._audio_out_channels))
        frames = len(pcm) // max(1, bytes_per_frame)
        self._audio_out_cursor_s += frames / float(out_rate)

    def _close_ffmpeg(self) -> None:
        try:
            if self._video_stdin:
                self._video_stdin.close()
        except Exception as e:
            self._logger.warning("failed to close video stdin: %s", e)
        self._video_stdin = None

        if self._ffmpeg is None:
            return

        try:
            self._ffmpeg.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            self._ffmpeg.terminate()
            try:
                self._ffmpeg.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._ffmpeg.kill()
                self._ffmpeg.wait(timeout=2.0)
        finally:
            if self._ffmpeg_err_thread is not None:
                self._ffmpeg_err_thread.join(timeout=0.2)
            err = self._ffmpeg_err.decode("utf-8", errors="ignore")
            if err:
                self._logger.error("ffmpeg stderr: %s", err)
            returncode = self._ffmpeg.returncode
            self._ffmpeg = None
            self._ffmpeg_err_thread = None
        if returncode not in (0, None):
            raise RuntimeError(f"ffmpeg exited with code {returncode}: {err}")

    def _write_frame(self, frame: np.ndarray) -> None:
        fd = self._video_stdin.fileno()
        remaining = memoryview(frame.tobytes())
        deadline = time.monotonic() + 1.0
        while remaining:
            timeout = deadline - time.monotonic()
            if timeout <= 0 or not select.select([], [fd], [], timeout)[1]:
                raise TimeoutError("ffmpeg stopped accepting video frames")
            try:
                remaining = remaining[os.write(fd, remaining):]
            except BlockingIOError:
                continue

    def _close_audio_writers(self) -> None:
        for w in (self._audio_out_wav, self._audio_in_wav):
            try:
                if w is not None:
                    w.close()
            except Exception as e:
                self._logger.warning("failed to close audio writer: %s", e)
        self._audio_out_wav = None
        self._audio_in_wav = None
        self._audio_in_wav_path = None

    def _finalize_recording(self, out_path: str, *, started_at: float) -> RecordingResult:
        started_at_ts = int(started_at)
        stopped_at_ts = int(time.time())
        try:
            self._close_ffmpeg()
        finally:
            self._close_audio_writers()

        if not self._rec_dir or not self._tmp_video_path:
            raise RuntimeError("recording temp directory not initialized")

        tmp_video = self._tmp_video_path
        audio_out_wav_path = os.path.join(self._rec_dir, "audio_out.wav")
        audio_in_wav_path = os.path.join(self._rec_dir, "audio_in.wav")

        has_audio_out = os.path.exists(audio_out_wav_path) and os.path.getsize(audio_out_wav_path) > 44
        has_audio_in = os.path.exists(audio_in_wav_path) and os.path.getsize(audio_in_wav_path) > 44

        if not os.path.exists(tmp_video) or os.path.getsize(tmp_video) < 1024:
            raise RuntimeError("video temp file not created or too small")

        os.makedirs(os.path.dirname(out_path), exist_ok=True)

        if not has_audio_out and not has_audio_in:
            if self._keep_tmp:
                shutil.copyfile(tmp_video, out_path)
            else:
                os.replace(tmp_video, out_path)
                shutil.rmtree(self._rec_dir, ignore_errors=True)
            self._rec_dir = None
            self._tmp_video_path = None
            result = RecordingResult(
                saved_path=out_path,
                duration_s=max(0, int(time.time() - started_at)),
                has_audio_out=False,
                has_audio_in=False,
                started_at_ts=started_at_ts,
                stopped_at_ts=stopped_at_ts,
            )
            self._write_sidecar_json(result)
            return result

        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", tmp_video]
        if has_audio_out:
            cmd.extend(["-i", audio_out_wav_path])
        if has_audio_in:
            cmd.extend(["-i", audio_in_wav_path])

        if has_audio_out and has_audio_in:
            cmd.extend(
                [
                    "-filter_complex",
                    "[1:a][2:a]amix=inputs=2:duration=longest[a]",
                    "-map",
                    "0:v",
                    "-map",
                    "[a]",
                ]
            )
        else:
            cmd.extend(["-map", "0:v", "-map", "1:a"])

        staged_path = os.path.join(self._rec_dir, "final.mp4")
        cmd.extend(
            [
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                f"{self._audio_bitrate_kbps}k",
                "-movflags",
                "+faststart",
                staged_path,
            ]
        )

        proc = subprocess.run(cmd, capture_output=True, timeout=15)
        if proc.returncode != 0:
            err = (proc.stderr or b"").decode("utf-8", errors="ignore")
            raise RuntimeError(f"ffmpeg mux failed: {err}")

        os.replace(staged_path, out_path)
        if not self._keep_tmp:
            shutil.rmtree(self._rec_dir, ignore_errors=True)
        self._rec_dir = None
        self._tmp_video_path = None
        result = RecordingResult(
            saved_path=out_path,
            duration_s=max(0, int(time.time() - started_at)),
            has_audio_out=has_audio_out,
            has_audio_in=has_audio_in,
            started_at_ts=started_at_ts,
            stopped_at_ts=stopped_at_ts,
        )
        self._write_sidecar_json(result)
        return result

    def _write_sidecar_json(self, result: RecordingResult) -> None:
        """Write metadata next to the final mp4 as `<name>.mp4.json`."""
        meta_path = f"{result.saved_path}.json"
        payload = {
            "saved_path": result.saved_path,
            "started_at_ts": result.started_at_ts,
            "stopped_at_ts": result.stopped_at_ts,
            "duration_s": result.duration_s,
            "has_audio_out": result.has_audio_out,
            "has_audio_in": result.has_audio_in,
            "keep_tmp": self._keep_tmp,
            "frame_source": "raw",
            "fps": self._fps,
            "scale": self._scale,
            "max_width": self._max_width,
            "max_height": self._max_height,
            "x264_crf": self._x264_crf,
            "x264_preset": self._x264_preset,
            "audio_bitrate_kbps": self._audio_bitrate_kbps,
            "mic_enabled": self._mic_enabled,
            "mic_rate": self._audio_in_rate,
            "mic_channels": self._audio_in_channels,
            "audio_out_rate": self._audio_out_rate if self._output_audio_sub is not None else 0,
            "audio_out_channels": self._audio_out_channels if self._output_audio_sub is not None else 0,
        }
        try:
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            result.meta_path = meta_path
        except Exception as e:
            self._logger.warning("failed to write sidecar json: %s", e)

    def _read_ffmpeg_stderr(self) -> None:
        if self._ffmpeg is None or self._ffmpeg.stderr is None:
            return
        try:
            self._ffmpeg_err = self._ffmpeg.stderr.read() or b""
        except Exception:
            self._ffmpeg_err = b""

    def _start_mic(self) -> None:
        if self._mic_thread is not None and self._mic_thread.is_alive():
            return
        self._stop_mic_signal.clear()
        self._mic_thread = threading.Thread(target=self._mic_loop, daemon=True)
        self._mic_thread.start()

    def _stop_mic(self) -> None:
        self._stop_mic_signal.set()
        if self._mic_unsub is not None:
            try:
                self._mic_unsub()
            except Exception:
                pass
            self._mic_unsub = None
        if self._mic_thread is None:
            return
        self._mic_thread.join(timeout=1.0)
        self._mic_thread = None

    def _mic_loop(self) -> None:
        """Read the onboard mic from the in-process capture source — the ear already lives in this node, so no Zenoh PCM stream subscription is needed."""
        capture = self._mic_capture
        mic_q: queue.Queue[tuple[float, bytes]] = queue.Queue(maxsize=1200)
        frame_count = 0

        def _on_chunk(chunk: AudioChunk) -> None:
            nonlocal frame_count
            gained = (chunk.samples.astype(np.float64) * 9.0).clip(-32767, 32767).astype(np.int16)
            # Latch A/V time-zero on first mic frame so video and mic audio share
            # the exact same starting point.
            if not self._mic_ready.is_set():
                self._av_start_mono = time.monotonic()
                # Flush stale mixer-output chunks that arrived before the mic was
                # ready, otherwise they pile up at position 0.
                if self._output_audio_sub is not None:
                    self._output_audio_sub.drain()
                self._mic_ready.set()
                self._logger.info("mic ready: A/V time-zero latched at %s", self._av_start_mono)
            ts = time.monotonic() - self._mic_delay_s
            with contextlib.suppress(queue.Full):
                mic_q.put_nowait((ts, gained.tobytes()))
            frame_count += 1
            if frame_count % 50 == 1:
                self._logger.debug("mic: %d frames, last pcm=%d bytes", frame_count, gained.nbytes)

        self._mic_unsub = capture.on_audio_chunk(_on_chunk)
        self._logger.info("mic capture: subscribed to in-process AudioCaptureSource")

        # The format follows the capture source (onboard mic: 16kHz mono); no longer assume
        # the bus stream's 44.1kHz.
        if not self._audio_in_format_locked:
            self._audio_in_rate = capture.sample_rate
            self._audio_in_channels = capture.channels

        try:
            while not self._stop_mic_signal.is_set() and not self._stop_event.is_set():
                try:
                    ts_mono, pcm = mic_q.get(timeout=0.2)
                except queue.Empty:
                    continue
                with contextlib.suppress(queue.Full):
                    self._audio_in_q.put_nowait((ts_mono, pcm))
        finally:
            if self._mic_unsub is not None:
                self._mic_unsub()
                self._mic_unsub = None

    def _loop(self) -> None:
        last_frame_at = 0.0
        frame_interval = 1.0 / self._fps
        last_heartbeat_at = 0.0

        while not self._stop_event.is_set():
            try:
                req = self._requests.get_nowait()
            except queue.Empty:
                req = None
            if isinstance(req, Future):
                self._finish(req)
                continue
            if isinstance(req, _StartRequest):
                try:
                    if self._output_audio_sub is not None:
                        self._output_audio_sub.drain()
                    while True:
                        try:
                            self._audio_in_q.get_nowait()
                        except queue.Empty:
                            break
                        self._audio_in_q.task_done()
                    self._av_start_mono = None
                    self._open_ffmpeg(req.file_name, include_mic=req.include_mic)
                    if self._ffmpeg.poll() is not None:
                        self._close_ffmpeg()
                        raise RuntimeError("ffmpeg stopped before recording began")
                    if req.include_mic:
                        self._start_mic()
                except Exception as exc:
                    self._start_failed = str(exc)
                    self._logger.exception("failed to start recording")
                    with contextlib.suppress(Exception):
                        self._close_ffmpeg()
                    self._close_audio_writers()
                    self._clear_recording_files()
                    with self._recording_lock:
                        self._info = RecordingInfo(recording=False)
                    continue
                last_frame_at = 0.0
            if not self.status().recording:
                time.sleep(0.05)
                continue

            now = time.time()
            if now - last_heartbeat_at >= 2.0:
                try:
                    info = self.status()
                    self._logger.debug(
                        "heartbeat file=%s in_q=%s",
                        info.file_name,
                        self._audio_in_q.qsize(),
                    )
                except Exception:
                    pass
                last_heartbeat_at = now

            # ---- Video (gated on mic-ready when mic is enabled) ----
            # On real hardware the first mic chunk arrives <1s and the gate
            # opens normally, ensuring A/V share the same _av_start_mono.
            # When mic is unavailable (e.g. macOS dev without Zenoh), bypass
            # the gate after a 3s timeout so pure-video recording still works.
            # We do NOT set _mic_ready here — if mic arrives late, it can
            # still latch _av_start_mono properly.
            _video_ok = not self._mic_enabled or self._mic_ready.is_set()
            if not _video_ok and time.monotonic() - self._ffmpeg_started_at > 3.0:
                _video_ok = True
            if _video_ok and now - last_frame_at >= frame_interval:
                try:
                    frame = self._get_latest_video_frame()
                    if frame is not None and self._video_stdin is not None:
                        self._write_frame(frame)
                except Exception as e:
                    self._logger.warning("video frame failed: %s", e)
                    with contextlib.suppress(Exception):
                        self._close_ffmpeg()
                    self._close_audio_writers()
                    self._stop_mic()
                    self._clear_recording_files()
                    with self._recording_lock:
                        self._info = RecordingInfo(recording=False)
                        self._start_failed = str(e)
                    continue
                # Advance by frame_interval to keep PTS aligned — otherwise GIL
                # jitter accumulates and ffmpeg -r produces stuttery video.
                last_frame_at += frame_interval
                # Snap forward when we fell behind (e.g. long GIL pause).
                if now - last_frame_at > frame_interval:
                    last_frame_at = now

            # ---- Audio output (Mixer subscription, gated like video) ----
            if self._mic_ready.is_set() and self._audio_out_wav is not None and self._output_audio_sub is not None:
                try:
                    chunk = self._output_audio_sub.get_nowait()
                    self._output_audio_sub.task_done()
                    self._write_output_audio_chunk(chunk, time.monotonic())
                except queue.Empty:
                    pass
                except Exception as e:
                    self._logger.warning("audio-out write failed: %s", e)

            # ---- Audio input (mic) ----
            # Drain ALL available chunks per iteration — processing only one
            # causes queue buildup when the loop is busy encoding video frames.
            if self._audio_in_wav_path is not None:
                drained = 0
                while True:
                    try:
                        ts_mono, pcm = self._audio_in_q.get_nowait()
                        self._audio_in_q.task_done()
                        self._write_input_audio_event(ts_mono, pcm)
                        drained += 1
                    except queue.Empty:
                        break
                    except Exception as e:
                        self._logger.warning("audio-in write failed: %s", e)
                        break
                if drained > 2:
                    self._logger.debug("audio-in drained %d chunks in one tick", drained)

            time.sleep(0.005)


# ══════════════════════════════════════════════════════════════════════════════
# VideoRecorderWorkerProvider REMOVED (2026-06-29, feat/recording-arch).
#
# VideoRecorderWorker is now constructed directly in
#   src/channel.py : _bootstrap_reachy_mini()
# alongside the vision backends (same pattern: direct construction, no IoC).
#
# If your mode's providers.py imports VideoRecorderWorkerProvider:
#   1. Remove the import + instance from your providers.py
#   2. If your mode imports reachy_mini_chan → no further changes needed,
#      the worker is created inside _bootstrap_reachy_mini.
#   3. If your mode does NOT import reachy_mini_chan, construct the
#      worker directly using the same pattern as channel.py L220-258.
#
# Affected modes (still referencing the deleted class):
#   beloved, admirer, neg, show, live_stream, aff
# ══════════════════════════════════════════════════════════════════════════════
