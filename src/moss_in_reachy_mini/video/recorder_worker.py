import datetime
import json
import logging
import os
import queue
import shutil
import subprocess
import threading
import time
import wave
from dataclasses import dataclass
from typing import Optional

import numpy as np
from ghoshell_moss.contracts import Workspace, Storage
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_container import Container, IoCContainer, Provider
from reachy_mini import ReachyMini

from moss_in_reachy_mini.audio.mixer import OutputSubscription
from framework.vision.frame_source import FrameSource
from moss_in_reachy_mini.video.recorder_debug_logger import get_video_recorder_logger
from moss_in_reachy_mini.video.settings import VideoRecordSettings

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
    - Audio input: subscribed from Matrix Zenoh ``audio/pcm`` stream
      (same source used by ASR / waveform).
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
        container: IoCContainer | None = None,
        matrix: Matrix | None = None,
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
        self._zenoh_unsub: callable | None = None

        # Matrix session for subscribing to audio/pcm Zenoh stream
        # (same mic source used by ASR / waveform).
        self._matrix = matrix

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

        # Start requests are executed in the worker loop to avoid blocking the agent thread.
        self._start_q: queue.Queue[_StartRequest] = queue.Queue(maxsize=1)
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
        self.start()
        with self._recording_lock:
            if self._info.recording:
                self._logger.info("already recording: %s", self._info.file_name)
                return self._info.file_name

            now = time.time()
            ts = datetime.datetime.fromtimestamp(now).strftime("%Y%m%d_%H%M%S")
            safe_note = "".join(c for c in note.strip().replace(" ", "_") if c.isalnum() or c in "-_")
            suffix = f"_{safe_note}" if safe_note else ""
            file_name = f"reachy_mini_{ts}{suffix}.mp4"
            self._info = RecordingInfo(recording=True, file_name=file_name, started_at=now, note=note)
            self._last_result = None

        # Clear any stale buffered audio from previous sessions
        if self._output_audio_sub is not None:
            self._output_audio_sub.drain()
        while not self._audio_in_q.empty():
            try:
                self._audio_in_q.get_nowait()
                self._audio_in_q.task_done()
            except queue.Empty:
                break

        include_mic = self._mic_enabled and self._mic_supported()
        self._start_failed = ""
        self._av_start_mono = None
        self._logger.info("queue start file=%s mic=%s", file_name, include_mic)
        try:
            # Best-effort: if a previous request is still pending, drop it.
            while not self._start_q.empty():
                try:
                    self._start_q.get_nowait()
                except queue.Empty:
                    break
            self._start_q.put_nowait(_StartRequest(file_name=file_name, include_mic=include_mic))
        except queue.Full:
            # Shouldn't happen due to draining above; fail closed.
            self._start_failed = "start queue full"
            with self._recording_lock:
                self._info = RecordingInfo(recording=False)
            raise RuntimeError("failed to start recording: start queue full")

        return file_name

    def stop_recording(self) -> str:
        self._logger.info("stop_recording")
        with self._recording_lock:
            if not self._info.recording:
                self._logger.info("stop_recording: not recording")
                return ""
            file_name = self._info.file_name
            started_at = self._info.started_at
            self._info = RecordingInfo(recording=False)

        # Wait for the worker thread to finish opening ffmpeg (up to 6s).
        # Otherwise short recordings (start→stop < ~1s) silently fail because
        # _open_ffmpeg blocks on the first camera frame.
        waited = 0.0
        while self._ffmpeg is None and self._rec_dir is None and waited < 6.0:
            time.sleep(0.1)
            waited += 0.1

        if self._ffmpeg is None and self._rec_dir is None:
            # Worker never started ffmpeg — drain the pending start request.
            try:
                while not self._start_q.empty():
                    self._start_q.get_nowait()
            except Exception:
                pass
            self._logger.warning("stop_recording: recording not fully started")
            return ""

        self._stop_mic()
        out_path = os.path.join(self._storage.abspath(), file_name)
        result = self._finalize_recording(out_path, started_at=started_at)
        self._last_result = result
        return out_path

    def last_result(self) -> RecordingResult | None:
        return self._last_result

    def last_error(self) -> str:
        return self._start_failed

    def _mic_supported(self) -> bool:
        # Mic audio comes from Zenoh audio/pcm stream (same source as ASR)
        return self._matrix is not None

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
            )
        except FileNotFoundError as e:
            self._close_audio_writers()
            raise RuntimeError("ffmpeg not found in PATH") from e

        self._ffmpeg_err = b""
        self._ffmpeg_err_thread = threading.Thread(target=self._read_ffmpeg_stderr, daemon=True)
        self._ffmpeg_err_thread.start()

        self._video_stdin = self._ffmpeg.stdin
        self._audio_in_cursor_s = 0.0
        self._audio_out_cursor_s = 0.0
        self._audio_in_format_locked = False
        self._mic_ready.clear()

        # When mic is enabled, defer _av_start_mono until the first mic chunk
        # lands so video & audio share the same time-zero.
        if not self._mic_enabled:
            self._av_start_mono = time.monotonic()
            self._mic_ready.set()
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
        finally:
            if self._ffmpeg_err_thread is not None:
                self._ffmpeg_err_thread.join(timeout=0.2)
            err = self._ffmpeg_err.decode("utf-8", errors="ignore")
            if err:
                self._logger.error("ffmpeg stderr: %s", err)
            if self._ffmpeg.returncode not in (0, None):
                raise RuntimeError(f"ffmpeg exited with code {self._ffmpeg.returncode}: {err}")
            self._ffmpeg = None
            self._ffmpeg_err_thread = None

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
                out_path,
            ]
        )

        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode != 0:
            err = (proc.stderr or b"").decode("utf-8", errors="ignore")
            raise RuntimeError(f"ffmpeg mux failed: {err}")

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
        self._mic_thread = threading.Thread(target=self._mic_loop, daemon=True)
        self._mic_thread.start()

    def _stop_mic(self) -> None:
        # Unsubscribe Zenoh callback
        if self._zenoh_unsub is not None:
            try:
                self._zenoh_unsub()
            except Exception:
                pass
            self._zenoh_unsub = None
        if self._mic_thread is None:
            return
        self._mic_thread.join(timeout=1.0)
        self._mic_thread = None

    def _mic_loop(self) -> None:
        """Subscribe to Zenoh audio/pcm stream — the single mic source for the system."""
        try:
            from ghoshell_moss.host.speech.capture.matrix_audio_transport import MatrixAudioTransport
            from ghoshell_moss.host.speech.capture.miniaudio_capture import unpack_chunk

            transport = MatrixAudioTransport(matrix=self._matrix)
            zenoh_q: queue.Queue[tuple[float, bytes]] = queue.Queue(maxsize=1200)

            _chunk_count = 0

            def _on_pcm_chunk(raw: bytes) -> None:
                nonlocal _chunk_count
                try:
                    chunk = unpack_chunk(raw)
                    import numpy as np
                    gained = (chunk.samples.astype(np.float64) * 9.0).clip(-32767, 32767).astype(np.int16)
                    # Latch A/V time-zero on first mic chunk so video and mic
                    # audio share the exact same starting point.
                    if not self._mic_ready.is_set():
                        self._av_start_mono = time.monotonic()
                        # Flush stale mixer-output chunks that arrived before the
                        # mic was ready, otherwise they pile up at position 0.
                        if self._output_audio_sub is not None:
                            self._output_audio_sub.drain()
                        self._mic_ready.set()
                        self._logger.info("mic ready: A/V time-zero latched at %s", self._av_start_mono)
                    ts = time.monotonic() - self._mic_delay_s
                    zenoh_q.put_nowait((ts, gained.tobytes()))
                    _chunk_count += 1
                    if _chunk_count % 50 == 1:
                        self._logger.debug("zenoh mic: %d chunks, last pcm=%d bytes", _chunk_count, len(chunk.samples))
                except Exception as e:
                    self._logger.warning("zenoh mic unpack failed: %s", e)

            self._zenoh_unsub = transport.sub_pcm_callback(_on_pcm_chunk)
            self._logger.info("mic capture: subscribed to audio/pcm Zenoh stream")

            if not self._audio_in_format_locked:
                self._audio_in_rate = 44100
                self._audio_in_channels = 1

            while self.status().recording and not self._stop_event.is_set():
                try:
                    ts_mono, pcm = zenoh_q.get(timeout=0.2)
                except queue.Empty:
                    continue
                try:
                    self._audio_in_q.put_nowait((ts_mono, pcm))
                except queue.Full:
                    pass
        except Exception as e:
            self._logger.warning("Zenoh mic subscription failed: %s", e)

    def _loop(self) -> None:
        last_frame_at = 0.0
        frame_interval = 1.0 / self._fps
        last_heartbeat_at = 0.0

        while not self._stop_event.is_set():
            if not self.status().recording:
                time.sleep(0.05)
                continue

            # Lazily start ffmpeg inside worker thread so agent command won't block.
            if self._ffmpeg is None and self._rec_dir is None:
                try:
                    req = self._start_q.get_nowait()
                except queue.Empty:
                    req = None
                if req is not None:
                    try:
                        self._logger.info("background starting ffmpeg: %s", req.file_name)
                        self._open_ffmpeg(req.file_name, include_mic=req.include_mic)
                        # Fail fast if ffmpeg exits immediately (common when pipes are misconfigured).
                        time.sleep(0.05)
                        if self._ffmpeg is not None and self._ffmpeg.poll() is not None:
                            self._close_ffmpeg()
                        if req.include_mic:
                            self._start_mic()
                    except Exception as e:
                        self._start_failed = str(e)
                        self._logger.exception("failed to start")
                        with self._recording_lock:
                            self._info = RecordingInfo(recording=False)
                        # Best-effort cleanup
                        try:
                            self._close_audio_writers()
                        except Exception:
                            pass
                        try:
                            if self._rec_dir and not self._keep_tmp:
                                shutil.rmtree(self._rec_dir, ignore_errors=True)
                        except Exception:
                            pass
                        self._rec_dir = None
                        self._tmp_video_path = None
                        time.sleep(0.1)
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
            if self._mic_ready.is_set() and now - last_frame_at >= frame_interval:
                frame = self._get_latest_video_frame()
                if frame is not None and self._video_stdin is not None:
                    try:
                        self._video_stdin.write(frame.tobytes())
                    except BlockingIOError:
                        pass
                    except Exception as e:
                        self._logger.warning("video write failed: %s", e)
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


class VideoRecorderWorkerProvider(Provider[VideoRecorderWorker]):
    def singleton(self) -> bool:
        return True

    def factory(self, con: IoCContainer) -> VideoRecorderWorker:
        mini = con.force_fetch(ReachyMini)
        frame_source = con.force_fetch(FrameSource)
        ws = con.force_fetch(Workspace)
        storage = ws.runtime().sub_storage("video_records")
        if not hasattr(storage, "abspath"):
            raise TypeError("workspace runtime storage does not support abspath()")

        # Subscribe to mixer output audio instead of having Player push directly.
        from moss_in_reachy_mini.audio.mixer import AudioMixer

        try:
            mixer = con.force_fetch(AudioMixer)
            output_audio_sub = mixer.subscribe_output("video_recorder")
        except Exception:
            output_audio_sub = None

        # Get Matrix for Zenoh audio/pcm mic subscription (same source used by ASR)
        try:
            matrix = con.force_fetch(Matrix)
        except Exception:
            matrix = None

        cfg = VideoRecordSettings()

        return VideoRecorderWorker(
            mini=mini,
            frame_source=frame_source,
            storage=storage,
            fps=cfg.video_record_fps,
            mic_enabled=cfg.video_record_mic_enabled,
            mic_rate=cfg.video_record_mic_rate,
            mic_channels=cfg.video_record_mic_channels,
            mic_delay_ms=cfg.video_record_mic_delay_ms,
            x264_crf=cfg.video_record_x264_crf,
            x264_preset=cfg.video_record_x264_preset,
            audio_bitrate_kbps=cfg.video_record_audio_bitrate_kbps,
            scale=cfg.video_record_scale,
            max_width=cfg.video_record_max_width,
            max_height=cfg.video_record_max_height,
            keep_tmp=cfg.video_record_keep_tmp,
            output_audio_sub=output_audio_sub,
            container=con,
            matrix=matrix,
        )
