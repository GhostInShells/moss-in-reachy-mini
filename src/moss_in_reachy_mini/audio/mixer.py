import logging
import os
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np
from ghoshell_common.contracts import LoggerItf
from ghoshell_container import IoCContainer, Provider
from reachy_mini import ReachyMini

from moss_in_reachy_mini.audio.pcm_utils import ensure_2d_f32, ensure_channels, resample_f32


def _ensure_2d_f32(data: np.ndarray) -> np.ndarray:
    return ensure_2d_f32(data, allow_transpose=True)


def _ensure_channels(data: np.ndarray, channels: int) -> np.ndarray:
    return ensure_channels(
        data,
        channels,
        default_channels=1,
        allow_transpose=True,
    )


def _resample_f32(data: np.ndarray, *, origin_rate: int, target_rate: int) -> np.ndarray:
    return resample_f32(data, origin_rate=origin_rate, target_rate=target_rate, allow_transpose=True)


@dataclass
class _Source:
    name: str
    buffers: deque[np.ndarray]
    enabled: bool = True
    closed: bool = False


@dataclass
class _OutputSubscriber:
    name: str
    q: "queue.Queue[np.ndarray]"
    drop_policy: str  # "drop_new" | "drop_oldest"
    closed: threading.Event


class OutputSubscription:
    """Handle returned by AudioMixer.subscribe_output()."""

    def __init__(self, mixer: "AudioMixer", sub: _OutputSubscriber):
        self._mixer = mixer
        self._sub = sub

    @property
    def rate(self) -> int:
        return self._mixer.sample_rate()

    @property
    def channels(self) -> int:
        return self._mixer.channels()

    def get(self, timeout: float | None = None) -> np.ndarray:
        return self._sub.q.get(timeout=timeout)

    def get_nowait(self) -> np.ndarray:
        return self._sub.q.get_nowait()

    def task_done(self) -> None:
        self._sub.q.task_done()

    def drain(self) -> None:
        while True:
            try:
                self._sub.q.get_nowait()
                self._sub.q.task_done()
            except queue.Empty:
                break

    def close(self) -> None:
        self._mixer._unsubscribe_output(self)


class AudioMixer:
    """Single-output audio mixer.

    All producers (TTS, play_sound, etc.) should push PCM into this mixer.
    The mixer is the only component that pushes to `mini.media.push_audio_sample()`.

    This avoids:
    - interleaving/chunk-fighting when multiple producers push concurrently
    - "Output stream is not open" warnings caused by competing start/stop calls
    """

    def __init__(
        self,
        mini: ReachyMini,
        *,
        logger: LoggerItf | None = None,
        chunk_ms: int = 20,
        max_output_buffers: int = 20,
    ) -> None:
        self._mini = mini
        self._logger = logger or logging.getLogger("AudioMixer")
        self._chunk_ms = int(chunk_ms)
        self._max_output_buffers = max(1, int(max_output_buffers))

        self._lock = threading.Lock()
        self._sources: dict[str, _Source] = {}
        self._output_subs: dict[str, _OutputSubscriber] = {}

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        self._sr: int | None = None
        self._ch: int | None = None
        self._output_started: bool = False

        try:
            self._gain = max(0.0, min(1.0, float(os.getenv("REACHY_MINI_VOLUME", "1.0"))))
        except Exception:
            self._gain = 1.0

    def set_volume(self, gain: float) -> None:
        self._gain = max(0.0, min(1.0, float(gain)))

    def volume(self) -> float:
        return self._gain

    def sample_rate(self) -> int:
        return int(self._sr or 0)

    def channels(self) -> int:
        return int(self._ch or 0)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="AudioMixer", daemon=True)
            self._thread.start()
        self._ensure_output_open()

    def stop(self, *, join_timeout_s: float = 1.0) -> None:
        self._stop.set()
        th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=float(join_timeout_s))
        self._thread = None

    def clear(self, source_id: str) -> None:
        should_flush = False
        with self._lock:
            src = self._sources.get(source_id)
            if src is not None:
                src.buffers.clear()

            for other_id, other in self._sources.items():
                if other_id == source_id:
                    continue
                if not other.enabled:
                    continue
                if other.buffers:
                    should_flush = False
                    break
            else:
                should_flush = True

        if should_flush:
            try:
                self._mini.media.audio.clear_player()
            except Exception:
                pass

    def set_enabled(self, source_id: str, enabled: bool) -> None:
        with self._lock:
            src = self._sources.get(source_id)
            if src is None:
                src = _Source(name=source_id, buffers=deque(), enabled=bool(enabled))
                self._sources[source_id] = src
            else:
                src.enabled = bool(enabled)

    def push(
        self,
        source_id: str,
        data: np.ndarray,
        *,
        rate: int,
        channels: int,
    ) -> None:
        if self._stop.is_set():
            self._logger.warning("[mixer] push(%s) IGNORED: mixer is stopped", source_id)
            return

        self.start()
        self._ensure_output_open()

        sr_out = self._sr or rate
        ch_out = self._ch or channels

        arr = _ensure_2d_f32(data)
        arr = _ensure_channels(arr, channels)
        if rate != sr_out:
            arr = _resample_f32(arr, origin_rate=int(rate), target_rate=int(sr_out))
        if channels != ch_out:
            arr = _ensure_channels(arr, int(ch_out))
        arr = np.clip(arr, -1.0, 1.0)
        arr = np.ascontiguousarray(arr)

        with self._lock:
            src = self._sources.get(source_id)
            if src is None:
                src = _Source(name=source_id, buffers=deque())
                self._sources[source_id] = src
                self._logger.info(
                    "[mixer] push(%s) FIRST: rate=%d ch=%d frames=%d",
                    source_id, rate, channels, arr.shape[0],
                )
            src.buffers.append(arr)

    def subscribe_output(
        self,
        name: str,
        *,
        max_queue: int = 400,
        drop_policy: str = "drop_oldest",
    ) -> OutputSubscription:
        sub = _OutputSubscriber(
            name=name,
            q=queue.Queue(maxsize=max(1, int(max_queue))),
            drop_policy=drop_policy,
            closed=threading.Event(),
        )
        with self._lock:
            old = self._output_subs.pop(name, None)
            if old is not None:
                old.closed.set()
            self._output_subs[name] = sub
        return OutputSubscription(self, sub)

    def _unsubscribe_output(self, sub: OutputSubscription) -> None:
        with self._lock:
            stored = self._output_subs.get(sub._sub.name)
            if stored is not sub._sub:
                return
            self._output_subs.pop(sub._sub.name, None)
        sub._sub.closed.set()

    def _ensure_output_open(self) -> None:
        if self._output_started:
            return
        with self._lock:
            if self._output_started:
                return
            self._mini.media.start_playing()
            sr = int(self._mini.media.get_output_audio_samplerate())
            ch = int(self._mini.media.get_output_channels())
            if sr <= 0:
                sr = 16000
            if ch <= 0:
                ch = 2
            self._sr = sr
            self._ch = ch
            self._output_started = True

    def _pop_frames(self, src: _Source, frames: int) -> list[np.ndarray]:
        """Pop up to *frames* worth of arrays from src.buffers. Must hold _lock."""
        out: list[np.ndarray] = []
        remain = frames
        while remain > 0 and src.buffers:
            head = src.buffers[0]
            if head.shape[0] <= remain:
                out.append(head)
                remain -= head.shape[0]
                src.buffers.popleft()
            else:
                out.append(head[:remain])
                src.buffers[0] = head[remain:]
                remain = 0
        return out

    @staticmethod
    def _assemble_chunk(parts: list[np.ndarray], frames: int, ch: int) -> np.ndarray:
        if not parts:
            return np.zeros((frames, ch), dtype=np.float32)
        chunk = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
        if chunk.shape[0] < frames:
            pad = np.zeros((frames - chunk.shape[0], ch), dtype=np.float32)
            chunk = np.concatenate([chunk, pad], axis=0)
        return chunk

    # ---- loop sub-methods (split for testability) --------------------------

    def _output_params(self) -> tuple[int, int, int]:
        sr = int(self._sr or 16000)
        ch = int(self._ch or 2)
        frames = max(1, int(sr * self._chunk_ms / 1000))
        return sr, ch, frames

    def _snapshot_sources(self) -> list[_Source]:
        with self._lock:
            return list(self._sources.values())

    def _collect_chunks(self, sources: list[_Source], frames: int, ch: int) -> tuple[list[np.ndarray], bool]:
        raw_parts: list[list[np.ndarray]] = []
        any_data = False
        with self._lock:
            for src in sources:
                if not src.enabled:
                    continue
                if not src.buffers:
                    continue
                any_data = True
                parts = self._pop_frames(src, frames)
                raw_parts.append(parts)
                total = sum(p.shape[0] for p in parts)
                self._logger.debug(
                    "[mixer] collect %s: popped=%d remain=%d",
                    src.name, total, sum(b.shape[0] for b in src.buffers),
                )
        chunks = [self._assemble_chunk(parts, frames, ch) for parts in raw_parts]
        return chunks, any_data

    @staticmethod
    def _mix_chunks(chunks: list[np.ndarray], *, frames: int, ch: int, gain: float = 1.0) -> np.ndarray:
        """Pure: sum float32 chunks into a (frames, ch) mixed array."""
        mixed = np.zeros((frames, ch), dtype=np.float32)
        for chunk in chunks:
            if chunk.shape[0] > 0:
                mixed += chunk
        if gain < 1.0:
            mixed *= gain
        return np.clip(mixed, -1.0, 1.0)

    def _output_to_hardware(self, mixed: np.ndarray) -> None:
        self._mini.media.push_audio_sample(mixed)

    def _fanout_to_subscribers(self, mixed: np.ndarray) -> None:
        with self._lock:
            output_subs = list(self._output_subs.values())
        for sub in output_subs:
            if sub.closed.is_set():
                continue
            try:
                sub.q.put_nowait(mixed.copy())
            except queue.Full:
                if sub.drop_policy == "drop_oldest":
                    try:
                        sub.q.get_nowait()
                        sub.q.task_done()
                        sub.q.put_nowait(mixed.copy())
                    except Exception:
                        pass

    def _sleep_till_next(self, next_ts: float, frames: int, sr: int) -> float:
        next_ts += float(frames) / float(sr)
        sleep_s = next_ts - time.monotonic()
        if sleep_s > 0:
            time.sleep(min(sleep_s, 0.05))
        else:
            next_ts = time.monotonic()
        return next_ts

    def _loop(self) -> None:
        next_ts = time.monotonic()
        silent_ticks = 0
        while not self._stop.is_set():
            try:
                self._ensure_output_open()
                sr, ch, frames = self._output_params()
                sources = self._snapshot_sources()
                chunks, any_data = self._collect_chunks(sources, frames, ch)
                mixed = self._mix_chunks(chunks, frames=frames, ch=ch, gain=self._gain)
                if any_data:
                    self._output_to_hardware(mixed)
                self._fanout_to_subscribers(mixed)
                next_ts = self._sleep_till_next(next_ts, frames, sr)

                # Only count ticks where NO data was collected.  Buffer-empty-
                # after-pop is NOT silence — the source just drained its
                # backlog this tick.
                if not any_data:
                    silent_ticks += 1
                    if silent_ticks == 1 or silent_ticks % 50 == 0:
                        enabled_names = [s.name for s in sources if s.enabled]
                        all_names = [s.name for s in sources]
                        self._logger.warning(
                            "[mixer] enabled=%s (all=%s) ALL EMPTY for %d ticks (~%.1fs)",
                            enabled_names, all_names, silent_ticks,
                            silent_ticks * self._chunk_ms / 1000.0,
                        )
                else:
                    if silent_ticks >= 50:
                        self._logger.info(
                            "[mixer] recovering from %d silent ticks, re-opening output",
                            silent_ticks,
                        )
                        self._output_started = False
                    elif silent_ticks > 0:
                        self._logger.info(
                            "[mixer] RESUME after %d silent ticks, mixed %d chunks=%d frames",
                            silent_ticks, len(chunks), mixed.shape[0],
                        )
                    silent_ticks = 0
            except Exception as e:
                self._logger.warning("AudioMixer loop error: %s", e)
                time.sleep(0.05)


class AudioMixerProvider(Provider[AudioMixer]):

    def singleton(self) -> bool:
        return True

    def factory(self, con: IoCContainer) -> AudioMixer:
        logger = con.force_fetch(LoggerItf)
        mini = con.force_fetch(ReachyMini)
        mixer = AudioMixer(mini, logger=logger)
        mixer.start()
        return mixer
