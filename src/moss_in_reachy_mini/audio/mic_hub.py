import asyncio
import logging
import os
import queue
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import scipy.signal as signal
from ghoshell_moss.contracts import LoggerItf
from framework.listener.async_concepts import AsyncAudioInput

logger = logging.getLogger(__name__)


DropPolicy = Literal["drop_new", "drop_oldest"]


@dataclass
class _Subscriber:
    name: str
    q: "queue.Queue[bytes]"
    drop_policy: DropPolicy
    closed: threading.Event


# ======================================================================
# AudioSource — pluggable microphone capture
# ======================================================================


class AudioSource(ABC):
    """Pluggable audio capture backend.

    MicHub uses this to read raw PCM frames.  The default implementation
    is PyAudioSource (local microphone); WebRTCAudioSource streams audio
    from a remote Reachy Mini daemon.
    """

    @abstractmethod
    def open(self, *, rate: int, channels: int, frames_per_buffer: int) -> None:
        """Start capturing."""
        ...

    @abstractmethod
    def read(self, frames: int) -> bytes:
        """Read *frames* worth of raw PCM data (int16 interleaved)."""
        ...

    @abstractmethod
    def close(self) -> None:
        """Stop capturing and release resources."""
        ...


class PyAudioSource(AudioSource):
    """Capture from the local microphone via PyAudio / PortAudio."""

    def __init__(self, device_index: Optional[int] = None) -> None:
        self._device_index = device_index
        self._pa = None
        self._stream = None

    def open(self, *, rate: int, channels: int, frames_per_buffer: int) -> None:
        import pyaudio  # type: ignore

        self._pa = pyaudio.PyAudio()
        self._stream = self._pa.open(
            format=pyaudio.paInt16,
            channels=channels,
            rate=rate,
            input=True,
            input_device_index=self._device_index,
            frames_per_buffer=frames_per_buffer,
        )

    def read(self, frames: int) -> bytes:
        if self._stream is None:
            return b"\x00" * (frames * 2)
        try:
            return self._stream.read(frames, exception_on_overflow=False)
        except Exception:
            return b"\x00" * (frames * 2)

    def close(self) -> None:
        try:
            if self._stream is not None:
                self._stream.stop_stream()
                self._stream.close()
        except Exception:
            pass
        self._stream = None
        try:
            if self._pa is not None:
                self._pa.terminate()
        except Exception:
            pass
        self._pa = None


class WebRTCAudioSource(AudioSource):
    """Capture from a remote Reachy Mini daemon via WebRTC / GStreamer.

    Polls ``mini.media.audio.get_audio_sample()`` which yields float32
    stereo chunks, and converts them to int16 mono for MicHub.
    """

    def __init__(self, host: str, port: int = 8000) -> None:
        self._host = host
        self._port = port
        self._mini = None
        self._rate = 16000
        self._channels = 1
        self._buffer = bytearray()
        self._running = False
        self._logger = logging.getLogger("WebRTCAudioSource")

    # -- AudioSource interface ------------------------------------------------

    def open(self, *, rate: int, channels: int, frames_per_buffer: int) -> None:
        from reachy_mini import ReachyMini

        self._rate = rate
        self._channels = channels

        self._logger.info(
            "WebRTCAudioSource: connecting to %s:%s (webrtc backend)",
            self._host, self._port,
        )
        self._mini = ReachyMini(
            host=self._host,
            port=self._port,
            connection_mode="network",
            media_backend="webrtc",
            log_level="WARNING",
        )
        self._mini.media.audio.start_recording()
        self._running = True
        self._logger.info("WebRTCAudioSource: recording started")

    def read(self, frames: int) -> bytes:
        if self._mini is None or not self._running:
            return b"\x00" * (frames * 2 * self._channels)

        bytes_per_frame = 2 * self._channels
        bytes_needed = frames * bytes_per_frame

        # Fill buffer from WebRTC audio until we have enough.
        deadline = time.time() + 0.2
        while len(self._buffer) < bytes_needed and time.time() < deadline:
            try:
                chunk = self._mini.media.audio.get_audio_sample()
            except Exception:
                break
            if chunk is None:
                time.sleep(0.005)
                continue

            # chunk: float32 stereo (N, 2) → int16 mono
            if chunk.ndim == 2 and chunk.shape[1] >= 1:
                mono = chunk[:, 0]  # take left channel
            else:
                mono = np.asarray(chunk).ravel()

            # Convert float32 [-1,1] to int16
            mono = np.clip(mono, -1.0, 1.0)
            int16_data = (mono * 32767).astype(np.int16)

            if self._channels == 2:
                stereo = np.column_stack((int16_data, int16_data))
                self._buffer.extend(stereo.tobytes())
            else:
                self._buffer.extend(int16_data.tobytes())

        if len(self._buffer) < bytes_needed:
            result = bytes(self._buffer) + b"\x00" * (bytes_needed - len(self._buffer))
            self._buffer.clear()
            return result

        result = bytes(self._buffer[:bytes_needed])
        del self._buffer[:bytes_needed]
        return result

    def close(self) -> None:
        self._running = False
        if self._mini is not None:
            try:
                self._mini.media.audio.stop_recording()
            except Exception:
                pass
            try:
                self._mini.__exit__(None, None, None)
            except Exception:
                pass
            self._mini = None
        self._buffer.clear()
        self._logger.info("WebRTCAudioSource: closed")


# ======================================================================
# MicHub — microphone capture fan-out
# ======================================================================


class MicHub:
    """Single microphone capture fan-out.

    The hub opens the physical microphone exactly once, then distributes
    captured PCM frames (int16 interleaved) to multiple subscribers.

    The audio source is pluggable: PyAudio (local mic) by default, or
    WebRTC (remote Reachy Mini daemon) when ``REACHY_AUDIO_HOST`` is set.
    """

    def __init__(
        self,
        *,
        source: AudioSource,
        rate: int,
        channels: int,
        frames_per_buffer: int,
        logger: LoggerItf | None = None,
    ) -> None:
        self._logger = logger or logging.getLogger("MicHub")
        self._source = source
        self._rate = int(rate)
        self._channels = int(channels)
        self._frames_per_buffer = int(frames_per_buffer)

        self._lock = threading.Lock()
        self._subs: dict[str, _Subscriber] = {}

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def rate(self) -> int:
        return self._rate

    @property
    def channels(self) -> int:
        return self._channels

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return

        self._source.open(
            rate=self._rate,
            channels=self._channels,
            frames_per_buffer=self._frames_per_buffer,
        )

        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="MicHub", daemon=True)
        self._thread.start()
        self._logger.info(
            "MicHub started rate=%s channels=%s fpb=%s source=%s",
            self._rate, self._channels, self._frames_per_buffer,
            type(self._source).__name__,
        )

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._thread = None
        self._source.close()
        self._logger.info("MicHub stopped")

    def subscribe(
        self,
        name: str,
        *,
        max_queue: int = 400,
        drop_policy: DropPolicy = "drop_oldest",
    ) -> "MicSubscription":
        self.start()
        sub = _Subscriber(
            name=name,
            q=queue.Queue(maxsize=max(1, int(max_queue))),
            drop_policy=drop_policy,
            closed=threading.Event(),
        )
        with self._lock:
            # Replace existing subscription with the same name.
            old = self._subs.pop(name, None)
            if old is not None:
                old.closed.set()
            self._subs[name] = sub
        return MicSubscription(self, sub)

    def new_audio_input(
        self,
        name: str,
        *,
        max_queue: int = 400,
        drop_policy: DropPolicy = "drop_oldest",
    ) -> AsyncAudioInput:
        return MicHubAudioInput(
            hub=self,
            name=name,
            max_queue=max_queue,
            drop_policy=drop_policy,
        )

    def _unsubscribe(self, sub: _Subscriber) -> None:
        with self._lock:
            cur = self._subs.get(sub.name)
            if cur is sub:
                self._subs.pop(sub.name, None)
        sub.closed.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                data = self._source.read(self._frames_per_buffer)
            except Exception as e:
                self._logger.warning("MicHub read failed: %s", e)
                time.sleep(0.01)
                continue

            with self._lock:
                subs = list(self._subs.values())

            if not data:
                continue

            for sub in subs:
                if sub.closed.is_set():
                    continue
                try:
                    sub.q.put_nowait(data)
                except queue.Full:
                    if sub.drop_policy == "drop_new":
                        continue
                    try:
                        sub.q.get_nowait()
                        sub.q.task_done()
                    except Exception:
                        continue
                    try:
                        sub.q.put_nowait(data)
                    except Exception:
                        continue


class MicSubscription:
    def __init__(self, hub: MicHub, sub: _Subscriber) -> None:
        self._hub = hub
        self._sub = sub

    @property
    def rate(self) -> int:
        return self._hub.rate

    @property
    def channels(self) -> int:
        return self._hub.channels

    def get(self, timeout: float | None = None) -> bytes:
        return self._sub.q.get(timeout=timeout)

    def get_nowait(self) -> bytes:
        return self._sub.q.get_nowait()

    def task_done(self) -> None:
        self._sub.q.task_done()

    def drain(self) -> None:
        while not self._sub.q.empty():
            try:
                self._sub.q.get_nowait()
                self._sub.q.task_done()
            except Exception:
                break

    def close(self) -> None:
        self._hub._unsubscribe(self._sub)


class MicHubAudioInput(AsyncAudioInput):
    """AudioInput adapter backed by a MicHub subscription."""

    def __init__(
        self,
        *,
        hub: MicHub,
        name: str,
        max_queue: int,
        drop_policy: DropPolicy,
        dtype: np.dtype = np.int16,
    ) -> None:
        self._hub = hub
        self._name = name
        self._dtype = dtype
        self._sub = hub.subscribe(name=name, max_queue=max_queue, drop_policy=drop_policy)
        self._started = False
        self._closed = False
        self._buffer = bytearray()

    @property
    def input_id(self) -> str:
        return self._name

    @property
    def rate(self) -> int:
        return self._hub.rate

    @property
    def channels(self) -> int:
        return self._hub.channels

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    async def start(self) -> None:
        if self._closed:
            raise OSError("MicHubAudioInput already closed")
        self._started = True
        self._sub.drain()
        self._buffer.clear()

    async def stop(self) -> None:
        self._started = False
        self._sub.drain()
        self._buffer.clear()

    async def closed(self) -> bool:
        return self._closed

    async def close(self, error: Optional[Exception] = None) -> None:
        if self._closed:
            return
        self._closed = True
        self._started = False
        self._buffer.clear()
        try:
            self._sub.close()
        except Exception:
            pass

    def _return_zero(self, duration: float) -> np.ndarray:
        frames = int(self.rate * duration)
        return np.zeros(frames * self.channels, dtype=self.dtype)

    def _resample(self, audio_data: np.ndarray, rate: Optional[int]) -> np.ndarray:
        if rate is None or rate == self.rate:
            return audio_data
        number_of_samples = int(len(audio_data) * float(rate) / self.rate)
        resampled = signal.resample(audio_data, number_of_samples)
        return resampled.astype(self.dtype)

    def _read_sync(self, *, rate: Optional[int] = None, duration: Optional[float] = None) -> np.ndarray:
        if not self._started:
            raise RuntimeError("MicHubAudioInput is not running")

        if duration is None:
            duration = 0.128

        frames_needed = max(1, int(self.rate * duration))
        bytes_per_frame = 2 * self.channels
        bytes_needed = frames_needed * bytes_per_frame

        deadline = time.time() + max(0.2, float(duration) * 2.0)
        while len(self._buffer) < bytes_needed and not self._closed:
            timeout = max(0.0, deadline - time.time())
            if timeout == 0.0:
                break
            try:
                chunk = self._sub.get(timeout=timeout)
                self._sub.task_done()
                self._buffer.extend(chunk)
            except queue.Empty:
                break
            except Exception:
                break

        if len(self._buffer) < bytes_needed:
            return self._return_zero(duration)

        chunk = bytes(self._buffer[:bytes_needed])
        del self._buffer[:bytes_needed]
        np_data = np.frombuffer(chunk, dtype=self.dtype)
        return self._resample(np_data, rate)

    async def read(self, *, rate: Optional[int] = None, duration: Optional[float] = None) -> np.ndarray:
        if not self._started:
            raise RuntimeError("MicHubAudioInput is not running")
        if self._closed:
            raise RuntimeError("MicHubAudioInput is closed")

        try:
            audio_data = await asyncio.to_thread(
                self._read_sync,
                rate=rate,
                duration=duration,
            )
            return audio_data
        except Exception as e:
            logger.exception(f"Error reading audio: {e}")
            raise


# ======================================================================
# Provider
# ======================================================================

from ghoshell_container import IoCContainer, Provider


class MicHubProvider(Provider[MicHub]):

    def singleton(self) -> bool:
        return True

    def factory(self, con: IoCContainer) -> MicHub:
        log = con.force_fetch(LoggerItf)

        # -- resolve audio config from ListenerConfig --
        rate = 16000
        channels = 1
        frames_per_buffer = 2048
        device_index = None

        try:
            from framework.listener.configs import ListenerConfig
            config = con.force_fetch(ListenerConfig)
            pyaudio_cfg = config.audio_input.get(config.use_audio_input)
            if pyaudio_cfg is not None:
                pyaudio_cfg.resolve_env()
                rate = int(pyaudio_cfg.rate)
                channels = pyaudio_cfg.channels
                frames_per_buffer = pyaudio_cfg.chunk_size
                device_index = pyaudio_cfg.get_device_index()
        except Exception:
            pass

        # -- select audio source --
        wifi_host = os.environ.get("REACHY_AUDIO_HOST", "")
        if wifi_host:
            try:
                source = WebRTCAudioSource(host=wifi_host)
                log.info("MicHub: using WebRTC audio from %s", wifi_host)
                return MicHub(
                    source=source,
                    rate=rate,
                    channels=channels,
                    frames_per_buffer=frames_per_buffer,
                    logger=log,
                )
            except Exception as e:
                log.warning(
                    "MicHub: WebRTC audio failed (%s), falling back to PyAudio", e,
                )

        return MicHub(
            source=PyAudioSource(device_index=device_index),
            rate=rate,
            channels=channels,
            frames_per_buffer=frames_per_buffer,
            logger=log,
        )