"""RemotePlayer -- StreamAudioPlayer that publishes PCM to Matrix Zenoh stream,
with local miniaudio fallback when ReachyMini app is offline.

When reachy_mini is running, audio publishes to Zenoh "audio/pcm" stream;
when it's offline (cache key absent), falls back to MiniAudioStreamPlayer for
local playback. The readiness check happens on every add()/clear(), so it
transitions seamlessly as the app starts or stops during a session.

Wire format per chunk:
  [4 bytes rate (uint32 BE)] [1 byte channels (uint8)] [PCM int16 LE ...]
Clear signal: rate=0 header, no payload.
"""

import asyncio
import struct
import time

import numpy as np
from ghoshell_container import Provider
from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.contracts.cache import Cache
from ghoshell_moss.contracts.speech import AudioFormat, StreamAudioPlayer
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.host.speech.capture.audio_transport import AudioTransport
from ghoshell_moss.host.speech.capture.matrix_audio_transport import MatrixAudioTransport
from ghoshell_moss.host.speech.player.miniaudio_player import MiniAudioStreamPlayer


class RemotePlayer(StreamAudioPlayer):
    """Publishes TTS audio to Zenoh PCM stream, falling back to local miniaudio.

    Checks ReachyMini online heartbeat on each add() — when the app is
    running, audio goes to Zenoh; when offline, it delegates to an internal
    MiniAudioStreamPlayer for local playback.
    """

    audio_type = AudioFormat.PCM_S16LE
    channels = 1
    sample_rate = 16000

    _ONLINE_KEY = "apps/bodies/reachy_mini/online"

    def __init__(
        self,
        transport: AudioTransport,
        *,
        logger: LoggerItf | None = None,
        cache: Cache | None = None,
    ):
        self._transport = transport
        self._logger = logger
        self._cache = cache
        self._estimated_end_time = 0.0
        self._started = False
        self._closed = False
        self._on_play_cb = None
        self._on_play_done_cb = None
        self._local: MiniAudioStreamPlayer | None = None

    # -- helpers --

    def _remote_ready(self) -> bool:
        return self._cache is not None and self._cache.get(self._ONLINE_KEY) is not None

    def _ensure_local(self) -> MiniAudioStreamPlayer:
        if self._local is None:
            self._local = MiniAudioStreamPlayer(
                sample_rate=44100,
                channels=1,
                logger=self._logger,
                safety_delay=0.5,
                transport=self._transport,
            )
            if self._on_play_cb is not None:
                self._local.on_play(self._on_play_cb)
            if self._on_play_done_cb is not None:
                self._local.on_play_done(self._on_play_done_cb)
            if self._started:
                asyncio.ensure_future(self._local.start())
        return self._local

    # -- StreamAudioPlayer interface --

    async def start(self) -> None:
        self._started = True
        if self._local is not None:
            await self._local.start()

    async def close(self) -> None:
        self._closed = True
        if self._local is not None:
            await self._local.close()

    async def clear(self) -> None:
        if self._remote_ready():
            self._transport.pub_pcm(struct.pack(">IB", 0, 0))
        elif self._local is not None:
            await self._local.clear()
        self._estimated_end_time = time.time()

    def add(
        self,
        chunk: np.ndarray,
        *,
        audio_type: AudioFormat | str,
        rate: int,
        channels: int = 1,
    ) -> float:
        if self._closed:
            return time.time()
        if chunk.size == 0:
            return time.time()

        if self._remote_ready():
            est = self._add_remote(chunk, audio_type=audio_type, rate=rate, channels=channels)
        else:
            est = self._add_local(chunk, audio_type=audio_type, rate=rate, channels=channels)
        self._estimated_end_time = est
        return est

    def _add_remote(self, chunk, *, audio_type, rate, channels) -> float:
        if isinstance(audio_type, str):
            audio_type = AudioFormat(audio_type)
        if audio_type == AudioFormat.PCM_F32LE:
            audio_data = np.clip(chunk, -1.0, 1.0)
            audio_data = (audio_data * 32767).astype(np.int16)
        else:
            audio_data = chunk.astype(np.int16)

        if self._on_play_cb is not None:
            self._on_play_cb(chunk)

        header = struct.pack(">IB", int(rate), int(channels))
        self._transport.pub_pcm(header + audio_data.tobytes())

        duration = audio_data.shape[0] / rate
        now = time.time()
        if now > self._estimated_end_time:
            return now + duration
        return self._estimated_end_time + duration

    def _add_local(self, chunk, *, audio_type, rate, channels) -> float:
        local = self._ensure_local()
        if local.is_closed():
            return time.time()
        return local.add(chunk, audio_type=audio_type, rate=rate, channels=channels)

    async def wait_play_done(self, timeout: float | None = None) -> None:
        if self._remote_ready():
            remaining = self._estimated_end_time - time.time()
            if remaining > 0:
                await asyncio.sleep(remaining + 0.1)
        elif self._local is not None:
            await self._local.wait_play_done(timeout=timeout)

    def is_playing(self) -> bool:
        if self._remote_ready():
            return time.time() < self._estimated_end_time
        if self._local is not None:
            return self._local.is_playing()
        return False

    def is_closed(self) -> bool:
        return self._closed

    def on_play(self, callback) -> None:
        self._on_play_cb = callback
        if self._local is not None:
            self._local.on_play(callback)

    def on_play_done(self, callback) -> None:
        self._on_play_done_cb = callback
        if self._local is not None:
            self._local.on_play_done(callback)


class RemotePlayerProvider(Provider[StreamAudioPlayer]):
    """IoC Provider: reachy_mini 在线 → RemotePlayer(Zenoh)；不在线 → 内部回退 MiniAudioStreamPlayer。

    RemotePlayer 内部持有一个 MiniAudioStreamPlayer，每次 add() 时动态检查
    apps/bodies/reachy_mini/online cache key 决定走 Zenoh 还是本地播放。
    ReachyMini app 启动稍慢不是问题——在线状态变化时自动切换。
    """

    def singleton(self) -> bool:
        return True

    def factory(self, con) -> StreamAudioPlayer:
        matrix = con.force_fetch(Matrix)
        logger = con.force_fetch(LoggerItf)
        transport = MatrixAudioTransport(matrix=matrix)
        cache: Cache = matrix.session.cache
        return RemotePlayer(transport=transport, logger=logger, cache=cache)
