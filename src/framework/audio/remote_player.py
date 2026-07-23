"""RemotePlayer -- StreamAudioPlayer that publishes PCM to Matrix Zenoh stream.

Replaces local playback with Zenoh pub/sub: the reachy_mini app subscribes
to the same PCM stream and pushes to AudioMixer for hardware output.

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
from ghoshell_moss.contracts.speech import AudioFormat, StreamAudioPlayer
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.host.speech.capture.audio_transport import AudioTransport
from ghoshell_moss.host.speech.capture.matrix_audio_transport import MatrixAudioTransport


class RemotePlayer(StreamAudioPlayer):
    """Publishes TTS audio to Zenoh PCM stream instead of local playback."""

    audio_type = AudioFormat.PCM_S16LE
    channels = 1
    sample_rate = 16000

    def __init__(
        self,
        transport: AudioTransport,
        *,
        logger: LoggerItf | None = None,
    ):
        self._transport = transport
        self._logger = logger
        self._estimated_end_time = 0.0
        self._closed = False
        self._on_play_cb = None
        self._on_play_done_cb = None

    # -- StreamAudioPlayer interface --

    async def start(self) -> None:
        pass

    async def close(self) -> None:
        self._closed = True

    async def clear(self) -> None:
        self._transport.pub_pcm(struct.pack(">IB", 0, 0))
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
            self._estimated_end_time = now + duration
        else:
            self._estimated_end_time += duration
        return self._estimated_end_time

    async def wait_play_done(self, timeout: float | None = None) -> None:
        remaining = self._estimated_end_time - time.time()
        if remaining > 0:
            await asyncio.sleep(remaining + 0.1)

    def is_playing(self) -> bool:
        return time.time() < self._estimated_end_time

    def is_closed(self) -> bool:
        return self._closed

    def on_play(self, callback) -> None:
        self._on_play_cb = callback

    def on_play_done(self, callback) -> None:
        self._on_play_done_cb = callback


class RemotePlayerProvider(Provider[StreamAudioPlayer]):
    """IoC Provider: RemotePlayer 替代 MiniAudioStreamPlayer。

    PatchedTTSSpeechProvider 从容器取 StreamAudioPlayer，拿到 RemotePlayer，
    TTS 合成后不再本地播放，而是通过 Zenoh "audio/pcm" 流发送到 reachy_mini app。
    """

    def singleton(self) -> bool:
        return True

    def factory(self, con) -> StreamAudioPlayer:
        matrix = con.force_fetch(Matrix)
        logger = con.force_fetch(LoggerItf)
        transport = MatrixAudioTransport(matrix=matrix)
        return RemotePlayer(transport=transport, logger=logger)
