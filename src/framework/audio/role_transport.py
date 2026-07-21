"""SourceAudioTransport — source_name 后缀的 PCM 流 / 采集锁，叠在 MatrixAudioTransport 之上。

每个音频源（mac / reachy_mini / ...）通过 source_name 区分，各自发布到独立的
PCM 总线（audio/pcm/{source_name}）并持有独立的采集进程锁。

deliberate-speech-model: channel=primary/ambient 的 role 设计已退役，
source_name 只声明物理来源，不承载意图/优先级语义。

  - source_name="mac"        → stream "audio/pcm/mac",        lock "audio_capture_mac"
  - source_name="reachy_mini" → stream "audio/pcm/reachy_mini", lock "audio_capture_reachy_mini"

生产者（audio_capture）与消费者（listener）必须用同一个 source_name 才对得上流。
"""
import logging
from typing import Callable

from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.session import Sample, StreamSubscriber
from ghoshell_moss.host.speech.capture.matrix_audio_transport import MatrixAudioTransport

__all__ = ["SourceAudioTransport"]


class SourceAudioTransport(MatrixAudioTransport):
    """MatrixAudioTransport with source_name-suffixed PCM stream key and capture lock."""

    def __init__(self, *, matrix: Matrix, source_name: str) -> None:
        super().__init__(matrix=matrix)
        if not source_name or not source_name.strip():
            raise ValueError("source_name must be a non-empty string")
        self.source_name = source_name.strip()
        self._stream_key = f"audio/pcm/{self.source_name}"
        self._lock_key = f"audio_capture_{self.source_name}"

    # -- PCM stream (source_name-suffixed key) --

    def pub_pcm(self, chunk: bytes) -> None:
        self._matrix.session.pub_stream_delta(self._stream_key, chunk)

    def sub_pcm_callback(self, on_chunk: Callable[[bytes], None]) -> Callable[[], None]:
        def _adapt(sample: Sample) -> None:
            on_chunk(sample.payload)

        return self._matrix.session.sub_stream(self._stream_key, _adapt)

    def sub_pcm_stream(self, maxsize: int) -> StreamSubscriber:
        return self._matrix.session.get_stream(self._stream_key, maxsize=maxsize)

    # -- process lock (source_name-suffixed key) --

    def acquire_lock(self) -> bool:
        self._locker = self._matrix.workspace.lock(self._lock_key)
        return self._locker.acquire(timeout=0)

    # -- logger --

    @property
    def logger(self) -> logging.Logger:
        name = f"moss.audio_capture.{self.source_name}"
        return self._matrix.logger or logging.getLogger(name)
