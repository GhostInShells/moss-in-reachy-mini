"""RoleAudioTransport — role 后缀的 PCM 流 / 采集锁，叠在 MatrixAudioTransport 之上。

T2 双通道（primary=私有麦近场 / ambient=开放麦环境）需要两条互不干扰的 PCM
总线，但 wheel 里的 MatrixAudioTransport 把 stream key ("audio/pcm") 和采集
进程锁 key ("audio_capture") 写死为模块常量——同一 session scope 下起两个
采集实例会串流、抢锁。在 app 层子类化解决，不改 ghoshell_moss 核心。

role 为空时与基类行为完全一致（单实例部署零影响）：
  - role=""        → stream "audio/pcm",         lock "audio_capture"
  - role="primary" → stream "audio/pcm/primary", lock "audio_capture_primary"
  - role="ambient" → stream "audio/pcm/ambient", lock "audio_capture_ambient"

生产者（audio_capture）与消费者（listener）必须用同一个 role 才对得上流。
"""
import logging
from typing import Callable

from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.session import Sample, StreamSubscriber
from ghoshell_moss.host.speech.capture.matrix_audio_transport import MatrixAudioTransport

__all__ = ["AUDIO_ROLES", "RoleAudioTransport"]

# "" = 传统单实例（不加后缀）。T2 契约①：primary 响应, ambient 只进感知。
AUDIO_ROLES = ("", "primary", "ambient")


class RoleAudioTransport(MatrixAudioTransport):
    """MatrixAudioTransport with role-suffixed PCM stream key and capture lock."""

    def __init__(self, *, matrix: Matrix, role: str = ""):
        super().__init__(matrix=matrix)
        role = (role or "").strip().lower()
        if role not in AUDIO_ROLES:
            raise ValueError(f"unknown audio role {role!r}, expected one of {AUDIO_ROLES}")
        self.role = role
        self._stream_key = f"audio/pcm/{role}" if role else "audio/pcm"
        self._lock_key = f"audio_capture_{role}" if role else "audio_capture"

    # -- PCM stream (role-suffixed key) --

    def pub_pcm(self, chunk: bytes) -> None:
        self._matrix.session.pub_stream_delta(self._stream_key, chunk)

    def sub_pcm_callback(self, on_chunk: Callable[[bytes], None]) -> Callable[[], None]:
        def _adapt(sample: Sample) -> None:
            on_chunk(sample.payload)

        return self._matrix.session.sub_stream(self._stream_key, _adapt)

    def sub_pcm_stream(self, maxsize: int) -> StreamSubscriber:
        return self._matrix.session.get_stream(self._stream_key, maxsize=maxsize)

    # -- process lock (role-suffixed key) --

    def acquire_lock(self) -> bool:
        self._locker = self._matrix.workspace.lock(self._lock_key)
        return self._locker.acquire(timeout=0)

    # -- logger --

    @property
    def logger(self) -> logging.Logger:
        name = f"moss.audio_capture.{self.role}" if self.role else "moss.audio_capture"
        return self._matrix.logger or logging.getLogger(name)
