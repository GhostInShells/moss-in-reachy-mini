"""RemotePlayer -- StreamAudioPlayer that publishes PCM to Matrix Zenoh stream,
with local miniaudio fallback when ReachyMini app is offline.

When reachy_mini is running, audio publishes to Zenoh "audio/pcm" stream;
when it's offline (cache key absent), falls back to MiniAudioStreamPlayer for
local playback. The readiness check happens on every add()/clear(), so it
transitions seamlessly as the app starts or stops during a session.

Wire format per chunk:
  [4 bytes rate (uint32 BE)] [1 byte channels (uint8)] [PCM int16 LE ...]
Clear signal: rate=0 header, no payload.

RemotePlayer is also the single publisher of the host-side speaker state
(AudioRuntimeTopic, device_name="speaker") — for BOTH paths. In remote mode
the robot mixer never sees player callbacks (PCM goes straight to its mixer),
and in local mode the wheel MiniAudioStreamPlayer's own debounce is too short
for streaming TTS generation pauses. So state is driven here, off add() edges
with a last-add-time idle timer, not off playback callbacks.
"""

import asyncio
import struct
import threading
import time
from typing import Literal

import numpy as np
from ghoshell_container import IoCContainer, Provider
from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.contracts.cache import Cache
from ghoshell_moss.contracts.configs import ConfigStore, ConfigType
from ghoshell_moss.contracts.speech import AudioFormat, StreamAudioPlayer
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.host.speech.capture.audio_transport import AudioTransport
from ghoshell_moss.host.speech.capture.matrix_audio_transport import MatrixAudioTransport
from ghoshell_moss.host.speech.player.miniaudio_player import MiniAudioStreamPlayer
from ghoshell_moss.topics.audio import AudioRuntimeTopic
from pydantic import Field


class RemotePlayerConfig(ConfigType):
    """RemotePlayer 播放后端选择。

    配置存储在 workspace/configs/remote_player.yml，可通过 matrix.configs 修改。
    """

    backend: Literal["auto", "remote", "miniaudio"] = Field(
        default="auto",
        description="播放后端: auto(在线→remote, 离线→miniaudio) / remote(强制 Zenoh) / miniaudio(强制本地)。",
    )

    @classmethod
    def conf_name(cls) -> str:
        return "remote_player"


class RemotePlayer(StreamAudioPlayer):
    """Publishes TTS audio to Zenoh PCM stream, falling back to local miniaudio.

    Checks ReachyMini online heartbeat on each add() — when the app is
    running, audio goes to Zenoh; when offline, it delegates to an internal
    MiniAudioStreamPlayer for local playback.

    Backend selection is controlled by RemotePlayerConfig.backend:
    - "auto": auto-detect via cache key (default)
    - "remote": force Zenoh, skip cache check
    - "miniaudio": force local playback, skip cache check
    """

    audio_type = AudioFormat.PCM_S16LE
    channels = 1
    sample_rate = 16000

    _ONLINE_KEY = "apps/bodies/reachy_mini/online"

    # 距最后一次 add() 至少空闲这么久，才认定说话结束发 running=False。
    # 覆盖流式 TTS 的生成停顿/句间空隙——它们通常远短于此值。
    _MIN_IDLE = 2.5

    def __init__(
        self,
        transport: AudioTransport,
        *,
        logger: LoggerItf | None = None,
        cache: Cache | None = None,
        backend: Literal["auto", "remote", "miniaudio"] = "auto",
    ):
        self._transport = transport
        self._logger = logger
        self._cache = cache
        self._backend = backend
        self._estimated_end_time = 0.0
        self._started = False
        self._closed = False
        self._on_play_cb = None
        self._on_play_done_cb = None
        self._local: MiniAudioStreamPlayer | None = None
        # speaker topic 状态机 — add() 边沿驱动，见模块 docstring
        self._speaker_lock = threading.Lock()
        self._speaker_running = False
        self._last_add_at = 0.0
        self._idle_timer: threading.Timer | None = None

    # -- speaker topic (AudioRuntimeTopic, device_name="speaker") --

    def _publish_speaker(self, running: bool) -> None:
        if self._logger is not None:
            self._logger.info("RemotePlayer speaker topic: running=%s", running)
        self._transport.pub_topic(AudioRuntimeTopic(
            running=running,
            device_name="speaker",
            device_explain="TTS speech output",
        ))

    def _on_audio_added(self) -> None:
        """add() 上升沿发 running=True，并（重）调度空闲检查定时器。"""
        with self._speaker_lock:
            self._last_add_at = time.time()
            rising = not self._speaker_running
            if rising:
                self._speaker_running = True
            self._schedule_idle_check_locked()
        if rising:
            self._publish_speaker(True)

    def _schedule_idle_check_locked(self) -> None:
        """调用方须持有 _speaker_lock。

        定时器到期时机 = max(距离满足 _MIN_IDLE 还差的时间, 预估剩余播放时长 + 0.5)。
        到期后重查空闲时间——若期间又有 add()，重新调度而不是误发 False。
        """
        if self._idle_timer is not None:
            self._idle_timer.cancel()
        now = time.time()
        idle_deficit = self._MIN_IDLE - (now - self._last_add_at)
        remaining_playback = self._estimated_end_time - now
        delay = max(idle_deficit, remaining_playback + 0.5, 0.05)
        self._idle_timer = threading.Timer(delay, self._idle_check)
        self._idle_timer.daemon = True
        self._idle_timer.start()

    def _idle_check(self) -> None:
        with self._speaker_lock:
            if not self._speaker_running:
                return
            idle_for = time.time() - self._last_add_at
            remaining_playback = self._estimated_end_time - time.time()
            if idle_for < self._MIN_IDLE or remaining_playback > 0:
                self._schedule_idle_check_locked()
                return
            self._speaker_running = False
        self._publish_speaker(False)

    def _speaker_shutdown(self) -> None:
        """进程收尾：取消定时器，若还在 running 立即发 False。"""
        with self._speaker_lock:
            if self._idle_timer is not None:
                self._idle_timer.cancel()
                self._idle_timer = None
            was_running = self._speaker_running
            self._speaker_running = False
        if was_running:
            self._publish_speaker(False)

    # -- helpers --

    def _remote_ready(self) -> bool:
        if self._backend == "remote":
            return True
        if self._backend == "miniaudio":
            return False
        return self._cache is not None and self._cache.get(self._ONLINE_KEY) is not None

    def _ensure_local(self) -> MiniAudioStreamPlayer:
        if self._local is None:
            # 不传 transport：speaker topic 由 RemotePlayer 统一发布，
            # 避免 wheel 内短防抖的重复发布与本实现打架。
            self._local = MiniAudioStreamPlayer(
                sample_rate=44100,
                channels=1,
                logger=self._logger,
                safety_delay=0.5,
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
        self._speaker_shutdown()
        if self._local is not None:
            await self._local.close()

    async def clear(self) -> None:
        # 注意：clear() 不发 running=False。BaseTTSSpeech._play_loop 在每个
        # TTS batch 首尾都会 clear()，此处发 False 会在 batch 边界闪断。
        # 打断场景由 _eval_mood 的 deliberate listening 优先级覆盖，
        # 最终回落交给空闲定时器（最多晚 _MIN_IDLE 秒）。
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
        self._on_audio_added()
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

    def factory(self, con: IoCContainer) -> StreamAudioPlayer:
        matrix = con.force_fetch(Matrix)
        logger = con.force_fetch(LoggerItf)
        store = con.force_fetch(ConfigStore)
        conf = store.get_or_create(RemotePlayerConfig())
        transport = MatrixAudioTransport(matrix=matrix)
        cache: Cache = matrix.session.cache
        return RemotePlayer(transport=transport, logger=logger, cache=cache, backend=conf.backend)
