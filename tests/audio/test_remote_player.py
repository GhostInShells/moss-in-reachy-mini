"""RemotePlayer unit tests — dynamic remote/local fallback behavior."""

import struct
import time
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from ghoshell_moss.contracts.speech import AudioFormat
from ghoshell_moss.host.speech.capture.audio_transport import AudioTransport
from ghoshell_moss.host.speech.player.miniaudio_player import MiniAudioStreamPlayer

from framework.audio.remote_player import RemotePlayer, RemotePlayerConfig, RemotePlayerProvider


# ── helpers ───────────────────────────────────────────────────────────────────

class FakeCache:
    """In-memory cache for tests — trivially controls _remote_ready()."""

    def __init__(self, online: bool = False):
        self._data: dict[str, str] = {}
        if online:
            self._data["apps/bodies/reachy_mini/online"] = "1"

    def get(self, key: str) -> str | None:
        return self._data.get(key)

    def set(self, key: str, val: str) -> bool:
        self._data[key] = val
        return True

    def remove(self, key: str) -> None:
        self._data.pop(key, None)


def _make_player(*, online: bool = False, transport=None, cache=None, backend="auto"):
    """Create RemotePlayer with controlled dependencies."""
    if cache is None:
        cache = FakeCache(online=online)
    if transport is None:
        transport = MagicMock(spec=AudioTransport)
    return RemotePlayer(transport=transport, logger=MagicMock(), cache=cache, backend=backend)


def _make_chunk(size: int = 1600, rate: int = 16000) -> np.ndarray:
    """Generate a synthetic PCM S16LE chunk."""
    rng = np.random.default_rng(42)
    return (rng.random(size) * 2000 - 1000).astype(np.int16)


def _install_mock_local(player) -> MagicMock:
    """Install a mocked MiniAudioStreamPlayer and return it."""
    local = MagicMock(spec=MiniAudioStreamPlayer)
    local.start = AsyncMock()
    local.close = AsyncMock()
    local.clear = AsyncMock()
    local.wait_play_done = AsyncMock()
    local.is_closed.return_value = False
    local.is_playing.return_value = True
    local.add.return_value = time.time() + 1.0
    player._local = local
    return local


# ── remote ready ──────────────────────────────────────────────────────────────

class TestRemoteReady:
    """When ReachyMini is online, audio publishes to Zenoh transport."""

    def test_add_publishes_to_transport(self):
        transport = MagicMock(spec=AudioTransport)
        player = _make_player(online=True, transport=transport)
        chunk = _make_chunk(160)

        player.add(chunk, audio_type=AudioFormat.PCM_S16LE, rate=16000)

        transport.pub_pcm.assert_called_once()
        payload: bytes = transport.pub_pcm.call_args[0][0]
        rate, ch = struct.unpack(">IB", payload[:5])
        assert rate == 16000
        assert ch == 1
        assert payload[5:] == chunk.tobytes()

    def test_add_f32le_converts_to_s16le(self):
        transport = MagicMock(spec=AudioTransport)
        player = _make_player(online=True, transport=transport)
        chunk = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float32)

        player.add(chunk, audio_type=AudioFormat.PCM_F32LE, rate=16000)

        transport.pub_pcm.assert_called_once()
        payload = transport.pub_pcm.call_args[0][0]
        audio_data = np.frombuffer(payload[5:], dtype=np.int16)
        assert audio_data[0] == -32767
        assert audio_data[-1] == 32767

    def test_add_returns_estimated_end_time(self):
        player = _make_player(online=True)
        chunk = _make_chunk(1600, rate=16000)

        t0 = time.time()
        est = player.add(chunk, audio_type=AudioFormat.PCM_S16LE, rate=16000)
        assert t0 + 0.08 < est < t0 + 0.2

    @pytest.mark.asyncio
    async def test_clear_sends_zero_rate_header(self):
        transport = MagicMock(spec=AudioTransport)
        player = _make_player(online=True, transport=transport)

        await player.clear()

        transport.pub_pcm.assert_called_once_with(struct.pack(">IB", 0, 0))

    def test_is_playing_based_on_estimated_time(self):
        player = _make_player(online=True)
        assert player.is_playing() is False

        player.add(_make_chunk(16000 * 5, rate=16000), audio_type=AudioFormat.PCM_S16LE, rate=16000)
        assert player.is_playing() is True

    def test_on_play_callback_fires_on_add(self):
        player = _make_player(online=True)
        callback = MagicMock()
        player.on_play(callback)

        chunk = _make_chunk(160)
        player.add(chunk, audio_type=AudioFormat.PCM_S16LE, rate=16000)

        callback.assert_called_once()
        np.testing.assert_array_equal(callback.call_args[0][0], chunk)


# ── local fallback ────────────────────────────────────────────────────────────

class TestLocalFallback:
    """When ReachyMini is offline, audio delegates to MiniAudioStreamPlayer."""

    def test_add_creates_local_lazily(self):
        """_add_local creates MiniAudioStreamPlayer on first use."""
        player = _make_player(online=False)
        with patch.object(MiniAudioStreamPlayer, "_start_playback"):
            player.add(_make_chunk(160), audio_type=AudioFormat.PCM_S16LE, rate=16000)

        assert player._local is not None
        assert isinstance(player._local, MiniAudioStreamPlayer)

    def test_add_delegates_to_local(self):
        player = _make_player(online=False)
        local = _install_mock_local(player)

        chunk = _make_chunk(160)
        player.add(chunk, audio_type=AudioFormat.PCM_S16LE, rate=16000)

        local.add.assert_called_once()
        args, kwargs = local.add.call_args
        np.testing.assert_array_equal(args[0], chunk)
        assert kwargs["audio_type"] == AudioFormat.PCM_S16LE
        assert kwargs["rate"] == 16000

    def test_add_skips_when_local_closed(self):
        player = _make_player(online=False)
        local = _install_mock_local(player)
        local.is_closed.return_value = True

        est = player.add(_make_chunk(160), audio_type=AudioFormat.PCM_S16LE, rate=16000)

        local.add.assert_not_called()
        assert est == pytest.approx(time.time(), abs=0.1)

    @pytest.mark.asyncio
    async def test_clear_delegates_to_local(self):
        player = _make_player(online=False)
        local = _install_mock_local(player)

        await player.clear()

        local.clear.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_wait_play_done_delegates_to_local(self):
        player = _make_player(online=False)
        local = _install_mock_local(player)

        await player.wait_play_done(timeout=5.0)

        local.wait_play_done.assert_awaited_once_with(timeout=5.0)

    def test_is_playing_delegates_to_local(self):
        player = _make_player(online=False)
        local = _install_mock_local(player)
        local.is_playing.return_value = True

        assert player.is_playing() is True

    def test_is_playing_false_when_no_local(self):
        player = _make_player(online=False)
        assert player.is_playing() is False


# ── lifecycle ─────────────────────────────────────────────────────────────────

class TestLifecycle:
    """start / close / is_closed behavior."""

    @pytest.mark.asyncio
    async def test_close_sets_closed_flag(self):
        player = _make_player()
        assert player.is_closed() is False
        await player.close()
        assert player.is_closed() is True

    @pytest.mark.asyncio
    async def test_add_returns_now_when_closed(self):
        player = _make_player()
        await player.close()

        t0 = time.time()
        est = player.add(_make_chunk(1600), audio_type=AudioFormat.PCM_S16LE, rate=16000)
        assert est == pytest.approx(t0, abs=0.1)

    def test_add_returns_now_when_chunk_empty(self):
        player = _make_player()

        t0 = time.time()
        est = player.add(np.array([], dtype=np.int16), audio_type=AudioFormat.PCM_S16LE, rate=16000)
        assert est == pytest.approx(t0, abs=0.1)

    @pytest.mark.asyncio
    async def test_start_sets_started_flag(self):
        player = _make_player()
        assert player._started is False

        await player.start()

        assert player._started is True

    @pytest.mark.asyncio
    async def test_close_delegates_to_local(self):
        player = _make_player()
        local = _install_mock_local(player)

        await player.close()

        local.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_start_delegates_to_local(self):
        player = _make_player()
        local = _install_mock_local(player)

        await player.start()

        local.start.assert_awaited_once()


# ── callback forwarding ───────────────────────────────────────────────────────

class TestCallbackForwarding:
    """on_play / on_play_done forwarded to local player."""

    def test_on_play_forwards_to_existing_local(self):
        """Callback set after local exists is forwarded immediately."""
        player = _make_player(online=False)
        local = _install_mock_local(player)
        cb = MagicMock()

        player.on_play(cb)

        assert player._on_play_cb is cb
        local.on_play.assert_called_with(cb)

    def test_on_play_done_forwards_to_existing_local(self):
        """Callback set after local exists is forwarded immediately."""
        player = _make_player(online=False)
        local = _install_mock_local(player)
        cb = MagicMock()

        player.on_play_done(cb)

        assert player._on_play_done_cb is cb
        local.on_play_done.assert_called_with(cb)

    def test_callback_set_before_local_is_forwarded_on_creation(self):
        """Callbacks set BEFORE local exists are forwarded when local is created."""
        player = _make_player(online=False)
        cb_on_play = MagicMock()
        cb_on_play_done = MagicMock()
        player.on_play(cb_on_play)
        player.on_play_done(cb_on_play_done)

        # Trigger _ensure_local via add — uses patched constructor for safety
        with patch.object(MiniAudioStreamPlayer, "_start_playback"):
            player.add(_make_chunk(160), audio_type=AudioFormat.PCM_S16LE, rate=16000)

        # Verify callbacks were stored on RemotePlayer
        assert player._on_play_cb is cb_on_play
        assert player._on_play_done_cb is cb_on_play_done
        # Verify local received the callbacks (real methods, not mocks)
        # best-effort: check callbacks are appended to the local's lists
        assert cb_on_play in player._local._on_play_callbacks
        assert cb_on_play_done in player._local._on_play_done_callbacks


# ── no-cache edge case ────────────────────────────────────────────────────────

class TestNoCache:
    """When cache is None, always falls back to local."""

    def test_no_cache_falls_back_to_local(self):
        player = _make_player(cache=None)
        local = _install_mock_local(player)

        player.add(_make_chunk(160), audio_type=AudioFormat.PCM_S16LE, rate=16000)

        local.add.assert_called_once()

    @pytest.mark.asyncio
    async def test_no_cache_clear_local(self):
        player = _make_player(cache=None)
        local = _install_mock_local(player)

        await player.clear()

        local.clear.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_no_cache_wait_play_done_local(self):
        player = _make_player(cache=None)
        local = _install_mock_local(player)

        await player.wait_play_done()

        local.wait_play_done.assert_awaited_once()


# ── dynamic transition ────────────────────────────────────────────────────────

class TestDynamicTransition:
    """Online status can change between add() calls during a session."""

    def test_offline_to_online_switches_to_remote(self):
        cache = FakeCache(online=False)
        transport = MagicMock(spec=AudioTransport)
        player = _make_player(online=False, cache=cache, transport=transport)

        with patch.object(MiniAudioStreamPlayer, "_start_playback"):
            player.add(_make_chunk(160), audio_type=AudioFormat.PCM_S16LE, rate=16000)
        transport.pub_pcm.assert_not_called()
        assert player._local is not None

        cache.set("apps/bodies/reachy_mini/online", "1")

        player.add(_make_chunk(160), audio_type=AudioFormat.PCM_S16LE, rate=16000)
        transport.pub_pcm.assert_called_once()

    def test_online_to_offline_switches_to_local(self):
        cache = FakeCache(online=True)
        transport = MagicMock(spec=AudioTransport)
        player = _make_player(online=True, cache=cache, transport=transport)

        player.add(_make_chunk(160), audio_type=AudioFormat.PCM_S16LE, rate=16000)
        transport.pub_pcm.assert_called_once()

        cache.remove("apps/bodies/reachy_mini/online")
        transport.reset_mock()

        with patch.object(MiniAudioStreamPlayer, "_start_playback"):
            player.add(_make_chunk(160), audio_type=AudioFormat.PCM_S16LE, rate=16000)
        transport.pub_pcm.assert_not_called()

    @pytest.mark.asyncio
    async def test_clear_follows_current_state(self):
        cache = FakeCache(online=True)
        transport = MagicMock(spec=AudioTransport)
        player = _make_player(online=True, cache=cache, transport=transport)

        await player.clear()
        transport.pub_pcm.assert_called_once_with(struct.pack(">IB", 0, 0))

        cache.remove("apps/bodies/reachy_mini/online")
        transport.reset_mock()
        local = _install_mock_local(player)

        await player.clear()
        transport.pub_pcm.assert_not_called()
        local.clear.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_wait_play_done_follows_current_state(self):
        cache = FakeCache(online=False)
        player = _make_player(online=False, cache=cache)
        local = _install_mock_local(player)

        await player.wait_play_done()
        local.wait_play_done.assert_awaited_once()

        cache.set("apps/bodies/reachy_mini/online", "1")
        local.reset_mock()

        await player.wait_play_done()
        local.wait_play_done.assert_not_awaited()


# ── backend config ────────────────────────────────────────────────────────────

class TestBackendConfig:
    """backend parameter controls remote/local path independently of cache."""

    def test_backend_remote_forces_remote_even_when_offline(self):
        transport = MagicMock(spec=AudioTransport)
        player = _make_player(online=False, transport=transport, backend="remote")

        player.add(_make_chunk(160), audio_type=AudioFormat.PCM_S16LE, rate=16000)

        transport.pub_pcm.assert_called_once()

    def test_backend_miniaudio_forces_local_even_when_online(self):
        transport = MagicMock(spec=AudioTransport)
        player = _make_player(online=True, transport=transport, backend="miniaudio")

        with patch.object(MiniAudioStreamPlayer, "_start_playback"):
            player.add(_make_chunk(160), audio_type=AudioFormat.PCM_S16LE, rate=16000)

        transport.pub_pcm.assert_not_called()
        assert player._local is not None

    def test_backend_auto_uses_cache_when_online(self):
        transport = MagicMock(spec=AudioTransport)
        player = _make_player(online=True, transport=transport, backend="auto")

        player.add(_make_chunk(160), audio_type=AudioFormat.PCM_S16LE, rate=16000)

        transport.pub_pcm.assert_called_once()

    def test_backend_auto_uses_cache_when_offline(self):
        transport = MagicMock(spec=AudioTransport)
        player = _make_player(online=False, transport=transport, backend="auto")

        with patch.object(MiniAudioStreamPlayer, "_start_playback"):
            player.add(_make_chunk(160), audio_type=AudioFormat.PCM_S16LE, rate=16000)

        transport.pub_pcm.assert_not_called()

    def test_backend_remote_clear_sends_zero_rate_header(self):
        transport = MagicMock(spec=AudioTransport)
        player = _make_player(online=False, transport=transport, backend="remote")

        import asyncio
        asyncio.run(player.clear())

        transport.pub_pcm.assert_called_once_with(struct.pack(">IB", 0, 0))

    @pytest.mark.asyncio
    async def test_backend_miniaudio_clear_delegates_to_local(self):
        player = _make_player(online=True, backend="miniaudio")
        local = _install_mock_local(player)

        await player.clear()

        local.clear.assert_awaited_once()

    def test_backend_remote_no_cache_needed(self):
        """remote mode works without cache at all."""
        transport = MagicMock(spec=AudioTransport)
        player = _make_player(cache=None, transport=transport, backend="remote")

        player.add(_make_chunk(160), audio_type=AudioFormat.PCM_S16LE, rate=16000)

        transport.pub_pcm.assert_called_once()

    def test_backend_miniaudio_no_cache_needed(self):
        """miniaudio mode works without cache at all."""
        player = _make_player(cache=None, backend="miniaudio")

        with patch.object(MiniAudioStreamPlayer, "_start_playback"):
            player.add(_make_chunk(160), audio_type=AudioFormat.PCM_S16LE, rate=16000)

        assert player._local is not None


class TestRemotePlayerConfig:
    def test_conf_name(self):
        assert RemotePlayerConfig.conf_name() == "remote_player"

    def test_default_backend_is_auto(self):
        cfg = RemotePlayerConfig()
        assert cfg.backend == "auto"

    def test_backend_remote(self):
        cfg = RemotePlayerConfig(backend="remote")
        assert cfg.backend == "remote"

    def test_backend_miniaudio(self):
        cfg = RemotePlayerConfig(backend="miniaudio")
        assert cfg.backend == "miniaudio"


# ── Provider ──────────────────────────────────────────────────────────────────

class TestRemotePlayerProvider:
    def test_singleton_returns_true(self):
        assert RemotePlayerProvider().singleton() is True

    @pytest.mark.asyncio
    async def test_factory_returns_remote_player_with_cache(self):
        from ghoshell_container import IoCContainer
        from ghoshell_moss.contracts.cache import Cache
        from ghoshell_moss.contracts.configs import ConfigStore
        from ghoshell_moss.contracts.logger import LoggerItf
        from ghoshell_moss.core.blueprint.matrix import Matrix

        con = MagicMock(spec=IoCContainer)

        class FakeSession:
            cache = MagicMock(spec=Cache)

        matrix = MagicMock(spec=Matrix)
        matrix.session = FakeSession()
        logger = MagicMock(spec=LoggerItf)
        config_store = MagicMock(spec=ConfigStore)
        config_store.get_or_create.return_value = RemotePlayerConfig()

        def force_fetch(contract):
            if contract is Matrix:
                return matrix
            if contract is LoggerItf:
                return logger
            if contract is ConfigStore:
                return config_store
            raise KeyError(contract)

        con.force_fetch.side_effect = force_fetch

        player = RemotePlayerProvider().factory(con)

        assert isinstance(player, RemotePlayer)
        assert player._cache is matrix.session.cache
        assert player._transport is not None
        assert player._backend == "auto"
        config_store.get_or_create.assert_called_once()
