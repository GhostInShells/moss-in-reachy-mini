"""RemoteSpeech + RemoteSpeechStream unit tests.

All external dependencies (ZenohProxyChannel, ChannelRuntime, IoCContainer, Matrix)
are mocked — no real Matrix/Zenoh connection needed.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from framework.audio.remote_speech import (
    RemoteSpeech,
    RemoteSpeechProvider,
    RemoteSpeechStream,
    _NullPlayer,
    _NullTTS,
    _NullTTSBatch,
)
from ghoshell_moss.contracts.speech import Speech


# ── _NullTTS / _NullTTSBatch / _NullPlayer ────────────────────────────────────

class TestNullTTS:
    def test_get_info_returns_default(self):
        tts = _NullTTS()
        info = tts.get_info()
        assert info.sample_rate == 16000

    def test_new_batch_returns_null_batch(self):
        tts = _NullTTS()
        batch = tts.new_batch(batch_id="x")
        assert isinstance(batch, _NullTTSBatch)
        assert batch.batch_id() == "x"

    def test_new_batch_generates_id_when_empty(self):
        tts = _NullTTS()
        batch = tts.new_batch()
        assert len(batch.batch_id()) > 0

    def test_tone_roundtrip(self):
        tts = _NullTTS()
        tts.use_tone("gentle")
        assert tts.current_tone() == "gentle"

    def test_voice_roundtrip(self):
        tts = _NullTTS()
        tts.set_voice({"pitch": 1.0})
        assert tts.get_voice() == {"pitch": 1.0}

    @pytest.mark.asyncio
    async def test_start_clear_close_are_noops(self):
        tts = _NullTTS()
        await tts.start()
        await tts.clear()
        await tts.close()


class TestNullTTSBatch:
    @pytest.mark.asyncio
    async def test_lifecycle_is_noop(self):
        batch = _NullTTSBatch("b1")
        batch.feed("hello")
        batch.commit()
        await batch.start()
        await batch.close()
        await batch.wait_done()

    def test_state_defaults(self):
        batch = _NullTTSBatch("b1")
        assert batch.is_committed() is False
        assert batch.is_closed() is False
        assert batch.is_started() is False

    @pytest.mark.asyncio
    async def test_items_is_empty(self):
        batch = _NullTTSBatch("b1")
        items = []
        async for item in batch.items():
            items.append(item)
        assert items == []


class TestNullPlayer:
    @pytest.mark.asyncio
    async def test_lifecycle_is_noop(self):
        player = _NullPlayer()
        await player.start()
        await player.clear()
        await player.close()

    def test_state_defaults(self):
        player = _NullPlayer()
        assert player.is_playing() is False
        assert player.is_closed() is False

    def test_add_returns_zero(self):
        player = _NullPlayer()
        import numpy as np
        from ghoshell_moss.contracts.speech import AudioFormat
        result = player.add(np.zeros(160), audio_type=AudioFormat.PCM_S16LE, rate=16000)
        assert result == 0.0

    @pytest.mark.asyncio
    async def test_wait_play_done_is_noop(self):
        player = _NullPlayer()
        await player.wait_play_done()

    def test_callbacks_are_noops(self):
        player = _NullPlayer()
        called = False
        player.on_play(lambda x: None)
        player.on_play_done(lambda: None)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_runtime(say_command=None):
    """Build a mock ChannelRuntime with a configurable ``say`` command."""
    runtime = MagicMock()
    if say_command is None:
        say_command = AsyncMock()
    runtime.get_own_command.return_value = say_command
    return runtime


def _make_proxy():
    """Build a mock ZenohProxyChannel whose bootstrap() returns a fake runtime."""
    runtime = _make_runtime()
    runtime.wait_connected = AsyncMock()

    proxy = MagicMock()
    proxy.name.return_value = "speech"

    # proxy.bootstrap(container) returns an async context manager
    mock_ctx = MagicMock()
    mock_ctx.__aenter__ = AsyncMock(return_value=runtime)
    mock_ctx.__aexit__ = AsyncMock(return_value=None)
    proxy.bootstrap.return_value = mock_ctx

    return proxy, runtime


# ── RemoteSpeechStream ────────────────────────────────────────────────────────

class TestRemoteSpeechStream:
    """Tests for the stream that bridges local buffering → remote RPC."""

    def _make(self, say_command=None):
        runtime = _make_runtime(say_command=say_command)
        stream = RemoteSpeechStream(id="test-id", runtime=runtime, logger=MagicMock())
        return stream, runtime

    # ── buffer / commit ──────────────────────────────────────────────────

    def test_buffer_collects_text(self):
        stream, _ = self._make()
        stream.feed("hello")
        stream.feed(" world")
        assert stream.buffered() == "hello world"

    def test_feed_after_commit_is_ignored(self):
        stream, _ = self._make()
        stream.feed("hello", complete=True)  # feeds + commits
        stream.feed(" world")  # should be ignored
        assert stream.buffered() == "hello"

    # ── RPC trigger: start_play after commit (say path) ──────────────────

    @pytest.mark.asyncio
    async def test_start_play_triggers_rpc_when_already_committed(self):
        say_cmd = AsyncMock()
        stream, runtime = self._make(say_command=say_cmd)

        stream.feed("hello", complete=True)  # commits
        await stream.start_play()  # triggers RPC

        # Let the RPC task run
        await asyncio.sleep(0)
        say_cmd.assert_awaited_once_with(chunks__="hello")

    # ── RPC trigger: commit after start_play (speak path) ────────────────

    @pytest.mark.asyncio
    async def test_commit_triggers_rpc_when_already_playing(self):
        say_cmd = AsyncMock()
        stream, runtime = self._make(say_command=say_cmd)

        await stream.start_play()  # playing = True, not yet committed
        say_cmd.assert_not_awaited()  # RPC not fired yet

        stream.feed("hello")
        stream.commit()  # now triggers RPC

        await asyncio.sleep(0)
        say_cmd.assert_awaited_once_with(chunks__="hello")

    # ── wait_played ──────────────────────────────────────────────────────

    @pytest.mark.asyncio
    async def test_wait_played_resolves_after_rpc_completes(self):
        say_cmd = AsyncMock()

        async def slow_say(chunks__):
            await asyncio.sleep(0.01)

        say_cmd.side_effect = slow_say
        stream, _ = self._make(say_command=say_cmd)

        stream.feed("hello", complete=True)
        await stream.start_play()
        await stream.wait_played()

        say_cmd.assert_awaited_once()

    # ── close ────────────────────────────────────────────────────────────

    @pytest.mark.asyncio
    async def test_close_cancels_pending_rpc(self):
        say_cmd = AsyncMock()

        async def slow_say(chunks__):
            await asyncio.sleep(10)

        say_cmd.side_effect = slow_say
        stream, _ = self._make(say_command=say_cmd)

        stream.feed("hello", complete=True)
        await stream.start_play()
        # RPC task is now sleeping for 10s
        await asyncio.sleep(0)

        await stream.close()
        assert stream.is_closed()

    @pytest.mark.asyncio
    async def test_wait_played_unblocks_on_close(self):
        stream, _ = self._make()

        # Close without any RPC — wait_played should still unblock
        await stream.close()
        await stream.wait_played()  # should not hang

    @pytest.mark.asyncio
    async def test_close_is_idempotent(self):
        stream, _ = self._make()
        await stream.close()
        await stream.close()  # second close should not error
        assert stream.is_closed()

    # ── start_synthesis ──────────────────────────────────────────────────

    @pytest.mark.asyncio
    async def test_start_synthesis_is_noop(self):
        stream, _ = self._make()
        await stream.start_synthesis()  # should not raise

    # ── fail ─────────────────────────────────────────────────────────────

    @pytest.mark.asyncio
    async def test_fail_closes_stream(self):
        stream, _ = self._make()
        assert not stream.is_closed()
        await stream.fail(RuntimeError("boom"))
        assert stream.is_closed()

    @pytest.mark.asyncio
    async def test_fail_cancelled_error_does_not_log(self):
        logger = MagicMock()
        runtime = _make_runtime()
        stream = RemoteSpeechStream(id="test-id", runtime=runtime, logger=logger)
        await stream.fail(asyncio.CancelledError())
        logger.exception.assert_not_called()

    # ── idempotent start_play ────────────────────────────────────────────

    @pytest.mark.asyncio
    async def test_start_play_is_idempotent(self):
        say_cmd = AsyncMock()
        stream, _ = self._make(say_command=say_cmd)

        stream.feed("hello", complete=True)
        await stream.start_play()
        await stream.start_play()  # second call should be no-op

        await asyncio.sleep(0)
        say_cmd.assert_awaited_once()  # RPC fired only once


# ── RemoteSpeech ──────────────────────────────────────────────────────────────

class TestRemoteSpeech:
    """Tests for the host-side speech proxy."""

    def _make(self):
        proxy, runtime = _make_proxy()
        container = MagicMock()
        speech = RemoteSpeech(proxy=proxy, container=container)
        return speech, proxy, runtime

    def test_is_running_false_before_start(self):
        speech, _, _ = self._make()
        assert speech.is_running() is False

    @pytest.mark.asyncio
    async def test_is_running_true_after_start(self):
        speech, proxy, _ = self._make()
        await speech.start()
        assert speech.is_running() is True

    @pytest.mark.asyncio
    async def test_is_running_false_after_close(self):
        speech, proxy, _ = self._make()
        await speech.start()
        await speech.close()
        assert speech.is_running() is False

    @pytest.mark.asyncio
    async def test_start_bootstraps_proxy(self):
        speech, proxy, _ = self._make()
        await speech.start()
        proxy.bootstrap.assert_called_once()
        # The context manager was entered
        proxy.bootstrap.return_value.__aenter__.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_close_exits_proxy_context(self):
        speech, proxy, _ = self._make()
        await speech.start()
        await speech.close()
        proxy.bootstrap.return_value.__aexit__.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_close_is_idempotent(self):
        speech, proxy, _ = self._make()
        await speech.start()
        await speech.close()
        await speech.close()  # second close should not re-exit proxy

    def test_tts_returns_null_tts(self):
        speech, _, _ = self._make()
        tts = speech.tts()
        assert isinstance(tts, _NullTTS)

    def test_player_returns_null_player(self):
        speech, _, _ = self._make()
        player = speech.player()
        assert isinstance(player, _NullPlayer)

    @pytest.mark.asyncio
    async def test_clear_before_start_returns_empty(self):
        speech, _, _ = self._make()
        result = await speech.clear()
        assert result == []

    @pytest.mark.asyncio
    async def test_clear_after_start_returns_empty_when_no_output(self):
        speech, _, _ = self._make()
        await speech.start()
        result = await speech.clear()
        assert result == []

    def test_new_stream_returns_remote_stream(self):
        speech, _, _ = self._make()
        stream = speech.new_stream()
        assert isinstance(stream, RemoteSpeechStream)

    def test_new_stream_accepts_batch_id(self):
        speech, _, _ = self._make()
        stream = speech.new_stream(batch_id="my-batch")
        assert stream.id == "my-batch"

    def test_new_tts_stream_delegates_to_new_stream(self):
        speech, _, _ = self._make()
        batch = _NullTTSBatch("batch-1")
        stream = speech.new_tts_stream(batch)
        assert isinstance(stream, RemoteSpeechStream)
        assert stream.id == "batch-1"

    @pytest.mark.asyncio
    async def test_wait_closed_resolves_after_close(self):
        speech, _, _ = self._make()
        await speech.start()
        await speech.close()
        await speech.wait_closed()  # should not hang

    @pytest.mark.asyncio
    async def test_start_idempotent(self):
        speech, proxy, _ = self._make()
        await speech.start()
        first_runtime = speech._runtime
        await speech.start()  # second start should not re-bootstrap
        assert speech._runtime is first_runtime


# ── RemoteSpeechProvider ──────────────────────────────────────────────────────

class TestRemoteSpeechProvider:
    def test_singleton_returns_true(self):
        provider = RemoteSpeechProvider()
        assert provider.singleton() is True

    def test_factory_returns_remote_speech(self):
        from ghoshell_container import IoCContainer
        from ghoshell_moss.core.blueprint.matrix import Matrix
        from ghoshell_common.contracts import LoggerItf

        container = MagicMock(spec=IoCContainer)
        matrix = MagicMock(spec=Matrix)
        logger = MagicMock(spec=LoggerItf)
        proxy = MagicMock()
        matrix.channel_proxy.return_value = proxy

        def force_fetch(contract):
            if contract is Matrix:
                return matrix
            if contract is LoggerItf:
                return logger
            raise KeyError(contract)

        container.force_fetch.side_effect = force_fetch

        provider = RemoteSpeechProvider()
        speech = provider.factory(container)

        assert isinstance(speech, RemoteSpeech)
        matrix.channel_proxy.assert_called_once_with(
            "apps/bodies/reachy_mini",
            name="speech",
            only_allowed_in_host_cell=False,
        )
