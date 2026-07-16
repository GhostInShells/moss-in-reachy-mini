"""InterruptSafeTTSSpeech: clear() 必须传导到 tts.clear()(wheel 队头阻塞修复)."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from framework.audio import InterruptSafeTTSSpeech


def _make_speech() -> tuple[InterruptSafeTTSSpeech, MagicMock]:
    tts = MagicMock()
    tts.start = AsyncMock()
    tts.clear = AsyncMock()
    player = MagicMock()
    player.start = AsyncMock()
    speech = InterruptSafeTTSSpeech(player=player, tts=tts)
    return speech, tts


@pytest.mark.asyncio
async def test_clear_propagates_to_tts():
    speech, tts = _make_speech()
    await speech.start()
    await speech.clear()
    tts.clear.assert_awaited_once()


@pytest.mark.asyncio
async def test_clear_before_start_is_noop():
    speech, tts = _make_speech()
    assert await speech.clear() == []
    tts.clear.assert_not_awaited()


@pytest.mark.asyncio
async def test_clear_returns_outputted_like_base():
    speech, tts = _make_speech()
    await speech.start()
    speech._outputted.extend(["你好", "世界"])
    assert await speech.clear() == ["你好", "世界"]
    assert speech.outputted() == []
