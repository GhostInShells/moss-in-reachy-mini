"""Offline protocol tests for FunASRWebSocket against a scripted mock server.

The mock mimics ``serve_realtime_ws.py`` behaviour: START handshake,
one decode reply per received audio chunk (scripted), STOP → final decode +
stopped event. This is the delivery boundary for the funasr-streaming-listener
workstream; real-server integration is a separate step.

Run: uv run pytest tests/test_funasr_engine.py -v
"""
import asyncio
import json

import numpy as np
import pytest
import websockets

from framework.hearing.recognize.backends import FunASRConfig, FunASRWebSocket

pytestmark = pytest.mark.asyncio


def _decode(sentences=(), partial="", is_final=False):
    return {
        "sentences": [{"text": t, "start": 0, "end": 1000} for t in sentences],
        "partial": partial,
        "partial_start_ms": 0,
        "duration_ms": 1000,
        "is_final": is_final,
    }


class MockFunASRServer:
    """Scripted stand-in for serve_realtime_ws.py.

    ``script`` is a list of decode replies; one is sent per received audio
    chunk (like the real server's decode-interval ticks). On STOP, sends
    ``final_reply`` (if any) then ``{"event":"stopped"}``.
    """

    def __init__(self, script=None, final_reply=None, stale_before_started=None):
        self.script = list(script or [])
        self.final_reply = final_reply
        self.stale_before_started = stale_before_started
        self.received_texts: list[str] = []
        self.start_count = 0
        self._server = None
        self.uri = None

    async def __aenter__(self):
        self._server = await websockets.serve(self._handle, "127.0.0.1", 0)
        port = self._server.sockets[0].getsockname()[1]
        self.uri = f"ws://127.0.0.1:{port}"
        return self

    async def __aexit__(self, *exc):
        self._server.close()
        await self._server.wait_closed()

    async def _handle(self, ws):
        script = iter(self.script)
        try:
            async for message in ws:
                if isinstance(message, str):
                    self.received_texts.append(message)
                    cmd = message.strip().upper()
                    if cmd == "START":
                        self.start_count += 1
                        if self.stale_before_started:
                            await ws.send(json.dumps(self.stale_before_started))
                        await ws.send(json.dumps({"event": "started"}))
                    elif cmd.startswith("HOTWORDS:"):
                        await ws.send(json.dumps({"event": "hotwords_set"}))
                    elif cmd.startswith("LANGUAGE:"):
                        await ws.send(json.dumps({"event": "language_set"}))
                    elif cmd == "STOP":
                        if self.final_reply is not None:
                            await ws.send(json.dumps(self.final_reply))
                        await ws.send(json.dumps({"event": "stopped"}))
                else:
                    reply = next(script, None)
                    if reply is not None:
                        await ws.send(json.dumps(reply))
        except websockets.exceptions.ConnectionClosed:
            pass


async def _endless_audio():
    """Audio source that never ends on its own (like the live mic feed)."""
    chunk = np.zeros(1600, dtype=np.int16)
    while True:
        yield chunk
        await asyncio.sleep(0.001)


async def _finite_audio(n=3):
    chunk = np.zeros(1600, dtype=np.int16)
    for _ in range(n):
        yield chunk
        await asyncio.sleep(0.001)


async def _collect(asr, audio):
    results = []
    async for r in asr.recognize(audio):
        results.append(r)
    return results


async def test_partials_then_locked_sentence_is_final():
    """Happy path: text partials stream, first locked sentence ends the utterance."""
    script = [
        _decode(partial=""),            # noise tick — must be swallowed
        _decode(partial="今天"),
        _decode(partial="今天天气"),
        _decode(sentences=["今天天气不错。"], partial=""),
        _decode(partial="never consumed"),
    ]
    async with MockFunASRServer(script) as server:
        asr = FunASRWebSocket(config=FunASRConfig(uri=server.uri))
        results = await asyncio.wait_for(_collect(asr, _endless_audio()), timeout=5)
        await asr.close()

    assert [r.text for r in results] == ["今天", "今天天气", "今天天气不错。"]
    assert [r.is_final for r in results] == [False, False, True]
    # Hard rule: no empty-text result ever reaches the caller.
    assert all(r.text for r in results)


async def test_stale_messages_flushed_by_start_handshake():
    """Late decode replies from a previous utterance must not leak into a new one."""
    stale = _decode(partial="上一句的残留")
    script = [_decode(sentences=["新句子。"])]
    async with MockFunASRServer(script, stale_before_started=stale) as server:
        asr = FunASRWebSocket(config=FunASRConfig(uri=server.uri))
        results = await asyncio.wait_for(_collect(asr, _endless_audio()), timeout=5)
        await asr.close()

    assert [r.text for r in results] == ["新句子。"]
    assert results[0].is_final


async def test_persistent_connection_across_utterances():
    """Second recognize() reuses the connection: START twice, one socket."""
    script = [
        _decode(sentences=["第一句。"]),
        _decode(sentences=["第一句。", "第二句。"]),  # cumulative, as the real server
    ]
    async with MockFunASRServer(script) as server:
        asr = FunASRWebSocket(config=FunASRConfig(uri=server.uri))
        r1 = await asyncio.wait_for(_collect(asr, _endless_audio()), timeout=5)
        r2 = await asyncio.wait_for(_collect(asr, _endless_audio()), timeout=5)
        await asr.close()

    assert r1[-1].text == "第一句。" and r1[-1].is_final
    # The mock never resets sentences on START (the real server does);
    # the client must still deliver the joined text as this utterance's final.
    assert r2[-1].is_final
    assert server.start_count == 2


async def test_audio_eof_sends_stop_and_drains_final():
    """TTS gate cuts the feed → STOP → server's final decode is the fallback."""
    final = _decode(sentences=["被打断的话"], is_final=True)
    async with MockFunASRServer(script=[], final_reply=final) as server:
        asr = FunASRWebSocket(config=FunASRConfig(uri=server.uri))
        results = await asyncio.wait_for(_collect(asr, _finite_audio(3)), timeout=5)
        await asr.close()

    assert "STOP" in server.received_texts
    assert [(r.text, r.is_final) for r in results] == [("被打断的话", True)]


async def test_audio_eof_with_nothing_locked_yields_nothing():
    """STOP with an empty buffer: just the stopped event, no results."""
    async with MockFunASRServer(script=[], final_reply=None) as server:
        asr = FunASRWebSocket(config=FunASRConfig(uri=server.uri))
        results = await asyncio.wait_for(_collect(asr, _finite_audio(3)), timeout=5)
        await asr.close()

    assert results == []


async def test_language_and_hotwords_sent_on_connect():
    script = [_decode(sentences=["好。"])]
    async with MockFunASRServer(script) as server:
        asr = FunASRWebSocket(config=FunASRConfig(uri=server.uri, language="Chinese"), hotwords=["莫斯", "幽灵"])
        results = await asyncio.wait_for(_collect(asr, _endless_audio()), timeout=5)
        await asr.close()

    assert "LANGUAGE:中文" in server.received_texts  # Chinese → 中文 mapping
    assert "HOTWORDS:莫斯,幽灵" in server.received_texts
    # Config acks (language_set/hotwords_set) must not confuse recognition.
    assert [r.text for r in results] == ["好。"]


async def test_unknown_language_passes_through():
    script = [_decode(sentences=["ok"])]
    async with MockFunASRServer(script) as server:
        asr = FunASRWebSocket(config=FunASRConfig(uri=server.uri, language="粤语"))
        await asyncio.wait_for(_collect(asr, _endless_audio()), timeout=5)
        await asr.close()

    assert "LANGUAGE:粤语" in server.received_texts


async def test_reconnect_after_connection_lost():
    """Connection dies mid-utterance → that utterance is dropped, next one
    reconnects transparently."""
    script = [_decode(sentences=["重连后的句子。"])]
    async with MockFunASRServer(script) as server:
        asr = FunASRWebSocket(config=FunASRConfig(uri=server.uri))

        # Kill the live connection mid-utterance from the client side to
        # simulate a network drop.
        ws = await asr._start_session()
        await ws.close()
        asr._ws = ws  # engine still holds the (now dead) socket

        results = await asyncio.wait_for(_collect(asr, _endless_audio()), timeout=5)
        await asr.close()

    assert [r.text for r in results] == ["重连后的句子。"]
    assert server.start_count >= 2  # dead-socket START failed, retried on a fresh one


async def test_server_unreachable_drops_utterance_gracefully():
    """No server at all: recognize() must return empty, not raise/hang."""
    asr = FunASRWebSocket(config=FunASRConfig(uri="ws://127.0.0.1:1"))  # nothing listens here
    results = await asyncio.wait_for(_collect(asr, _finite_audio(1)), timeout=15)
    await asr.close()
    assert results == []


async def test_stable_partial_promoted_to_final():
    """Partial unchanged for stable_ticks decode replies → promoted final,
    without waiting for the server VAD's (slow) sentence lock."""
    script = [
        _decode(partial="今天天气不错"),   # first sight → non-final
        _decode(partial="今天天气不错"),   # stable ×1
        _decode(partial="今天天气不错"),   # stable ×2 → final, return
        _decode(sentences=["never consumed"]),
    ]
    async with MockFunASRServer(script) as server:
        asr = FunASRWebSocket(config=FunASRConfig(uri=server.uri, stable_ticks=2))
        results = await asyncio.wait_for(_collect(asr, _endless_audio()), timeout=5)
        await asr.close()

    assert [(r.text, r.is_final) for r in results] == [
        ("今天天气不错", False),
        ("今天天气不错", True),
    ]


async def test_changing_partial_resets_stability_counter():
    """Text still evolving → no premature final; only the VAD lock ends it."""
    script = [
        _decode(partial="今天"),
        _decode(partial="今天"),          # stable ×1 (threshold is 2)
        _decode(partial="今天天气"),      # changed → counter resets
        _decode(partial="今天天气"),      # stable ×1 again
        _decode(sentences=["今天天气。"]),
    ]
    async with MockFunASRServer(script) as server:
        asr = FunASRWebSocket(config=FunASRConfig(uri=server.uri, stable_ticks=2))
        results = await asyncio.wait_for(_collect(asr, _endless_audio()), timeout=5)
        await asr.close()

    assert [(r.text, r.is_final) for r in results] == [
        ("今天", False),
        ("今天天气", False),
        ("今天天气。", True),
    ]


async def test_punctuation_jitter_still_stabilizes():
    """Real-mic finding: re-decodes flip punctuation while words are settled
    ("莫斯，今天" ↔ "莫斯今天"). Stability must compare words only."""
    script = [
        _decode(partial="你好，莫斯，今天天气怎么样？"),
        _decode(partial="你好，莫斯今天天气怎么样？"),   # comma dropped, words same
        _decode(partial="你好，莫斯，今天天气怎么样？"),  # comma back → stable ×2 → final
        _decode(sentences=["never consumed"]),
    ]
    async with MockFunASRServer(script) as server:
        asr = FunASRWebSocket(config=FunASRConfig(uri=server.uri, stable_ticks=2))
        results = await asyncio.wait_for(_collect(asr, _endless_audio()), timeout=5)
        await asr.close()

    assert [(r.text, r.is_final) for r in results] == [
        ("你好，莫斯，今天天气怎么样？", False),
        ("你好，莫斯，今天天气怎么样？", True),  # latest raw text, punctuation kept
    ]


async def test_stable_ticks_zero_disables_promotion():
    """stable_ticks=0: pure server-VAD mode — identical partials never finalize."""
    script = [
        _decode(partial="你好"),
        _decode(partial="你好"),
        _decode(partial="你好"),
        _decode(partial="你好"),
        _decode(sentences=["你好。"]),
    ]
    async with MockFunASRServer(script) as server:
        asr = FunASRWebSocket(config=FunASRConfig(uri=server.uri, stable_ticks=0))
        results = await asyncio.wait_for(_collect(asr, _endless_audio()), timeout=5)
        await asr.close()

    # Duplicates are also deduped: one non-final, then the VAD-locked final.
    assert [(r.text, r.is_final) for r in results] == [
        ("你好", False),
        ("你好。", True),
    ]
