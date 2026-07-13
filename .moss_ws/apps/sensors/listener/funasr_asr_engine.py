"""FunASR streaming engine — LAN WebSocket client behind the MOSS ``ASR`` contract.

Streams 16 kHz int16 PCM to a self-hosted Fun-ASR-Nano realtime WS server
(``serve_realtime_ws.py`` on the 5090 box) and yields true text-bearing
partials — a drop-in peer of ``VolcengineASR`` / ``QwenASR``.

Pure network client: no torch, no local model. Protocol (verified against the
server source):

- text ``START``          → server resets session, replies ``{"event":"started"}``
- text ``LANGUAGE:中文``   → language hint (per-connection, survives START)
- text ``HOTWORDS:a,b``   → hotword list (per-connection, survives START)
- binary int16 PCM chunks → server decodes every ``--decode-interval`` (0.48s):
  ``{"sentences":[{text,start,end}...], "partial":str, "is_final":false}``
  where ``sentences`` are VAD-locked finals (cumulative) and ``partial`` is the
  unstable tail re-decode.
- text ``STOP``           → final decode + ``{"event":"stopped"}``

Contract mapping (one ``recognize()`` = one utterance):

- non-empty ``partial``      → yield ``ASRResult(text, is_final=False)``
- stable ``partial``         → a partial unchanged for ``stable_ticks``
  consecutive decode replies is promoted to the final (see below)
- first locked ``sentences`` → yield ``ASRResult(text, is_final=True)``, return
- audio EOF (TTS gate cut)   → send ``STOP``, drain the final decode as fallback

Partial stabilization: the server's ``DynamicStreamingVAD`` waits 2000ms of
end-silence before locking short (<5s) utterances — measured ~2.5s from speech
end to final, far too slow for turn-taking (volcengine feels like 700ms). The
server exposes no tuning knob, so the client promotes a partial that survived
``stable_ticks`` decode ticks (~1s each, measured; default 1) unchanged to the
utterance final and returns. The abandoned server-side session is reset by the
next utterance's START. Trade-offs: the promoted text may lack the VAD-locked
version's trailing punctuation, and a ~1s thinking pause splits the utterance —
same nature as any short end-silence VAD. ``FUNASR_STABLE_TICKS=0`` disables
promotion (pure server VAD lock).

Two hard rules from the workstream design:

1. Empty partials are swallowed, never yielded — main.py's SPEECH_STARTED
   trigger doesn't check text, so an empty yield would false-fire the
   listening-feedback line on ambient noise.
2. After sending START, every message is discarded until ``{"event":"started"}``
   arrives — late decode replies from the previous utterance would otherwise
   pollute the new one.

The WS connection is persistent across utterances: lazily created, revived once
on failure, only START is re-sent per utterance.
"""
import asyncio
import json
import logging
import re
from collections.abc import AsyncIterable

import numpy as np
import websockets
from websockets.asyncio.client import ClientConnection, connect

from ghoshell_moss.contracts.asr import ASR, ASRResult

DEFAULT_URI = "ws://192.168.1.14:8000"

# LANGUAGE env values (shared with the qwen backend) → server-side values.
# Unknown values pass through verbatim so rare languages can be written in
# the server's own vocabulary directly (e.g. LANGUAGE=粤语).
_LANGUAGE_MAP = {
    "chinese": "中文",
    "english": "English",
    "japanese": "日本語",
}

_CONNECT_TIMEOUT = 5.0    # ws open handshake
_STARTED_TIMEOUT = 5.0    # waiting for {"event":"started"} after START
_STOP_DRAIN_TIMEOUT = 3.0  # waiting for the final decode after STOP
_CONNECT_FAIL_BACKOFF = 1.0  # keeps main.py's retry loop from spinning hot

# Decode replies arrive roughly every ~1s from the 5090 server (0.48s
# --decode-interval plus GPU decode time, measured via probe_real_server.py).
# 1 unchanged tick ≈ 1s after the speech tail stabilizes — comparable to
# volcengine's 700ms end_window_size. 2 would take ~2s, no better than the
# server VAD lock itself. 0 disables promotion.
DEFAULT_STABLE_TICKS = 1


def _map_language(language: str | None) -> str | None:
    if not language:
        return None
    return _LANGUAGE_MAP.get(language.strip().lower(), language.strip())


def _stability_key(text: str) -> str:
    """Punctuation/whitespace-insensitive form for stability comparison.

    Live-mic re-decodes flip-flop on punctuation ("莫斯，今天" ↔ "莫斯今天")
    while the words are long settled; exact-match stabilization would never
    fire and fall back to the server's slow 2s VAD lock.
    """
    return re.sub(r"[\W_]+", "", text)


class FunASRWebSocket(ASR):
    """Fun-ASR-Nano realtime WS client implementing the MOSS ``ASR`` contract.

    One instance owns one persistent connection, reused across utterances.
    ``recognize()`` sends START (server-side session reset), feeds audio from
    a background task, and consumes decode replies until the first VAD-locked
    sentence — which is this utterance's final.
    """

    def __init__(
        self,
        uri: str | None = None,
        language: str | None = None,
        hotwords: str | None = None,
        stable_ticks: int | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._uri = uri or DEFAULT_URI
        self._language = _map_language(language)
        self._hotwords = (hotwords or "").strip()
        self._stable_ticks = (
            stable_ticks if stable_ticks is not None else DEFAULT_STABLE_TICKS
        )
        self._logger = logger or logging.getLogger("moss.listener.funasr")
        self._ws: ClientConnection | None = None
        self._unreachable_logged = False

    # -- connection lifecycle ---------------------------------------------

    async def _connect(self) -> ClientConnection:
        ws = await connect(self._uri, open_timeout=_CONNECT_TIMEOUT, max_size=None)
        # Per-connection config: survives START (server resets audio state
        # only, not asr_kwargs). Acks are drained by the START handshake.
        if self._language:
            await ws.send(f"LANGUAGE:{self._language}")
        if self._hotwords:
            await ws.send(f"HOTWORDS:{self._hotwords}")
        self._logger.info(
            "FunASR connected: %s (language=%s, hotwords=%s)",
            self._uri, self._language or "auto", self._hotwords or "none",
        )
        return ws

    async def _drop_ws(self) -> None:
        ws, self._ws = self._ws, None
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass

    async def _start_session(self) -> ClientConnection:
        """START handshake with one reconnect retry.

        Sends START and discards everything until ``{"event":"started"}`` —
        this both confirms the server-side reset and flushes stale decode
        replies left over from the previous utterance.
        """
        last_exc: Exception | None = None
        for attempt in (1, 2):
            try:
                if self._ws is None:
                    self._ws = await self._connect()
                ws = self._ws
                await ws.send("START")
                async with asyncio.timeout(_STARTED_TIMEOUT):
                    while True:
                        msg = _parse(await ws.recv())
                        if msg.get("event") == "started":
                            return ws
            except Exception as exc:  # ConnectionClosed, OSError, TimeoutError
                last_exc = exc
                await self._drop_ws()
                if attempt == 1:
                    self._logger.warning("FunASR session start failed (%s), reconnecting", exc)
        assert last_exc is not None
        raise last_exc

    # -- ASR contract -------------------------------------------------------

    async def recognize(
        self,
        audio_chunks: AsyncIterable[np.ndarray],
    ) -> AsyncIterable[ASRResult]:
        """Recognize ONE utterance from a 16 kHz int16 PCM stream.

        Yields text-bearing partials as the server decodes, then the first
        VAD-locked sentence as the final. If the audio stream ends first
        (TTS gate cut the feed), STOP is sent and the server's final decode
        is drained as a fallback.
        """
        try:
            ws = await self._start_session()
        except Exception as exc:
            # Full traceback once; afterwards one line per retry — the server
            # being down floods the log at ~1 line/s as main.py loops.
            if not self._unreachable_logged:
                self._unreachable_logged = True
                self._logger.exception("FunASR unreachable, dropping this utterance")
            else:
                self._logger.warning("FunASR still unreachable (%s), dropping utterance", exc)
            await asyncio.sleep(_CONNECT_FAIL_BACKOFF)
            return
        self._unreachable_logged = False

        stop_sent = asyncio.Event()

        async def _feed() -> None:
            """Uplink: pump audio; on EOF (or a dead source) ask the server
            to finalize. stop_sent must be set on EVERY exit path — it arms
            the recv timeout, without which the consumer loop could hang."""
            try:
                async for chunk in audio_chunks:
                    await ws.send(np.asarray(chunk, dtype=np.int16).tobytes())
            except websockets.exceptions.ConnectionClosed:
                raise  # recv side sees it too and handles reconnect
            except Exception:
                self._logger.exception("FunASR audio source failed, finalizing")
            finally:
                stop_sent.set()
            await ws.send("STOP")

        feeder = asyncio.create_task(_feed())
        last_key = ""
        stable_count = 0
        try:
            while True:
                if stop_sent.is_set():
                    raw = await asyncio.wait_for(ws.recv(), timeout=_STOP_DRAIN_TIMEOUT)
                else:
                    raw = await ws.recv()
                msg = _parse(raw)

                if "event" in msg:
                    if msg["event"] == "stopped":
                        return  # STOP fallback path ended with nothing locked
                    continue

                sentences = msg.get("sentences") or []
                if sentences:
                    text = "".join(s.get("text", "") for s in sentences).strip()
                    if text:
                        yield ASRResult(text=text, is_final=True)
                    return

                if msg.get("is_final"):
                    return  # final decode with nothing locked

                partial = (msg.get("partial") or "").strip()
                if partial:
                    key = _stability_key(partial)
                    if key and key == last_key:
                        # Same words on a fresh decode tick (punctuation may
                        # still jitter): the tail has gone quiet. Promote to
                        # final well before the server VAD's 2s end-silence
                        # lock (see module docstring).
                        stable_count += 1
                        if self._stable_ticks and stable_count >= self._stable_ticks:
                            yield ASRResult(text=partial, is_final=True)
                            return
                        continue
                    last_key = key
                    stable_count = 0
                    # Hard rule: only text-bearing partials reach main.py —
                    # its SPEECH_STARTED trigger doesn't check text.
                    yield ASRResult(text=partial, is_final=False)
        except asyncio.TimeoutError:
            self._logger.warning("FunASR STOP drain timed out, dropping utterance tail")
            await self._drop_ws()
        except websockets.exceptions.ConnectionClosed:
            self._logger.warning("FunASR connection lost mid-utterance, will reconnect")
            await self._drop_ws()
        finally:
            feeder.cancel()
            try:
                await feeder
            except (asyncio.CancelledError, Exception):
                pass

    async def close(self) -> None:
        await self._drop_ws()


def _parse(raw: str | bytes) -> dict:
    try:
        msg = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return {}
    return msg if isinstance(msg, dict) else {}
