"""Groove screen HTTP service — a read-only surface with three endpoints.

| Endpoint | Content |
| --- | --- |
| ``GET /`` | Self-contained groove page (no external links; works offline) |
| ``GET /state`` | Current playback state + beat position (page polls at 15Hz) |
| ``GET /theme`` | Literal values resolved by ui_theme (page fetches every 3s) |

**Passive surface**: there are no write endpoints here and it accepts no CTML. The page
only reflects the music currently playing; body motions go through save_ctml choreography
and are unrelated to this.

Providers are all synchronous callables executed on the handler thread—so they may only
read mutable in-memory state (``Music._current_song`` / ``player.status``) and must not
await the event loop. An exception from a provider only degrades that single request
without taking down the service.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_PAGE_PATH = Path(__file__).with_name("page.html")

# Fallback for when the provider cannot read the page: better a self-explanatory empty page than a 500.
_FALLBACK_PAGE = (
    "<!doctype html><meta charset='utf-8'><title>MOSS · 音乐律动</title>"
    "<body style='background:transparent;color:#888;font:14px -apple-system,sans-serif;"
    "display:flex;align-items:center;justify-content:center;height:100vh;margin:0'>"
    "律动页缺失（page.html 未随 app 分发）</body>"
).encode()


def load_page() -> bytes:
    """Read the page file fresh each time: a refresh after editing takes effect without restarting the app. Falls back to the fallback page if unreadable."""
    try:
        return _PAGE_PATH.read_bytes()
    except Exception:
        return _FALLBACK_PAGE


def _make_handler(
    state_provider: Callable[[], dict],
    theme_provider: Callable[[], dict] | None,
):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # Silence the default stderr access log
            pass

        # -- Send -------------------------------------------------------

        def _send(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # Page refreshed/closed; normal disconnect

        def _send_json(self, payload) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode()
            self._send(200, "application/json; charset=utf-8", body)

        def _send_provider(self, provider: Callable[[], dict] | None) -> None:
            if provider is None:
                self._send_json({})
                return
            try:
                self._send_json(provider())
            except Exception as exc:  # A broken provider only affects this single request
                logging.getLogger("MusicVisual").warning(
                    "groove provider failed: %s", exc, exc_info=True
                )
                self._send_json({"error": str(exc)})

        # -- Routing -------------------------------------------------------

        def do_GET(self):
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            if path == "/":
                self._send(200, "text/html; charset=utf-8", load_page())
            elif path == "/state":
                self._send_provider(state_provider)
            elif path == "/theme":
                self._send_provider(theme_provider)
            else:
                self.send_error(404)

    return Handler


def start_groove_server(
    *,
    state_provider: Callable[[], dict],
    theme_provider: Callable[[], dict] | None = None,
    host: str = "0.0.0.0",
    port: int = 8090,
    logger=None,
) -> ThreadingHTTPServer:
    """Start the groove screen service in a daemon thread; returns the server (callers usually need not hold it)."""
    log = logger or logging.getLogger("MusicVisual")
    server = ThreadingHTTPServer(
        (host, port), _make_handler(state_provider, theme_provider)
    )
    threading.Thread(
        target=server.serve_forever, name="music-groove-server", daemon=True
    ).start()
    log.info("Music groove page on http://%s:%d/", host, port)
    return server
