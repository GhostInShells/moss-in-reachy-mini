"""调试查看 HTTP 服务 — 提供快照 JSON API + 静态 HTML 页面."""

from __future__ import annotations

import json
import re
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from framework.apps.memory.debug.snapshot import SnapshotStore

_HTML_PATH = Path(__file__).parent / "viewer.html"
_HTML = _HTML_PATH.read_text(encoding="utf-8") if _HTML_PATH.exists() else "<h1>Missing viewer.html</h1>"


# ── token 统计 ─────────────────────────────────────────────

_encoding_cache = None


def _token_encoding():
    """Lazy-load tiktoken 编码. 不可用时返回 False, 退化为字符数估算."""
    global _encoding_cache
    if _encoding_cache is None:
        try:
            import tiktoken

            _encoding_cache = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _encoding_cache = False
    return _encoding_cache


def _count_tokens(text: str) -> int:
    text = text or ""
    if not text:
        return 0
    enc = _token_encoding()
    if enc is False:
        return len(text) // 4
    return len(enc.encode(text))


def _count_msgs(msgs: list[str] | None) -> int:
    return sum(_count_tokens(m) for m in (msgs or []))


_CHANNEL_RE = re.compile(r'<channel\s+name="([^"]+)"(?:\s+mode="[^"]*")?>([\s\S]*?)</channel>')


def _channels_tokens(text: str) -> dict[str, int]:
    """统计文本里每个 <channel name=...>...</channel> 的 body token 数.

    同名 channel 多次出现时累加.
    """
    counts: dict[str, int] = {}
    for m in _CHANNEL_RE.finditer(text or ""):
        name, body = m.group(1), m.group(2)
        counts[name] = counts.get(name, 0) + _count_tokens(body)
    return counts


def _moss_dynamic_text(moment: dict) -> str:
    msgs = (moment.get("perspectives") or {}).get("moss_dynamic") or []
    return "\n".join(m for m in msgs if m)


def analyze_tokens(snapshot: dict) -> dict:
    """按 section / channel 计算一份快照的 token 数, 供 viewer 展示."""
    moment = (snapshot.get("current_request") or {}).get("moment") or {}
    prev = moment.get("previous_reaction") or {}

    system_prompt = snapshot.get("system_prompt") or ""
    dynamic_text = _moss_dynamic_text(moment)

    perspectives = {src: _count_msgs(msgs) for src, msgs in (moment.get("perspectives") or {}).items() if msgs}
    percepts = {src: _count_msgs(msgs) for src, msgs in (moment.get("percepts") or {}).items() if msgs}

    frame = {
        "shell_report": _count_tokens(snapshot.get("shell_report") or ""),
        "previous_reaction": _count_tokens(prev.get("executed_logos") or "")
        + _count_tokens(prev.get("stop_reason") or "")
        + _count_msgs(prev.get("messages")),
        "perspectives": perspectives,
        "perspectives_channels": _channels_tokens(dynamic_text),
        "percepts": percepts,
        "hint": _count_tokens(moment.get("hint") or ""),
        "command_logos": _count_tokens(moment.get("command_logos") or ""),
    }
    frame["total"] = (
        frame["shell_report"]
        + frame["previous_reaction"]
        + sum(perspectives.values())
        + sum(percepts.values())
        + frame["hint"]
        + frame["command_logos"]
    )

    history = 0
    for msg in snapshot.get("history") or []:
        for part in msg.get("parts") or []:
            history += _count_tokens(part.get("content") or "")

    request = 0
    for part in ((snapshot.get("current_request") or {}).get("request") or {}).get("parts") or []:
        request += _count_tokens(part.get("content") or "")

    thinking = _count_tokens(snapshot.get("thinking") or "")
    response = _count_tokens(snapshot.get("response") or "")
    tool_calls = sum(_count_tokens(tc) for tc in snapshot.get("tool_calls") or [])

    return {
        "system_prompt": _count_tokens(system_prompt),
        "system_channels": _channels_tokens(system_prompt),
        "memento_preamble": _count_tokens(snapshot.get("memento_preamble") or ""),
        "history": history,
        "request": request,
        "frame": frame,
        "thinking": thinking,
        "response": response,
        "tool_calls": tool_calls,
        "output": thinking + response,
    }


def _make_handler():
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._respond_html(_HTML)
                return
            if self.path == "/api/ghosts":
                ghosts = SnapshotStore.ghosts_with_snapshots()
                self._respond_json(ghosts)
                return
            if self.path.startswith("/api/snapshots/"):
                ghost_name = self.path.split("/")[-1]
                snapshots = SnapshotStore.load_all_from_dir(ghost_name)
                for s in snapshots:
                    s["token_analysis"] = analyze_tokens(s)
                self._respond_json(snapshots)
                return
            self.send_error(404)

        def _respond_html(self, content: str):
            body = content.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _respond_json(self, data):
            body = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return _Handler


def serve(port: int = 9020):
    handler = _make_handler()
    server = HTTPServer(("0.0.0.0", port), handler)
    print(f"Debug viewer: http://localhost:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    serve()
