"""调试查看 HTTP 服务 — 提供快照 JSON API + 静态 HTML 页面."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from framework.apps.memory.debug.snapshot import SnapshotStore

_HTML_PATH = Path(__file__).parent / "viewer.html"
_HTML = _HTML_PATH.read_text(encoding="utf-8") if _HTML_PATH.exists() else "<h1>Missing viewer.html</h1>"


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
