"""调试用 MJPEG 视频流服务。

复用正在运行的 Perceiver 的最新 Perception，叠加 visual-track-foundation 的
bbox + display_label 标注后，以 multipart/x-mixed-replace 推送给浏览器。手机/
笔记本同网段打开 http://<板子IP>:<port>/ 即可看到加工后的视觉画面，适合 RDK X5
这种无显示器的板子。

不开第二个相机读取、不做额外推理，只读 ``perceiver.get_latest()`` 的不可变快照；
仅在 ``MOSS_VISION_DEBUG_UI=1`` 时由 channel bootstrap 启动，独立守护线程运行，
不与 MOSS 的事件循环耦合。
"""

import io
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from framework.vision.base import BasePerceiver
from moss_in_reachy_mini.components.vision import annotate_perception

_BOUNDARY = "moss-vision-frame"

_INDEX_HTML = b"""<!doctype html>
<html><head><meta charset="utf-8"><title>MOSS Vision</title>
<style>html,body{margin:0;height:100%;background:#111;display:flex;
justify-content:center;align-items:center}img{max-width:100vw;max-height:100vh}</style>
</head><body><img src="/stream" alt="vision stream"></body></html>"""


def _encode_jpeg(perception, quality: int) -> bytes:
    img = annotate_perception(perception, draw_hands=True)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _make_handler(perceiver: BasePerceiver, fps: float, quality: int):
    interval = 1.0 / max(1.0, fps)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # 静默默认的 stderr 访问日志
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(_INDEX_HTML)))
                self.end_headers()
                self.wfile.write(_INDEX_HTML)
                return
            if self.path != "/stream":
                self.send_error(404)
                return

            self.send_response(200)
            self.send_header("Age", "0")
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header(
                "Content-Type", f"multipart/x-mixed-replace; boundary={_BOUNDARY}"
            )
            self.end_headers()
            try:
                while True:
                    t0 = time.monotonic()
                    perception = perceiver.get_latest()
                    frame = None
                    if perception is not None and perception.image is not None:
                        try:
                            frame = _encode_jpeg(perception, quality)
                        except Exception:
                            frame = None
                    if frame:
                        self.wfile.write(b"--" + _BOUNDARY.encode() + b"\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(frame)}\r\n\r\n".encode())
                        self.wfile.write(frame)
                        self.wfile.write(b"\r\n")
                    dt = time.monotonic() - t0
                    if dt < interval:
                        time.sleep(interval - dt)
            except (BrokenPipeError, ConnectionResetError):
                return  # 浏览器关闭/刷新，正常断开

    return Handler


def start_vision_debug_server(
    perceiver: BasePerceiver,
    *,
    host: str = "0.0.0.0",
    port: int = 8088,
    fps: float = 10.0,
    quality: int = 80,
    logger=None,
) -> ThreadingHTTPServer:
    """在守护线程里启动 MJPEG 调试服务，返回 server（调用方一般无需持有）。"""
    log = logger or logging.getLogger("VisionDebugServer")
    handler = _make_handler(perceiver, fps, quality)
    server = ThreadingHTTPServer((host, port), handler)
    threading.Thread(
        target=server.serve_forever, name="vision-debug-server", daemon=True
    ).start()
    log.info("Vision debug MJPEG server on http://%s:%d/ (fps=%.0f)", host, port, fps)
    return server
