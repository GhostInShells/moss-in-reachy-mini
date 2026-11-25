"""ReachyMini vision stream service—an MJPEG video stream of the robot's viewpoint.

Reuses the running Perceiver's latest Perception, overlays the bbox + display_label
annotations from visual-track-foundation, then pushes it as
multipart/x-mixed-replace. A browser on the same subnet can open
http://<board-IP>:<port>/ to see the processed visual frame, which suits displayless
boards like the RDK X5; when reachy_mini comes online it directly writes to the shared
index to register the resource video-stream://webcam/reachymini.

No second camera reader is opened and no extra inference is done; it only reads the
immutable snapshot from ``perceiver.get_latest()``. It runs on an independent daemon
thread and is not coupled to the MOSS event loop.
"""

import io
import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from reachy_node.vision.base import BasePerceiver
from reachy_node.components.vision import annotate_perception

_BOUNDARY = "moss-vision-frame"


def present_snapshot(perceiver: BasePerceiver) -> dict:
    """Aggregate the latest Perception into "who is currently in the frame": a roster of
    recognized people plus a stranger count.

    It only reads the immutable snapshot from ``perceiver.get_latest()`` and does no extra
    inference. People with a strong identity (``is_strong_identity``) are deduplicated by
    person_id into ``present``; all other faces (strangers / weak identity) count toward
    ``strangers``. Returns an empty snapshot when there is no frame. Used by the console
    roster to distinguish present/absent.
    """
    perception = perceiver.get_latest()
    if perception is None:
        return {"present": [], "strangers": 0}
    present: list[dict] = []
    seen: set[str] = set()
    strangers = 0
    for pos in perception.positions:
        if pos.is_strong_identity and pos.strong_identity_name:
            key = pos.person_id or pos.strong_identity_name
            if key in seen:
                continue
            seen.add(key)
            present.append({"name": pos.strong_identity_name, "person_id": pos.person_id})
        else:
            strangers += 1
    return {"present": present, "strangers": strangers}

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
        def log_message(self, *args):  # Silence the default stderr access log
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(_INDEX_HTML)))
                self.end_headers()
                self.wfile.write(_INDEX_HTML)
                return
            if self.path == "/present":
                body = json.dumps(present_snapshot(perceiver)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(body)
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
                return  # Browser closed/refreshed; normal disconnect

    return Handler


def start_vision_stream_server(
    perceiver: BasePerceiver,
    *,
    host: str = "0.0.0.0",
    port: int = 8088,
    fps: float = 10.0,
    quality: int = 80,
    logger=None,
) -> ThreadingHTTPServer:
    """Start the vision stream MJPEG service in a daemon thread; returns the server (callers usually need not hold it)."""
    log = logger or logging.getLogger("VisionStreamServer")
    handler = _make_handler(perceiver, fps, quality)
    server = ThreadingHTTPServer((host, port), handler)
    threading.Thread(
        target=server.serve_forever, name="vision-stream-server", daemon=True
    ).start()
    log.info("Vision stream MJPEG server on http://%s:%d/ (fps=%.0f)", host, port, fps)
    return server
