"""Offline camera → HTTP detector → annotated look/MJPEG, including failure."""

import asyncio
import io
import json
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from ghoshell_moss import Base64Image

from reachy_node.components.vision import Vision
from reachy_node.vision.perceiver import Perceiver
from reachy_node.vision.stream_server import start_vision_stream_server


@pytest.mark.asyncio
async def test_detection_failure_recovery_and_annotated_camera_outputs(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1,::1")
    monkeypatch.setenv("no_proxy", "localhost,127.0.0.1,::1")
    healthy = threading.Event()
    posts = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            data = self.rfile.read(int(self.headers["Content-Length"]))
            posts.append(time.monotonic())
            assert Image.open(io.BytesIO(data)).size == (160, 120)
            if not healthy.is_set():
                self.send_error(503)
                return
            payload = json.dumps({
                "faces": [{"face_id": "face_1", "bbox": [30, 30, 100, 100],
                           "person_id": "alice", "name": "Alice"}],
                "gesture": [],
            }).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    detector = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    detector_thread = threading.Thread(target=detector.serve_forever, daemon=True)
    detector_thread.start()
    source = SimpleNamespace(
        get_frame=lambda: np.zeros((120, 160, 3), dtype=np.uint8),
        close=lambda: None,
    )
    perceiver = Perceiver(
        source, vision_endpoint=f"http://127.0.0.1:{detector.server_port}", detect_fps=10,
    )
    vision = Vision(perceiver, Image.new("RGB", (8, 8)))
    stream = None

    async def wait_for(predicate):
        async with asyncio.timeout(3):
            while not predicate():
                await asyncio.sleep(0.01)

    def result_image(result):
        return next(
            image.to_pil_image()
            for message in result.messages
            for content in message.contents
            if (image := Base64Image.from_content(content)) is not None
        )

    perceiver.start()
    try:
        await wait_for(lambda: posts and perceiver.get_latest() is not None)
        assert not perceiver.get_latest().positions
        assert result_image(await vision.look()).size == (512, 512)
        healthy.set()
        await wait_for(lambda: perceiver.get_latest().positions)
        pos = perceiver.get_latest().positions[0]
        assert pos.strong_identity_name == "Alice" and pos.face_id == "face_1"
        assert perceiver.get_tracks()[0].face_id == "face_1"
        assert np.any(np.asarray(result_image(await vision.look())) != 0)
        stream = start_vision_stream_server(perceiver, host="127.0.0.1", port=0)
        # Bypass machine proxies for this local, synthetic stream.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://127.0.0.1:{stream.server_port}/stream", timeout=2) as response:
            assert response.headers["Content-Type"].startswith("multipart/x-mixed-replace")
            assert response.readline().startswith(b"--moss-vision-frame")
            assert response.readline().strip() == b"Content-Type: image/jpeg"
            length = int(response.readline().split(b":")[1])
            assert response.readline().strip() == b""
            assert Image.open(io.BytesIO(response.read(length))).size == (160, 120)
        # An outage removes old face labels without removing camera images.
        healthy.clear()
        await wait_for(lambda: not perceiver.get_latest().positions)
        assert time.monotonic() - perceiver.get_latest().timestamp < 1
        assert len(posts) < 30
    finally:
        perceiver.stop()
        if stream:
            stream.shutdown()
            stream.server_close()
        detector.shutdown()
        detector.server_close()
        detector_thread.join(timeout=2)
