"""Camera mode alignment and the daemon HTTP client (offline, no hardware or daemon needed).

The value of these two pieces is "works right after install": when someone brings up the node,
the camera mode the client requests must match the mode the daemon actually captures with
(otherwise IPC negotiation fails and there is no image), and automatic face tracking must stay node-owned when the external service is absent.
Local YuNet detection supplies face boxes without enabling a daemon motor controller. So the assertions here care
about only three things — whether it aligns, whether it degrades, and whether it stays silent when
it can't get an answer.
"""

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from reachy_node.components.camera_mode import (
    align_client_camera,
    daemon_default_resolution,
    dark_mode_warning,
)
from reachy_node.components.daemon_api import DaemonApi, daemon_base_url
from reachy_node.vision.health import vision_infer_reachable


class _Stub:
    """Minimal daemon: exists only to assert "who was called"."""

    def __init__(self, specs=None, alive=True, enable_payload=None):
        self.calls = []
        self.enable_payload = enable_payload or {"status": "ok", "enabled": True}
        specs = specs if specs is not None else {
            "name": "lite",
            "default_resolution": {"name": "R3840x2160at30fps", "width": 3840,
                                   "height": 2160, "fps": 30, "crop_factor": 1.109},
        }
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, payload, code=200):
                body = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                stub.calls.append(("GET", self.path))
                if self.path == "/api/camera/specs":
                    self._send(specs)
                elif self.path == "/api/media/tracking/face":
                    self._send({"status": "ok", "face_target": {"detected": False}})
                elif self.path == "/api/daemon/status":
                    self._send({"state": "running"})
                else:
                    self.send_error(404)

            def do_POST(self):
                stub.calls.append(("POST", self.path))
                self._send(stub.enable_payload)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        if alive:
            self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def stub():
    s = _Stub()
    yield s
    s.close()


# -- camera mode alignment ---------------------------------------------------


def _lite_specs(resolution_name):
    return {
        "name": "lite",
        "default_resolution": {"name": resolution_name},
    }


def test_aligns_client_default_resolution_to_daemon(monkeypatch):
    from reachy_mini.media.camera_constants import ReachyMiniLiteCamSpecs

    monkeypatch.setattr(
        ReachyMiniLiteCamSpecs,
        "default_resolution",
        ReachyMiniLiteCamSpecs.available_resolutions[0],
        raising=True,
    )
    note = align_client_camera(_lite_specs("R3840x2160at30fps"))
    assert note is not None
    assert ReachyMiniLiteCamSpecs.default_resolution.name == "R3840x2160at30fps"
    # the note must state "what changed" — logs must self-document during real-device troubleshooting.
    assert "R1920x1080at60fps" in note and "R3840x2160at30fps" in note


def test_align_is_noop_when_daemon_unreachable():
    assert align_client_camera(None) is None


def test_align_is_noop_when_mode_unknown_locally(monkeypatch):
    from reachy_mini.media.camera_constants import ReachyMiniLiteCamSpecs

    before = ReachyMiniLiteCamSpecs.default_resolution
    # with unsynced versions the daemon may report a name absent from the local enum: keep it as-is, don't guess.
    assert align_client_camera(_lite_specs("R9999x9999at1fps")) is None
    assert ReachyMiniLiteCamSpecs.default_resolution is before


def test_daemon_default_resolution_parsing():
    assert daemon_default_resolution(_lite_specs("R3840x2160at30fps")) == "R3840x2160at30fps"
    assert daemon_default_resolution({}) is None
    assert daemon_default_resolution(None) is None


def test_dark_mode_warning_only_for_lite_1080p60(caplog):
    with caplog.at_level("WARNING"):
        message = dark_mode_warning(_lite_specs("R1920x1080at60fps"))
    assert message is not None and "4K30" in message
    assert dark_mode_warning(_lite_specs("R3840x2160at30fps")) is None
    # measurements were only done on lite; don't apply this judgment to other models.
    assert dark_mode_warning({"name": "wireless",
                              "default_resolution": {"name": "R1920x1080at60fps"}}) is None


# -- daemon HTTP client -------------------------------------------------------


def test_base_url_prefers_explicit_override(monkeypatch):
    monkeypatch.delenv("REACHY_DAEMON_URL", raising=False)
    assert daemon_base_url(None) == "http://127.0.0.1:8000"
    assert daemon_base_url("192.168.0.9") == "http://192.168.0.9:8000"
    monkeypatch.setenv("REACHY_DAEMON_URL", "http://127.0.0.1:9999/")
    assert daemon_base_url("192.168.0.9") == "http://127.0.0.1:9999"


def test_camera_specs_and_tracking_toggle_go_to_expected_paths(stub):
    api = DaemonApi(base_url=stub.url, timeout=1.0)
    specs = api.camera_specs()
    assert specs["default_resolution"]["name"] == "R3840x2160at30fps"

    assert api.enable_face_tracking() is True
    assert api.disable_face_tracking() is True
    assert api.face_target() == {"detected": False}

    assert ("GET", "/api/camera/specs") in stub.calls
    assert ("POST", "/api/media/tracking/enable") in stub.calls
    assert ("POST", "/api/media/tracking/disable") in stub.calls


def test_unreachable_daemon_degrades_instead_of_raising():
    # nothing listens on port 1; what's wanted here is "doesn't raise", not a specific error.
    api = DaemonApi(base_url="http://127.0.0.1:1", timeout=0.2)
    assert api.camera_specs() is None
    assert api.enable_face_tracking() is False
    assert api.is_alive() is False


def test_enable_tracking_requires_acknowledged_enabled():
    # HTTP 200 only means the request arrived; the daemon returns enabled=false when the backend is unavailable.
    stub = _Stub(enable_payload={"status": "unavailable", "enabled": False})
    try:
        api = DaemonApi(base_url=stub.url, timeout=1.0)
        assert api.enable_face_tracking() is False
    finally:
        stub.close()


def test_auto_tracking_never_falls_back_to_daemon(monkeypatch):
    import reachy_node.runtime as runtime_module
    from reachy_node.vision.settings import VisionSettings

    monkeypatch.setattr(runtime_module, "vision_infer_reachable", lambda *a, **k: False)
    backend = runtime_module._resolve_head_tracking(
        VisionSettings(head_tracking="auto"), logging.getLogger("test_tracking"),
    )
    # A local detector only supplies face boxes: this node still owns the motors.
    assert backend == "local"


def test_daemon_motor_tracking_is_not_a_node_backend():
    from pydantic import ValidationError
    from reachy_node.vision.settings import VisionSettings

    with pytest.raises(ValidationError):
        VisionSettings(head_tracking="daemon")


def test_auto_tracking_prefers_reachable_external_detector(monkeypatch):
    import reachy_node.runtime as runtime_module
    from reachy_node.vision.settings import VisionSettings

    monkeypatch.setattr(runtime_module, "vision_infer_reachable", lambda *a, **k: True)
    assert runtime_module._resolve_head_tracking(
        VisionSettings(head_tracking="auto"), logging.getLogger("test_tracking"),
    ) == "external"


def test_vision_infer_probe_distinguishes_absent_service():
    assert vision_infer_reachable("http://127.0.0.1:1", timeout=0.2) is False
    stub = _Stub()
    try:
        # the stub only recognizes a few specific paths and 404s the rest — a 404 still counts as "something is there".
        assert vision_infer_reachable(stub.url, timeout=1.0) is True
    finally:
        stub.close()
