"""Groove screen tests: pure beat-position functions + HTTP surface + theme snapshot.

No real app, no hardware: the beat view is a pure function, the server is hit over real
HTTP (stdlib, port 0 for an ephemeral port), and the theme snapshot is fed a fake applier.
"""

import json
import urllib.error
import urllib.request

import pytest
from reachy_node.music_visual.beat import beat_view
from reachy_node.music_visual.server import start_groove_server
from reachy_node.music_visual.theme import theme_snapshot

# ===================================================================
# beat_view — pure beat-position function
# ===================================================================


class TestBeatView:
    def test_empty_beats_falls_back_to_bpm(self):
        view = beat_view([], 12.5, bpm=120)
        assert view["beat_index"] == -1
        assert view["beat_in_bar"] == -1
        assert view["beat_interval"] == pytest.approx(0.5)

    def test_no_beats_no_bpm(self):
        view = beat_view(None, 3.0)
        assert view["beat_interval"] == 0.0
        assert view["next_beat_in"] == 0.0

    def test_before_first_beat_is_intro(self):
        view = beat_view([10.0, 10.5, 11.0], 4.0)
        assert view["beat_index"] == -1
        assert view["beat_in_bar"] == -1
        assert view["next_beat_in"] == pytest.approx(6.0)
        assert view["beat_interval"] == pytest.approx(0.5)

    def test_lands_on_beat(self):
        view = beat_view([0.0, 0.5, 1.0, 1.5], 1.0)
        assert view["beat_index"] == 2
        assert view["beat_in_bar"] == 2
        assert view["since_beat"] == pytest.approx(0.0)
        assert view["next_beat_in"] == pytest.approx(0.5)
        assert view["beat_interval"] == pytest.approx(0.5)

    def test_between_beats(self):
        view = beat_view([0.0, 0.5, 1.0, 1.5], 1.2)
        assert view["beat_index"] == 2
        assert view["since_beat"] == pytest.approx(0.2, abs=1e-3)
        assert view["next_beat_in"] == pytest.approx(0.3, abs=1e-3)

    def test_bar_index_wraps_every_four(self):
        beats = [i * 0.5 for i in range(9)]
        assert beat_view(beats, 3.9)["beat_in_bar"] == 3   # 8th beat → downbeat
        assert beat_view(beats, 4.0)["beat_in_bar"] == 0

    def test_last_beat_has_no_next(self):
        view = beat_view([0.0, 0.5], 0.6)
        assert view["beat_index"] == 1
        assert view["next_beat_in"] == 0.0
        assert view["beat_interval"] == pytest.approx(0.5)

    def test_non_monotonic_times_are_sanitized(self):
        # librosa occasionally yields non-monotonic points: drop them without raising, keep the bisection valid.
        view = beat_view([0.0, 1.0, 0.5, 1.5], 1.2)
        assert view["beat_index"] == 1
        assert view["beat_interval"] == pytest.approx(0.5)

    def test_nan_and_garbage_are_dropped(self):
        view = beat_view([0.0, float("nan"), "x", 0.5], 0.6, bpm=120)
        assert view["beat_index"] == 1
        assert view["beat_interval"] == pytest.approx(0.5)

    def test_zero_interval_falls_back_to_bpm(self):
        view = beat_view([1.0, 1.0, 1.0], 1.0, bpm=120)
        assert view["beat_interval"] == pytest.approx(0.5)

    def test_negative_position_clamped_to_start(self):
        # a negative position can only come from dirty state: clamp to 0, report "standing on the first beat" rather than falling before the start.
        view = beat_view([0.0, 0.5], -3.0)
        assert view["beat_index"] == 0
        assert view["next_beat_in"] == pytest.approx(0.5)


# ===================================================================
# HTTP surface
# ===================================================================

def _get(port: int, path: str):
    url = f"http://127.0.0.1:{port}{path}"
    with urllib.request.urlopen(url, timeout=5) as resp:
        return resp.status, resp.read()


@pytest.fixture
def groove_server():
    servers = []

    def _start(*, state=None, theme=None):
        server = start_groove_server(
            state_provider=state or (lambda: {"playing": True, "bpm": 137}),
            theme_provider=theme,
            host="127.0.0.1",
            port=0,  # ephemeral port, avoid clashing with the real app's 8090
        )
        servers.append(server)
        return server.server_address[1]

    yield _start
    for server in servers:
        server.shutdown()
        server.server_close()


class TestGrooveServer:
    def test_serves_page(self, groove_server):
        port = groove_server()
        status, body = _get(port, "/")
        assert status == 200
        html = body.decode("utf-8")
        assert "音乐律动" in html
        assert "requestAnimationFrame" in html  # page ships its own animation loop

    def test_state_payload(self, groove_server):
        port = groove_server(state=lambda: {"playing": True, "beat_in_bar": 0})
        status, body = _get(port, "/state")
        assert status == 200
        assert json.loads(body) == {"playing": True, "beat_in_bar": 0}

    def test_theme_payload(self, groove_server):
        port = groove_server(theme=lambda: {"theme": "dark", "version": 3})
        status, body = _get(port, "/theme")
        assert status == 200
        assert json.loads(body) == {"theme": "dark", "version": 3}

    def test_theme_absent_returns_empty_object(self, groove_server):
        port = groove_server(theme=None)
        status, body = _get(port, "/theme")
        assert status == 200
        assert json.loads(body) == {}

    def test_provider_failure_degrades_to_error_json(self, groove_server):
        def boom():
            raise RuntimeError("player gone")

        port = groove_server(state=boom)
        status, body = _get(port, "/state")
        assert status == 200  # server stays up; the page ignores this frame itself
        assert "player gone" in json.loads(body)["error"]

    def test_unknown_path_is_404(self, groove_server):
        port = groove_server()
        with pytest.raises(urllib.error.HTTPError) as exc:
            _get(port, "/nope")
        assert exc.value.code == 404

    def test_state_recovers_after_provider_failure(self, groove_server):
        calls = {"n": 0}

        def flaky():
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("cold")
            return {"playing": False}

        port = groove_server(state=flaky)
        _get(port, "/state")  # first call blows up
        status, body = _get(port, "/state")
        assert status == 200
        assert json.loads(body) == {"playing": False}


# ===================================================================
# Theme snapshot — only emit the literals the page actually uses
# ===================================================================

class _ResolvedText:
    family = "-apple-system"
    size = 22.0
    weight = 600
    color = "rgba(1,1,1,.9)"
    tracking = 0.0


class _ResolvedSurface:
    color = "rgba(2,2,2,.8)"
    radius = 20.0
    padding = 16.0
    inset = 2.0


class _Tokens:
    theme = "dark"
    version = 7
    colors = {
        "text_primary": "rgba(255,255,255,.92)",
        "text_secondary": "rgba(255,255,255,.55)",
        "text_tertiary": "rgba(255,255,255,.28)",
        "accent": "rgba(120,160,255,1)",
        "hairline": "rgba(255,255,255,.07)",
        "surface_panel": "rgba(18,18,22,.78)",
        "unused_point": "rgba(0,0,0,1)",
    }
    points = {"headline": _ResolvedText(), "caption": _ResolvedText(),
              "number": _ResolvedText(), "data": _ResolvedText()}

    def text(self, name):
        point = self.points.get(name)
        if point is None:
            raise KeyError(name)
        return point

    def surface(self, name):
        return _ResolvedSurface()


class _Applier:
    def tokens_of(self):
        return _Tokens()


class TestThemeSnapshot:
    def test_sends_only_what_the_page_uses(self):
        snap = theme_snapshot(_Applier())
        assert snap["theme"] == "dark"
        assert snap["version"] == 7
        assert set(snap["colors"]) == {
            "text_primary", "text_secondary", "text_tertiary", "accent", "hairline",
            "surface_panel",
        }
        assert "unused_point" not in snap["colors"]
        # the page is transparent: don't send background/radius (the window card belongs to the webview's NSWindow shell)
        assert "radius" not in snap
        assert "panel" not in snap

    def test_text_points_are_expanded_literals(self):
        snap = theme_snapshot(_Applier())
        # the large song title uses headline (the largest text style in the language); the page doesn't invent its own sizes.
        assert snap["headline"]["size"] == 22.0
        assert snap["headline"]["weight"] == 600
        assert snap["number"]["family"] == "-apple-system"

    def test_page_only_gets_points_it_uses(self):
        snap = theme_snapshot(_Applier())
        assert set(snap) == {"theme", "version", "colors", "headline", "caption", "number", "data"}

    def test_missing_point_is_skipped_not_fatal(self):
        class _Poisoned(_Tokens):
            def text(self, name):
                raise KeyError(name)

        class _Applier2:
            def tokens_of(self):
                return _Poisoned()

        snap = theme_snapshot(_Applier2())
        assert snap["theme"] == "dark"
        assert "headline" not in snap  # token renamed/missing → page falls back
