"""Unit tests for the Music component: SongCache (ctml_path), choreograph,
play_music branch completeness, context messages, and download/play flow.

Choreography is path-addressed: the app owns the landing directory and is the
only producer of the absolute .ctml path; Ghost only copies it.
"""

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from reachy_node.audio.file_player import AudioPlaybackStatus
from reachy_node.components.music import (
    _WEBVIEW_OPEN,
    Music,
    SongCache,
    _ctml_stem,
)
from reachy_node.components.sound import Sound
from ghoshell_moss import Observe

# ===================================================================
# helpers
# ===================================================================


def _make_music(tmp_path) -> Music:
    sound = MagicMock()
    sound.play_sound = AsyncMock()
    sound.stop_sound = AsyncMock()
    return Music(
        sound, MagicMock(), tmp_path / "cache", dances_dir=tmp_path / "dances"
    )


def _store_song(
    music: Music,
    tmp_path,
    *,
    query: str = "周杰伦 晴天",
    bvid: str = "BV_test",
    title: str = "晴天",
    artist: str = "周杰伦",
) -> dict:
    audio = tmp_path / f"{bvid}.m4a"
    audio.write_bytes(b"fake audio")
    music._cache.store(query, {
        "bvid": bvid,
        "title": title,
        "artist": artist,
        "bpm": 120,
        "duration_s": 30,
        "beat_times": [0.0, 0.5],
        "local_path": str(audio),
    })
    return music._cache.lookup(query)


# ===================================================================
# _ctml_stem — name → file stem
# ===================================================================

class TestCtmlStem:
    def test_keeps_chinese(self):
        assert _ctml_stem("晴天") == "晴天"

    def test_strips_extension(self):
        assert _ctml_stem("晴天.ctml") == "晴天"
        assert _ctml_stem("晴天.CTML") == "晴天"

    def test_sanitizes_path_separators(self):
        assert _ctml_stem("a/b c") == "a_b_c"
        assert "/" not in _ctml_stem("../../etc/passwd")

    def test_keeps_dash_and_underscore(self):
        assert _ctml_stem("side-to-side_v2") == "side-to-side_v2"

    def test_empty_falls_back(self):
        assert _ctml_stem("") == "dance"
        assert _ctml_stem("   ") == "dance"
        assert _ctml_stem("...") == "dance"


# ===================================================================
# SongCache — path-addressed choreography field
# ===================================================================

class TestSongCache:
    @pytest.fixture
    def cache(self, tmp_path):
        return SongCache(tmp_path / "music_cache")

    def test_empty_cache_returns_none(self, cache):
        assert cache.lookup("anything") is None
        assert cache.get_all_ready() == []

    def test_store_and_lookup(self, cache, tmp_path):
        audio = tmp_path / "test.m4a"
        audio.write_bytes(b"fake audio")
        entry = {
            "bvid": "BV1xx411c7mD",
            "title": "晴天",
            "artist": "周杰伦",
            "bpm": 120,
            "duration_s": 269,
            "beat_times": [0.0, 0.5, 1.0],
            "local_path": str(audio),
        }
        cache.store("周杰伦 晴天", entry)
        assert cache.lookup("周杰伦 晴天") == entry

    def test_lookup_returns_none_when_file_missing(self, cache):
        cache.store("gone", {
            "bvid": "BV1xx",
            "title": "gone",
            "artist": "Someone",
            "local_path": "/nonexistent/file.m4a",
        })
        assert cache.lookup("gone") is None

    def test_lookup_fallback_substring_match(self, cache, tmp_path):
        audio = tmp_path / "晴天.m4a"
        audio.write_bytes(b"fake audio")
        cache.store("周杰伦 晴天", {
            "bvid": "BV1xx",
            "title": "晴天",
            "artist": "周杰伦",
            "local_path": str(audio),
        })
        result = cache.lookup("晴天")
        assert result is not None
        assert result["title"] == "晴天"

    def test_persistence(self, tmp_path):
        d = tmp_path / "cache"
        audio = tmp_path / "test.m4a"
        audio.write_bytes(b"fake audio")
        cache1 = SongCache(d)
        cache1.store("test query", {
            "bvid": "BV1", "title": "test", "local_path": str(audio),
        })

        cache2 = SongCache(d)
        result = cache2.lookup("test query")
        assert result is not None
        assert result["title"] == "test"

    def test_lookup_by_bvid(self, cache, tmp_path):
        audio = tmp_path / "x.m4a"
        audio.write_bytes(b"fake audio")
        entry = {"bvid": "BV_special", "title": "special", "local_path": str(audio)}
        cache.store("query", entry)
        assert cache.lookup_by_bvid("BV_special") == entry
        assert cache.lookup_by_bvid("BV_nonexistent") is None

    # -- ctml_path field --------------------------------------------------

    def test_store_initializes_empty_ctml_path(self, cache, tmp_path):
        audio = tmp_path / "song.m4a"
        audio.write_bytes(b"fake audio")
        cache.store("q", {
            "bvid": "BV_new", "title": "new", "local_path": str(audio),
        })
        assert cache.lookup("q")["ctml_path"] == ""
        assert "macros" not in cache.lookup("q")

    def test_set_and_clear_ctml_path(self, cache, tmp_path):
        audio = tmp_path / "song.m4a"
        audio.write_bytes(b"fake audio")
        cache.store("q", {
            "bvid": "BV_bind", "title": "s", "local_path": str(audio),
        })

        cache.set_ctml_path("BV_bind", "/dances/晴天.ctml")
        assert cache.lookup("q")["ctml_path"] == "/dances/晴天.ctml"

        cache.clear_ctml_path("BV_bind")
        assert cache.lookup("q")["ctml_path"] == ""

    def test_set_ctml_path_nonexistent_bvid_noop(self, cache):
        cache.set_ctml_path("BV_ghost", "/dances/x.ctml")  # should not raise
        cache.clear_ctml_path("BV_ghost")                  # should not raise

    def test_store_preserves_existing_ctml_path(self, cache, tmp_path):
        audio = tmp_path / "song.m4a"
        audio.write_bytes(b"fake audio")
        cache.store("q", {
            "bvid": "BV_preserve", "title": "s", "local_path": str(audio),
        })
        cache.set_ctml_path("BV_preserve", "/dances/v1.ctml")

        # Re-store (simulating re-download) must not lose the binding.
        cache.store("q2", {
            "bvid": "BV_preserve", "title": "s updated", "local_path": str(audio),
        })
        result = cache.lookup("q2")
        assert result["ctml_path"] == "/dances/v1.ctml"
        assert result["title"] == "s updated"

    # -- one-time legacy `macros` migration -------------------------------

    def _write_legacy_index(self, cache_dir: Path, audio: Path, entries: dict) -> None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / "index.json").write_text(
            json.dumps({"index": entries, "queries": {}}, ensure_ascii=False),
            encoding="utf-8",
        )

    def test_legacy_macros_resolved_when_ctml_exists(self, tmp_path):
        cache_dir = tmp_path / "cache"
        dances = tmp_path / "dances"
        dances.mkdir(parents=True)
        (dances / "晴天.ctml").write_text("<a/>", encoding="utf-8")
        audio = tmp_path / "s.m4a"
        audio.write_bytes(b"x")
        self._write_legacy_index(cache_dir, audio, {
            "BV_old": {
                "bvid": "BV_old", "title": "晴天", "local_path": str(audio),
                "macros": ["晴天"],
            },
        })

        cache = SongCache(cache_dir, legacy_ctml_root=dances)
        entry = cache.lookup_by_bvid("BV_old")
        assert entry["ctml_path"] == str(dances / "晴天.ctml")
        assert "macros" not in entry
        # migration is persisted and idempotent
        on_disk = json.loads((cache_dir / "index.json").read_text(encoding="utf-8"))
        assert "macros" not in on_disk["index"]["BV_old"]
        assert SongCache(cache_dir, legacy_ctml_root=dances).lookup_by_bvid(
            "BV_old"
        )["ctml_path"] == str(dances / "晴天.ctml")

    def test_legacy_macros_dropped_when_unresolvable(self, tmp_path):
        cache_dir = tmp_path / "cache"
        dances = tmp_path / "dances"
        dances.mkdir(parents=True)
        audio = tmp_path / "s.m4a"
        audio.write_bytes(b"x")
        self._write_legacy_index(cache_dir, audio, {
            "BV_lost": {
                "bvid": "BV_lost", "title": "lost", "local_path": str(audio),
                "macros": ["不存在的舞"],
            },
        })

        cache = SongCache(cache_dir, legacy_ctml_root=dances)
        entry = cache.lookup_by_bvid("BV_lost")
        assert entry["ctml_path"] == ""
        assert "macros" not in entry

    def test_legacy_migration_skipped_without_root(self, tmp_path):
        cache_dir = tmp_path / "cache"
        audio = tmp_path / "s.m4a"
        audio.write_bytes(b"x")
        self._write_legacy_index(cache_dir, audio, {
            "BV_old": {
                "bvid": "BV_old", "title": "s", "local_path": str(audio),
                "macros": ["v1"],
            },
        })

        cache = SongCache(cache_dir)  # no legacy_ctml_root
        assert cache.lookup_by_bvid("BV_old")["ctml_path"] == ""


# ===================================================================
# Music._ctml_path — the single producer of the path
# ===================================================================

class TestCtmlPath:
    def test_returns_absolute_ctml_under_dances_dir(self, tmp_path):
        music = _make_music(tmp_path)
        path = Path(music._ctml_path("晴天"))
        assert path.is_absolute()
        assert path.parent == tmp_path / "dances"
        assert path.suffix == ".ctml"
        assert path.name == "晴天.ctml"

    def test_traversal_is_neutralized(self, tmp_path):
        music = _make_music(tmp_path)
        path = Path(music._ctml_path("../../etc/passwd"))
        assert path.parent == tmp_path / "dances"
        assert path.name == "etc_passwd.ctml"

    def test_defaults_to_cache_sibling(self, tmp_path):
        sound = MagicMock()
        music = Music(sound, MagicMock(), tmp_path / "cache")
        assert Path(music._ctml_path("v1")).parent == tmp_path / "dances"


# ===================================================================
# Music.play_music — both branches carry a copyable next step
# ===================================================================

class TestPlayMusic:
    @pytest.mark.asyncio
    async def test_not_in_cache(self, tmp_path):
        music = _make_music(tmp_path)
        result = await music.play_music("不存在的歌")
        assert isinstance(result, Observe)
        assert "不在缓存中" in str(result)

    @pytest.mark.asyncio
    async def test_without_choreography_hands_over_choreograph_call(self, tmp_path):
        music = _make_music(tmp_path)
        _store_song(music, tmp_path)

        result = await music.play_music("周杰伦 晴天")
        text = str(result)
        assert isinstance(result, Observe)
        assert "还没有编排舞蹈" in text
        assert "询问用户" in text
        assert _WEBVIEW_OPEN in text
        assert "body:choreograph" in text
        assert "从当前 mesh 通道树取身体别名" in text
        assert "run_ctml" not in text

    @pytest.mark.asyncio
    async def test_with_choreography_returns_exact_ctml_path(self, tmp_path):
        music = _make_music(tmp_path)
        entry = _store_song(music, tmp_path)
        ctml_path = music._ctml_path("晴天")
        Path(ctml_path).write_text('<sleep duration="1"/>', encoding="utf-8")
        music._cache.set_ctml_path(entry["bvid"], ctml_path)

        result = await music.play_music("周杰伦 晴天")
        text = str(result)
        assert ctml_path in text
        assert "Lynn 的 run_ctml" in text
        assert "<run_ctml" not in text

    @pytest.mark.asyncio
    async def test_stale_binding_falls_back_to_choreograph(self, tmp_path):
        music = _make_music(tmp_path)
        entry = _store_song(music, tmp_path)
        # bound path whose file no longer exists
        music._cache.set_ctml_path(entry["bvid"], str(tmp_path / "dances" / "gone.ctml"))

        result = await music.play_music("周杰伦 晴天")
        text = str(result)
        assert "body:choreograph" in text
        assert "run_ctml" not in text


# ===================================================================
# choreograph
# ===================================================================

class TestChoreograph:
    @pytest.mark.asyncio
    async def test_prompt_uses_b2_session_macro(self, tmp_path):
        music = _make_music(tmp_path)
        _store_song(music, tmp_path)

        result = await music.choreograph("周杰伦 晴天", "晴天")
        text = str(result)
        assert isinstance(result, Observe)
        assert "<macro_save label=" in text
        assert "<macro ref=" in text
        assert "<save_ctml" not in text
        assert "matrix.mesh.bodies_reachy_mini" not in text

    @pytest.mark.asyncio
    async def test_macro_does_not_bind_a_node_local_file(self, tmp_path):
        music = _make_music(tmp_path)
        _store_song(music, tmp_path)

        await music.choreograph("周杰伦 晴天", "晴天_v1")
        entry = music._cache.lookup("周杰伦 晴天")
        assert not entry.get("ctml_path")
        assert "macros" not in entry

    @pytest.mark.asyncio
    async def test_unknown_song_returns_observe(self, tmp_path):
        music = _make_music(tmp_path)
        result = await music.choreograph("不存在的歌", "v1")
        assert isinstance(result, Observe)
        assert "不在缓存中" in str(result)


# ===================================================================
# Music.context_messages
# ===================================================================

class TestMusicContextMessages:
    @pytest.mark.asyncio
    async def test_empty_when_nothing_playing(self, tmp_path):
        music = _make_music(tmp_path)
        assert await music.context_messages() == []

    @pytest.mark.asyncio
    async def test_shows_current_song(self, tmp_path):
        music = _make_music(tmp_path)
        music._current_song = {"title": "晴天", "artist": "周杰伦", "bpm": 120}
        msgs = await music.context_messages()
        assert len(msgs) == 1
        assert "晴天" in str(msgs[0])

    @pytest.mark.asyncio
    async def test_shows_bound_ctml_path(self, tmp_path):
        music = _make_music(tmp_path)
        ctml_path = music._ctml_path("晴天")
        Path(ctml_path).write_text("<a/>", encoding="utf-8")
        music._current_song = {
            "title": "晴天", "artist": "周杰伦", "bpm": 120,
            "ctml_path": ctml_path,
        }
        text = str((await music.context_messages())[0])
        assert "已编舞" in text
        assert ctml_path in text

    @pytest.mark.asyncio
    async def test_no_choreo_line_when_missing(self, tmp_path):
        music = _make_music(tmp_path)
        music._current_song = {
            "title": "晴天", "artist": "周杰伦", "bpm": 120,
            "ctml_path": str(tmp_path / "dances" / "gone.ctml"),
        }
        text = str((await music.context_messages())[0])
        assert "已编舞" not in text

    @pytest.mark.asyncio
    async def test_shows_download_states(self, tmp_path):
        music = _make_music(tmp_path)
        music._downloads = {
            "query1": {"state": "downloading", "error": None},
            "query2": {"state": "ready", "error": None},
            "query3": {"state": "failed", "error": "网络错误"},
        }
        text = str((await music.context_messages())[0])
        assert "下载中" in text
        assert "已就绪" in text
        assert "下载失败" in text


# ===================================================================
# Music._strip_html
# ===================================================================

class TestStripHtml:
    def test_removes_tags(self):
        assert Music._strip_html('<em class="keyword">晴天</em>') == "晴天"

    def test_passthrough_plain_text(self):
        assert Music._strip_html("晴天 - 周杰伦") == "晴天 - 周杰伦"


# ===================================================================
# Integration: download / play flow
# ===================================================================

class TestMusicIntegration:
    @pytest.mark.asyncio
    async def test_download_music_cache_hit(self, tmp_path):
        music = _make_music(tmp_path)
        _store_song(music, tmp_path, query="周杰伦 晴天")

        result = await music.download_music("周杰伦 晴天")
        assert isinstance(result, Observe)
        assert "已在缓存中" in str(result)

    @pytest.mark.asyncio
    async def test_download_music_starts_background_task(self, tmp_path, monkeypatch):
        music = _make_music(tmp_path)

        created = []

        def fake_create_task(coro):
            created.append(coro)
            coro.close()  # don't actually run the background download; only verify dispatch

        monkeypatch.setattr("reachy_node.components.music.CommandUtil.create_task", fake_create_task)

        result = await music.download_music("新歌")
        assert isinstance(result, Observe)
        assert "开始下载" in str(result)
        assert len(created) == 1


# ===================================================================
# groove_state — the copy the groove screen reads (passive surface)
# ===================================================================

class _PlayerStatus:
    def __init__(self, state="playing", position_s=0.0, duration_s=None):
        self.state = state
        self.position_s = position_s
        self.duration_s = duration_s


class TestGrooveState:
    def _music_with_status(self, tmp_path, status):
        music = _make_music(tmp_path)
        music._sound.playback_status = lambda: status
        return music

    def test_idle_when_nothing_loaded(self, tmp_path):
        music = self._music_with_status(tmp_path, _PlayerStatus(state="idle"))
        state = music.groove_state()
        assert state["playing"] is False
        assert state["title"] == ""
        assert state["beat_index"] == -1
        assert state["beat_in_bar"] == -1

    def test_playing_song_reports_beat_position(self, tmp_path):
        music = self._music_with_status(
            tmp_path, _PlayerStatus(state="playing", position_s=1.2)
        )
        music._current_song = {
            "bvid": "BV_x", "title": "晴天", "artist": "周杰伦",
            "bpm": 120, "duration_s": 269.0,
            "beat_times": [0.0, 0.5, 1.0, 1.5, 2.0],
        }
        state = music.groove_state()
        assert state["playing"] is True
        assert state["title"] == "晴天"
        assert state["bpm"] == 120
        assert state["position_s"] == 1.2
        assert state["duration_s"] == 269.0
        assert state["beat_index"] == 2
        assert state["since_beat"] == pytest.approx(0.2, abs=1e-3)
        assert state["next_beat_in"] == pytest.approx(0.3, abs=1e-3)

    def test_paused_is_not_playing(self, tmp_path):
        music = self._music_with_status(
            tmp_path, _PlayerStatus(state="paused", position_s=30.0)
        )
        music._current_song = {
            "bvid": "BV_x", "title": "t", "artist": "a",
            "bpm": 100, "duration_s": 60.0, "beat_times": [0.0, 0.6],
        }
        state = music.groove_state()
        assert state["playing"] is False
        assert state["state"] == "paused"  # the page shows "paused" based on this

    def test_duration_falls_back_to_player(self, tmp_path):
        music = self._music_with_status(
            tmp_path, _PlayerStatus(state="playing", position_s=1.0, duration_s=42.0)
        )
        music._current_song = {"bvid": "BV_x", "title": "t", "artist": "a",
                               "bpm": 100, "beat_times": [0.0]}
        assert music.groove_state()["duration_s"] == 42.0

    def test_status_failure_degrades_to_idle(self, tmp_path):
        music = _make_music(tmp_path)

        def boom():
            raise RuntimeError("player gone")

        music._sound.playback_status = boom
        music._current_song = {"bvid": "BV_x", "title": "t", "artist": "a",
                               "bpm": 100, "beat_times": [0.0, 0.5]}
        state = music.groove_state()
        assert state["playing"] is False
        assert state["state"] == "idle"
        assert state["beat_index"] == -1  # if position is unavailable, treat as no beat yet

    def test_non_numeric_position_degrades_to_zero(self, tmp_path):
        class _BadStatus:
            state = "playing"
            position_s = "wat"      # dirty value from the player: must not fail the whole frame
            duration_s = None

        music = self._music_with_status(tmp_path, _BadStatus())
        music._current_song = {"bvid": "BV_x", "title": "t", "artist": "a",
                               "bpm": 100, "beat_times": [0.0, 0.5]}
        state = music.groove_state()
        assert state["position_s"] == 0.0
        assert state["duration_s"] == 0.0

    def test_real_sound_boundary_reports_playing(self, tmp_path):
        """Regression: `Sound.playback_status()` once omitted the call parentheses.

        The bound method obtained had no state/position_s attributes → groove_state always
        degraded to idle/0, so the page's bars didn't move and the progress bar didn't advance.
        This pins the "Sound → player" boundary with a **real Sound + fake player** (the
        music-side tests all mock it out, so they can't catch this).
        """
        class _FakePlayer:
            _on_finish = None

            def __init__(self):
                self._status = AudioPlaybackStatus(
                    state="playing", position_s=9.5, duration_s=269.0
                )

            def status(self):
                return self._status

        sound = Sound(MagicMock(), _FakePlayer(), MagicMock(), MagicMock())
        music = Music(sound, MagicMock(), tmp_path / "cache",
                      dances_dir=tmp_path / "dances")
        music._current_song = {
            "bvid": "BV_x", "title": "晴天", "artist": "周杰伦",
            "bpm": 137, "duration_s": 269.0,
            "beat_times": [0.0, 0.438, 0.876],
        }

        state = music.groove_state()
        assert state["state"] == "playing"
        assert state["playing"] is True
        assert state["position_s"] == 9.5
        assert state["duration_s"] == 269.0


# ===================================================================
# pause / resume
# ===================================================================

class TestPauseResumeSimple:
    @pytest.mark.asyncio
    async def test_pause_only_pauses_audio(self, tmp_path):
        music = _make_music(tmp_path)
        music._sound.pause_sound = AsyncMock()
        await music.pause_music()
        music._sound.pause_sound.assert_called_once()

    @pytest.mark.asyncio
    async def test_resume_only_resumes_audio(self, tmp_path):
        music = _make_music(tmp_path)
        music._sound.resume_sound = AsyncMock()
        await music.resume_music()
        music._sound.resume_sound.assert_called_once()
