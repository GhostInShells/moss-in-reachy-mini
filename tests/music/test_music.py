"""Unit tests for Music component: SongCache, macro support, context messages,
choreograph, and download/play flow."""

import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from ghoshell_moss import Observe

# Make project imports work when running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from moss_in_reachy_mini.components.music import (
    SongCache,
    Music,
)


# ===================================================================
# SongCache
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
        entry = {
            "bvid": "BV1xx",
            "title": "gone",
            "artist": "Someone",
            "local_path": "/nonexistent/file.m4a",
        }
        cache.store("gone", entry)
        assert cache.lookup("gone") is None

    def test_lookup_fallback_substring_match(self, cache):
        entry = {
            "bvid": "BV1xx",
            "title": "晴天",
            "artist": "周杰伦",
            "local_path": "/tmp/晴天.m4a",
        }
        Path("/tmp/晴天.m4a").touch()
        try:
            cache.store("周杰伦 晴天", entry)
            result = cache.lookup("晴天")
            assert result is not None
            assert result["title"] == "晴天"
        finally:
            Path("/tmp/晴天.m4a").unlink(missing_ok=True)

    def test_lookup_query_longer_than_title(self, cache, tmp_path):
        audio = tmp_path / "song.m4a"
        audio.write_bytes(b"fake audio")
        entry = {
            "bvid": "BV_song",
            "title": "【4K】周杰伦《晴天》Hi-Res",
            "artist": "周杰伦",
            "local_path": str(audio),
        }
        cache.store("周杰伦 晴天", entry)
        result = cache.lookup("【4K】周杰伦《晴天》Hi-Res - Tiredalive")
        assert result is not None
        assert result["title"] == "【4K】周杰伦《晴天》Hi-Res"

    def test_get_all_ready_only_returns_existing_files(self, cache):
        cache.store("a", {"bvid": "BV1", "title": "a", "local_path": "/tmp/a.m4a"})
        cache.store("b", {"bvid": "BV2", "title": "b", "local_path": "/does_not_exist.m4a"})
        ready = cache.get_all_ready()
        assert len(ready) == 0

    def test_persistence(self, tmp_path):
        d = tmp_path / "cache"
        audio = tmp_path / "test.m4a"
        audio.write_bytes(b"fake audio")
        cache1 = SongCache(d)
        entry = {"bvid": "BV1", "title": "test", "local_path": str(audio)}
        cache1.store("test query", entry)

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


# ===================================================================
# Music.context_messages
# ===================================================================

class TestMusicContextMessages:
    def _make_music(self, tmp_path):
        sound = MagicMock()
        mini = MagicMock()
        return Music(sound, mini, tmp_path / "cache")

    @pytest.mark.asyncio
    async def test_empty_when_nothing_playing(self, tmp_path):
        music = self._make_music(tmp_path)
        msgs = await music.context_messages()
        assert msgs == []

    @pytest.mark.asyncio
    async def test_shows_current_song(self, tmp_path):
        music = self._make_music(tmp_path)
        music._current_song = {"title": "晴天", "artist": "周杰伦", "bpm": 120}
        msgs = await music.context_messages()
        assert len(msgs) == 1
        assert "晴天" in str(msgs[0])

    @pytest.mark.asyncio
    async def test_shows_download_states(self, tmp_path):
        music = self._make_music(tmp_path)
        music._downloads = {
            "query1": {"state": "downloading", "error": None},
            "query2": {"state": "ready", "error": None},
            "query3": {"state": "failed", "error": "网络错误"},
        }
        msgs = await music.context_messages()
        text = str(msgs[0])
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
    async def test_download_music_cache_hit(self, tmp_path, monkeypatch):
        sound = MagicMock()
        mini = MagicMock()
        music = Music(sound, mini, tmp_path / "cache")

        audio_path = tmp_path / "test.m4a"
        audio_path.write_bytes(b"fake audio")
        music._cache.store("周杰伦 晴天", {
            "bvid": "BV1xx",
            "title": "晴天",
            "artist": "周杰伦",
            "bpm": 120,
            "duration_s": 269,
            "beat_times": [0.0, 0.5],
            "local_path": str(audio_path),
        })

        result = await music.download_music("周杰伦 晴天")
        assert isinstance(result, Observe)
        assert "已在缓存中" in str(result)

    @pytest.mark.asyncio
    async def test_download_music_starts_background_task(self, tmp_path, monkeypatch):
        sound = MagicMock()
        mini = MagicMock()
        music = Music(sound, mini, tmp_path / "cache")

        tasks_created = []
        def fake_create_task(coro):
            tasks_created.append(coro)

        monkeypatch.setattr(
            "moss_in_reachy_mini.components.music.CommandUtil.create_task",
            fake_create_task,
        )

        result = await music.download_music("新歌")
        assert isinstance(result, Observe)
        assert "已开始搜索" in str(result)
        assert len(tasks_created) == 1

    @pytest.mark.asyncio
    async def test_play_music_not_in_cache(self, tmp_path):
        sound = MagicMock()
        mini = MagicMock()
        music = Music(sound, mini, tmp_path / "cache")

        result = await music.play_music("不存在的歌")
        assert isinstance(result, Observe)
        assert "不在缓存中" in str(result)

    @pytest.mark.asyncio
    async def test_play_music_returns_string_not_observe(self, tmp_path):
        sound = MagicMock()
        sound.play_sound = AsyncMock()
        mini = MagicMock()
        music = Music(sound, mini, tmp_path / "cache")

        audio = tmp_path / "test.m4a"
        audio.write_bytes(b"fake audio")
        music._cache.store("test", {
            "bvid": "BV_test",
            "title": "测试", "artist": "test",
            "local_path": str(audio),
            "bpm": 120, "duration_s": 30, "beat_times": [0.0, 0.5],
        })

        # Fresh store() sets macros=[], so no choreography — returns Observe with prompt
        result = await music.play_music("test")
        assert isinstance(result, Observe)
        assert "编排" in str(result)
        assert music._choreo_task is None

    @pytest.mark.asyncio
    async def test_play_music_with_macros_returns_observe_with_hint(self, tmp_path):
        sound = MagicMock()
        sound.play_sound = AsyncMock()
        mini = MagicMock()
        music = Music(sound, mini, tmp_path / "cache")

        audio = tmp_path / "test.m4a"
        audio.write_bytes(b"fake audio")
        music._cache.store("test", {
            "bvid": "BV_test",
            "title": "测试", "artist": "test",
            "local_path": str(audio),
            "bpm": 120, "duration_s": 30, "beat_times": [0.0, 0.5],
        })
        music._cache.add_macro("BV_test", "dance_v1")

        result = await music.play_music("test")
        assert isinstance(result, Observe)
        assert "可用macro编舞名有" in str(result)
        assert "run_macro" in str(result)


# ===================================================================
# SongCache macros
# ===================================================================

class TestSongCacheMacros:
    @pytest.fixture
    def cache(self, tmp_path):
        return SongCache(tmp_path / "music_cache")

    def test_add_macro_persists(self, cache, tmp_path):
        audio = tmp_path / "song.m4a"
        audio.write_bytes(b"fake audio")
        entry = {
            "bvid": "BV_macro_test",
            "title": "song", "artist": "artist",
            "local_path": str(audio),
        }
        cache.store("query", entry)
        cache.add_macro("BV_macro_test", "dance_v1")
        result = cache.lookup("query")
        assert result["macros"] == ["dance_v1"]

    def test_add_macro_idempotent(self, cache, tmp_path):
        audio = tmp_path / "song.m4a"
        audio.write_bytes(b"fake audio")
        entry = {
            "bvid": "BV_dup", "title": "s", "artist": "a",
            "local_path": str(audio),
        }
        cache.store("q", entry)
        cache.add_macro("BV_dup", "v1")
        cache.add_macro("BV_dup", "v1")
        cache.add_macro("BV_dup", "v1")
        result = cache.lookup("q")
        assert result["macros"] == ["v1"]

    def test_add_macro_nonexistent_bvid_noop(self, cache):
        cache.add_macro("BV_ghost", "v1")
        assert cache.lookup_by_bvid("BV_ghost") is None

    def test_remove_macro_persists(self, cache, tmp_path):
        audio = tmp_path / "song.m4a"
        audio.write_bytes(b"fake audio")
        entry = {
            "bvid": "BV_rm", "title": "s", "artist": "a",
            "local_path": str(audio),
        }
        cache.store("q", entry)
        cache.add_macro("BV_rm", "v1")
        cache.add_macro("BV_rm", "v2")
        cache.remove_macro("BV_rm", "v1")
        result = cache.lookup("q")
        assert result["macros"] == ["v2"]

    def test_remove_macro_nonexistent_noop(self, cache):
        cache.remove_macro("BV_ghost", "v1")  # should not raise

    def test_store_preserves_existing_macros(self, cache, tmp_path):
        audio = tmp_path / "song.m4a"
        audio.write_bytes(b"fake audio")
        entry = {
            "bvid": "BV_preserve", "title": "s", "artist": "a",
            "local_path": str(audio),
        }
        cache.store("q", entry)
        cache.add_macro("BV_preserve", "v1")

        # Re-store (simulating re-download)
        new_entry = {
            "bvid": "BV_preserve", "title": "s updated", "artist": "a",
            "local_path": str(audio),
        }
        cache.store("q2", new_entry)
        result = cache.lookup("q2")
        assert result["macros"] == ["v1"]
        assert result["title"] == "s updated"

    def test_store_initializes_empty_macros(self, cache, tmp_path):
        audio = tmp_path / "song.m4a"
        audio.write_bytes(b"fake audio")
        entry = {
            "bvid": "BV_new", "title": "new", "artist": "a",
            "local_path": str(audio),
        }
        cache.store("q", entry)
        result = cache.lookup("q")
        assert result["macros"] == []

    def test_backward_compat_no_macros_field(self, cache, tmp_path):
        """Old index.json without macros field loads and auto-initializes."""
        audio = tmp_path / "old.m4a"
        audio.write_bytes(b"fake audio")
        cache._index["BV_old"] = {
            "bvid": "BV_old", "title": "old", "artist": "a",
            "local_path": str(audio),
        }
        cache._queries["old"] = "BV_old"
        cache._save()

        cache2 = SongCache(cache._dir)
        result = cache2.lookup("old")
        assert result is not None
        assert "macros" not in result  # old entry untouched
        # store() with setdefault adds macros on re-store
        cache2.store("old", result)
        assert cache2.lookup("old")["macros"] == []


# ===================================================================
# choreograph
# ===================================================================

class TestChoreograph:
    def _make_music(self, tmp_path):
        sound = MagicMock()
        mini = MagicMock()
        return Music(sound, mini, tmp_path / "cache")

    @pytest.mark.asyncio
    async def test_returns_prompt_for_cached_song(self, tmp_path):
        music = self._make_music(tmp_path)
        audio = tmp_path / "test.m4a"
        audio.write_bytes(b"fake audio")
        music._cache.store("周杰伦 晴天", {
            "bvid": "BV_choreo",
            "title": "晴天", "artist": "周杰伦",
            "bpm": 120, "duration_s": 269,
            "beat_times": [0.0, 0.5],
            "local_path": str(audio),
        })

        result = await music.choreograph("周杰伦 晴天", "晴天_v1")
        assert isinstance(result, Observe)
        assert "晴天" in str(result)
        assert "save_macro" in str(result)
        assert 'name="晴天_v1"' in str(result)

    @pytest.mark.asyncio
    async def test_pre_binds_macro_name(self, tmp_path):
        music = self._make_music(tmp_path)
        audio = tmp_path / "test.m4a"
        audio.write_bytes(b"fake audio")
        music._cache.store("test", {
            "bvid": "BV_bind",
            "title": "t", "artist": "a",
            "bpm": 100, "duration_s": 60,
            "beat_times": [0.0],
            "local_path": str(audio),
        })

        await music.choreograph("test", "my_dance")
        cached = music._cache.lookup("test")
        assert "my_dance" in cached["macros"]

    @pytest.mark.asyncio
    async def test_unknown_song_returns_observe(self, tmp_path):
        music = self._make_music(tmp_path)
        result = await music.choreograph("不存在的歌", "v1")
        assert isinstance(result, Observe)
        assert "不在缓存中" in str(result)


# ===================================================================
# context_messages macros
# ===================================================================

class TestContextMessagesMacros:
    def _make_music(self, tmp_path):
        sound = MagicMock()
        mini = MagicMock()
        return Music(sound, mini, tmp_path / "cache")

    @pytest.mark.asyncio
    async def test_shows_available_macros(self, tmp_path):
        music = self._make_music(tmp_path)
        music._current_song = {
            "title": "晴天", "artist": "周杰伦", "bpm": 120,
            "macros": ["晴天_v1", "晴天_slow"],
        }
        msgs = await music.context_messages()
        text = str(msgs[0])
        assert "可用舞蹈" in text
        assert "晴天_v1" in text
        assert "晴天_slow" in text

    @pytest.mark.asyncio
    async def test_no_macros_when_list_empty(self, tmp_path):
        music = self._make_music(tmp_path)
        music._current_song = {
            "title": "晴天", "artist": "周杰伦", "bpm": 120,
            "macros": [],
        }
        msgs = await music.context_messages()
        text = str(msgs[0])
        assert "可用舞蹈" not in text

    @pytest.mark.asyncio
    async def test_no_macros_when_key_missing(self, tmp_path):
        music = self._make_music(tmp_path)
        music._current_song = {
            "title": "晴天", "artist": "周杰伦", "bpm": 120,
        }
        msgs = await music.context_messages()
        text = str(msgs[0])
        assert "可用舞蹈" not in text


# ===================================================================
# pause / resume simplification
# ===================================================================

class TestPauseResumeSimple:
    def _make_music(self, tmp_path):
        sound = MagicMock()
        sound.pause_sound = AsyncMock()
        sound.resume_sound = AsyncMock()
        mini = MagicMock()
        return Music(sound, mini, tmp_path / "cache")

    @pytest.mark.asyncio
    async def test_pause_only_pauses_audio(self, tmp_path):
        music = self._make_music(tmp_path)
        await music.pause_music()
        music._sound.pause_sound.assert_called_once()

    @pytest.mark.asyncio
    async def test_resume_only_resumes_audio(self, tmp_path):
        music = self._make_music(tmp_path)
        await music.resume_music()
        music._sound.resume_sound.assert_called_once()
