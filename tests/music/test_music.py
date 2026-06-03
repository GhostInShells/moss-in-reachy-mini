"""Unit tests for Music component: auto choreography, SongCache, context messages.

Covers the inline dance/emotion/head/antennas/rgb pools, mood-based
action selection, cache operations, and download/play flow.
"""

import asyncio
import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Make project imports work when running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from moss_in_reachy_mini.components.music import (
    SongCache,
    Music,
    _pick,
    _resolve_mood,
    _DANCE_POOLS,
    _EMOTION_POOLS,
    _HEAD_RANGES,
    _ANTENNAS_RANGES,
    _RGB_MODES,
)


# ===================================================================
# Helpers
# ===================================================================


# ===================================================================
# _pick
# ===================================================================

class TestPick:
    def test_avoids_consecutive_repeat(self):
        pool = ["a", "b", "c"]
        results = [_pick(pool, avoid="a") for _ in range(50)]
        assert "a" not in results

    def test_single_item_pool(self):
        assert _pick(["only"]) == "only"
        assert _pick(["only"], avoid="only") == "only"

    def test_empty_pool(self):
        assert _pick([]) == ""


# ===================================================================
# _resolve_mood
# ===================================================================

class TestMoodResolution:
    def test_resolve_mood_progression(self):
        # intro: beats < 32, verse: 32–127, chorus: 128–191, bridge: 192–255, outro: 256+
        assert _resolve_mood(0) == "intro"
        assert _resolve_mood(31) == "intro"
        assert _resolve_mood(32) == "verse"
        assert _resolve_mood(127) == "verse"
        assert _resolve_mood(128) == "chorus"
        assert _resolve_mood(191) == "chorus"
        assert _resolve_mood(192) == "bridge"
        assert _resolve_mood(255) == "bridge"
        assert _resolve_mood(256) == "outro"


# ===================================================================
# Dance / emotion / head / antenas / rgb pools
# ===================================================================

class TestPools:
    def test_dance_pools_per_mood(self):
        for mood in ["intro", "verse", "chorus", "bridge", "outro"]:
            assert len(_DANCE_POOLS[mood]) > 0, f"{mood} dance pool is empty"

    def test_emotion_pools_per_mood(self):
        for mood in ["intro", "verse", "chorus", "bridge", "outro"]:
            assert len(_EMOTION_POOLS[mood]) > 0, f"{mood} emotion pool is empty"

    def test_head_ranges_well_formed(self):
        for mood in ["intro", "verse", "chorus", "bridge", "outro"]:
            r = _HEAD_RANGES[mood]
            assert r["yaw"][0] < r["yaw"][1]
            assert r["pitch"][0] < r["pitch"][1]

    def test_antennas_ranges_in_0_1(self):
        for mood in ["intro", "verse", "chorus", "bridge", "outro"]:
            r = _ANTENNAS_RANGES[mood]
            assert 0 <= r["left"][0] <= 1.0
            assert 0 <= r["left"][1] <= 1.0
            assert 0 <= r["right"][0] <= 1.0
            assert 0 <= r["right"][1] <= 1.0

    def test_rgb_modes_well_formed(self):
        for mood in ["intro", "verse", "chorus", "bridge", "outro"]:
            assert len(_RGB_MODES[mood]) > 0, f"{mood} RGB modes empty"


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
# Auto choreography (inline, no engine/performer abstraction)
# ===================================================================

class TestAutoChoreography:
    def _make_music(self, tmp_path):
        sound = MagicMock()
        mini = MagicMock()
        return Music(sound, mini, tmp_path / "cache", body=MagicMock(), head=MagicMock(),
                     antennas=MagicMock(), rgb=MagicMock())

    @pytest.mark.asyncio
    async def test_loop_stops_when_current_song_cleared(self, tmp_path):
        music = self._make_music(tmp_path)
        runtime = MagicMock()
        runtime.execute_command = AsyncMock()

        music._current_song = {"title": "test", "artist": "test", "bpm": 120, "duration_s": 999}
        task = asyncio.create_task(music._auto_choreography(120, 999, runtime))
        await asyncio.sleep(0.1)
        music._current_song = None  # simulate stop
        await task
        # Should exit cleanly

    @pytest.mark.asyncio
    async def test_stops_at_end_of_duration(self, tmp_path):
        music = self._make_music(tmp_path)
        runtime = MagicMock()
        runtime.execute_command = AsyncMock()

        music._current_song = {"title": "test", "artist": "test", "bpm": 600, "duration_s": 0.2}
        # At 600 BPM, beat_dur = 0.1, bar_dur = 0.4, total_beats = 2 → 0 bars
        await music._auto_choreography(600, 0.2, runtime)
        # executor may or may not be called depending on timing

    @pytest.mark.asyncio
    async def test_calls_execute_commands(self, tmp_path):
        music = self._make_music(tmp_path)
        runtime = MagicMock()
        runtime.execute_command = AsyncMock()

        music._current_song = {"title": "test", "artist": "test", "bpm": 300, "duration_s": 5}
        # 300 BPM: beat_dur = 0.2, bar_dur = 0.8, total_beats = 25 → 6 bars
        task = asyncio.create_task(music._auto_choreography(300, 5, runtime))
        await asyncio.sleep(2.0)
        music._current_song = None
        await task
        assert runtime.execute_command.call_count > 0

    @pytest.mark.asyncio
    async def test_cancel_stops_gracefully(self, tmp_path):
        music = self._make_music(tmp_path)
        runtime = MagicMock()
        runtime.execute_command = AsyncMock()

        music._current_song = {"title": "test", "artist": "test", "bpm": 120, "duration_s": 999}
        task = asyncio.create_task(music._auto_choreography(120, 999, runtime))
        await asyncio.sleep(0.2)
        task.cancel()
        await task  # should not raise


# ===================================================================
# Music.context_messages
# ===================================================================

class TestMusicContextMessages:
    def _make_music(self, tmp_path):
        sound = MagicMock()
        mini = MagicMock()
        return Music(sound, mini, tmp_path / "cache", body=None, head=None, antennas=None)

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
        music = Music(sound, mini, tmp_path / "cache", body=None, head=None, antennas=None)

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
        assert "已在缓存中" in result

    @pytest.mark.asyncio
    async def test_download_music_starts_background_task(self, tmp_path, monkeypatch):
        sound = MagicMock()
        mini = MagicMock()
        music = Music(sound, mini, tmp_path / "cache", body=None, head=None, antennas=None)

        tasks_created = []
        def fake_create_task(coro):
            tasks_created.append(coro)

        monkeypatch.setattr(
            "moss_in_reachy_mini.components.music.CommandUtil.create_task",
            fake_create_task,
        )

        result = await music.download_music("新歌")
        assert "已开始搜索" in result
        assert len(tasks_created) == 1

    @pytest.mark.asyncio
    async def test_play_music_not_in_cache(self, tmp_path):
        sound = MagicMock()
        mini = MagicMock()
        music = Music(sound, mini, tmp_path / "cache", body=None, head=None, antennas=None)

        result = await music.play_music("不存在的歌")
        assert "不在缓存中" in str(result)
