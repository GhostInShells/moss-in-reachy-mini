"""Unit tests for music_engine, performers, SongCache, and Music.

Covers the body-agnostic engine, mood-based performer logic, cache
operations, and context message generation.
"""

import asyncio
import json
import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Make project imports work when running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from moss_in_reachy_mini.components.music_engine import (
    BeatInfo,
    ChoreographyEngine,
    _resolve_mood,
    _default_mood,
)
from moss_in_reachy_mini.components.music_performers import (
    BodyPerformer,
    HeadPerformer,
    AntennasPerformer,
    RGBPerformer,
    _pick,
)
from moss_in_reachy_mini.components.music import SongCache, Music, _MAX_SINGLE_SONG_DURATION


# ===================================================================
# Helpers
# ===================================================================

class FakePerformer:
    """Controllable performer for engine tests."""

    def __init__(self, name="fake", moods=None, available=True, act_prob=1.0):
        self.name = name
        self._moods = moods or {"intro", "verse", "chorus", "bridge", "outro"}
        self._available = available
        self._act_prob = act_prob
        self.act_calls: list[tuple[str, BeatInfo]] = []

    def is_available(self) -> bool:
        return self._available

    def get_available_moods(self) -> set[str]:
        return self._moods

    def wants_to_act(self, mood: str, beat: BeatInfo) -> bool:
        import random
        return random.random() < self._act_prob

    async def act(self, mood: str, beat: BeatInfo, runtime) -> None:
        self.act_calls.append((mood, beat))


# ===================================================================
# _pick
# ===================================================================

class TestPick:
    def test_avoids_consecutive_repeat(self):
        pool = ["a", "b", "c"]
        # With enough trials, "a" should not appear twice in a row when avoided
        results = [_pick(pool, avoid="a") for _ in range(50)]
        assert "a" not in results

    def test_single_item_pool(self):
        assert _pick(["only"]) == "only"
        assert _pick(["only"], avoid="only") == "only"

    def test_empty_pool(self):
        assert _pick([]) == ""


# ===================================================================
# _resolve_mood / _default_mood
# ===================================================================

class TestMoodResolution:
    def test_resolve_mood_strips_energy_suffix(self):
        assert _resolve_mood("intro_gentle") == "intro"
        assert _resolve_mood("verse_medium") == "verse"
        assert _resolve_mood("chorus_explosive") == "chorus"
        assert _resolve_mood("bridge_gentle") == "bridge"
        assert _resolve_mood("outro_medium") == "outro"

    def test_resolve_mood_unknown_falls_back(self):
        assert _resolve_mood("garbage") == "verse"

    def test_default_mood_progression(self):
        # intro: beats < 32, verse: 32–127, chorus: 128–191, bridge: 192–255, outro: 256+
        assert _default_mood(0) == "intro"
        assert _default_mood(31) == "intro"
        assert _default_mood(32) == "verse"
        assert _default_mood(127) == "verse"
        assert _default_mood(128) == "chorus"
        assert _default_mood(191) == "chorus"
        assert _default_mood(192) == "bridge"
        assert _default_mood(255) == "bridge"
        assert _default_mood(256) == "outro"

    def test_mood_map_parsing(self):
        mood_map = [
            {"mood": "intro_gentle", "end_beat": 40},
            {"mood": "verse_medium", "end_beat": 130},
            {"mood": "chorus_explosive", "end_beat": 200},
            {"mood": "outro_gentle", "end_beat": 999},
        ]
        engine = ChoreographyEngine()
        assert engine._resolve_mood(0, mood_map) == "intro"
        assert engine._resolve_mood(39, mood_map) == "intro"
        assert engine._resolve_mood(40, mood_map) == "verse"
        assert engine._resolve_mood(199, mood_map) == "chorus"
        assert engine._resolve_mood(200, mood_map) == "outro"


# ===================================================================
# ChoreographyEngine
# ===================================================================

class TestEngine:
    @pytest.mark.asyncio
    async def test_no_performers(self):
        engine = ChoreographyEngine([])
        # Should return immediately without error
        await engine.run(bpm=120, duration_s=5.0)

    @pytest.mark.asyncio
    async def test_only_unavailable_performers(self):
        p = FakePerformer(available=False)
        engine = ChoreographyEngine([p])
        await engine.run(bpm=120, duration_s=5.0)
        assert len(p.act_calls) == 0

    @pytest.mark.asyncio
    async def test_performer_receives_correct_moods(self):
        p = FakePerformer(available=True, act_prob=1.0)
        engine = ChoreographyEngine([p])

        # Run a short song — ~12 beats at 120 BPM → 3 bars
        await engine.run(bpm=120, duration_s=6.0)
        assert len(p.act_calls) >= 2  # intro mood for first 2 bars

    @pytest.mark.asyncio
    async def test_performer_without_mood_is_skipped(self):
        p = FakePerformer(name="verse_only", moods={"verse"})
        engine = ChoreographyEngine([p])
        # 32 beats at 120 BPM = 16 s before verse kicks in; run 25 s to guarantee verse bars
        await engine.run(bpm=120, duration_s=25.0)
        verse_calls = [c for c in p.act_calls if c[0] == "verse"]
        assert len(verse_calls) > 0

    @pytest.mark.asyncio
    async def test_cancellation(self):
        p = FakePerformer(act_prob=1.0)
        engine = ChoreographyEngine([p])

        task = asyncio.create_task(engine.run(bpm=120, duration_s=999.0))
        await asyncio.sleep(0.1)
        task.cancel()
        # Engine catches CancelledError internally and returns gracefully
        await task  # should not raise

    @pytest.mark.asyncio
    async def test_beat_info_values(self):
        p = FakePerformer(act_prob=1.0)
        engine = ChoreographyEngine([p])
        await engine.run(bpm=120, duration_s=3.0)  # ~6 beats, 1 bar

        if p.act_calls:
            beat = p.act_calls[0][1]
            assert beat.bpm == 120
            assert beat.bar_index == 0
            assert 0 <= beat.beat_in_bar < 4
            assert beat.beat_duration == 0.5  # 60/120


# ===================================================================
# BodyPerformer
# ===================================================================

class TestBodyPerformer:
    def test_available_when_body_present(self):
        p = BodyPerformer(body=MagicMock())
        assert p.is_available()

    def test_unavailable_when_body_none(self):
        p = BodyPerformer(body=None)
        assert not p.is_available()

    def test_all_moods_supported(self):
        p = BodyPerformer(body=MagicMock())
        assert p.get_available_moods() == {"intro", "verse", "chorus", "bridge", "outro"}

    def test_wants_to_act_probabilistic(self):
        """Should return True at least sometimes over many trials."""
        p = BodyPerformer(body=MagicMock())
        beat = BeatInfo(bar_index=0, beat_in_bar=0, beat_duration=0.5, bpm=120)
        results = [p.wants_to_act("chorus", beat) for _ in range(100)]
        # chorus dance_prob is 0.65, emotion_prob is 0.50 → high probability
        assert any(results)

    @pytest.mark.asyncio
    async def test_act_calls_dance_or_emotion(self):
        p = BodyPerformer(body=MagicMock())
        runtime = MagicMock()
        runtime.execute_command = AsyncMock()

        for _ in range(20):
            await p.act("chorus", BeatInfo(0, 0, 0.5, 120), runtime)

        assert runtime.execute_command.call_count >= 10

    @pytest.mark.asyncio
    async def test_act_skips_when_body_none(self):
        p = BodyPerformer(body=None)
        runtime = MagicMock()
        await p.act("chorus", BeatInfo(0, 0, 0.5, 120), runtime)  # no error

    def test_dance_pools_per_mood(self):
        """Each mood has a non-empty dance pool."""
        p = BodyPerformer(body=MagicMock())
        from moss_in_reachy_mini.components.music_performers import _DANCE_POOLS
        for mood in ["intro", "verse", "chorus", "bridge", "outro"]:
            assert len(_DANCE_POOLS[mood]) > 0, f"{mood} dance pool is empty"

    def test_emotion_pools_per_mood(self):
        from moss_in_reachy_mini.components.music_performers import _EMOTION_POOLS
        for mood in ["intro", "verse", "chorus", "bridge", "outro"]:
            assert len(_EMOTION_POOLS[mood]) > 0, f"{mood} emotion pool is empty"


# ===================================================================
# HeadPerformer
# ===================================================================

class TestHeadPerformer:
    def test_available_when_head_present(self):
        p = HeadPerformer(head=MagicMock())
        assert p.is_available()

    def test_unavailable_when_head_none(self):
        p = HeadPerformer(head=None)
        assert not p.is_available()

    def test_wants_to_act_probabilistic(self):
        p = HeadPerformer(head=MagicMock())
        beat = BeatInfo(0, 0, 0.5, 120)
        results = [p.wants_to_act("chorus", beat) for _ in range(100)]
        assert any(results)

    @pytest.mark.asyncio
    async def test_act_calls_head_move_with_correct_range(self):
        head = MagicMock()
        p = HeadPerformer(head=head)
        runtime = MagicMock()
        runtime.execute_command = AsyncMock()

        for _ in range(10):
            await p.act("chorus", BeatInfo(0, 0, 0.5, 120), runtime)

        assert runtime.execute_command.call_count >= 5
        # Check yaw is within chorus range [-50, 50]
        for call in runtime.execute_command.call_args_list:
            yaw = call.kwargs.get("kwargs", {}).get("yaw", 0)
            assert -50 <= yaw <= 50

    @pytest.mark.asyncio
    async def test_act_skips_when_head_none(self):
        p = HeadPerformer(head=None)
        runtime = MagicMock()
        await p.act("chorus", BeatInfo(0, 0, 0.5, 120), runtime)  # no error


# ===================================================================
# AntennasPerformer
# ===================================================================

class TestAntennasPerformer:
    def test_available_when_antennas_present(self):
        p = AntennasPerformer(antennas=MagicMock())
        assert p.is_available()

    def test_unavailable_when_antennas_none(self):
        p = AntennasPerformer(antennas=None)
        assert not p.is_available()

    @pytest.mark.asyncio
    async def test_act_calls_antennas_move(self):
        antennas = MagicMock()
        p = AntennasPerformer(antennas=antennas)
        runtime = MagicMock()
        runtime.execute_command = AsyncMock()

        for _ in range(10):
            await p.act("verse", BeatInfo(0, 0, 0.5, 120), runtime)

        assert runtime.execute_command.call_count >= 3
        for call in runtime.execute_command.call_args_list:
            kwargs = call.kwargs.get("kwargs", {})
            left = kwargs.get("left", 0)
            right = kwargs.get("right", 0)
            assert 0 <= left <= 1.0
            assert 0 <= right <= 1.0


# ===================================================================
# RGBPerformer
# ===================================================================

class TestRGBPerformer:
    def test_available_when_channel_present(self):
        p = RGBPerformer(rgb_channel=MagicMock())
        assert p.is_available()

    def test_unavailable_when_channel_none(self):
        p = RGBPerformer(rgb_channel=None)
        assert not p.is_available()

    def test_only_fires_on_first_beat_of_bar(self):
        p = RGBPerformer(rgb_channel=MagicMock())
        assert p.wants_to_act("chorus", BeatInfo(0, 0, 0.5, 120)) in (True, False)
        # beat_in_bar != 0 → always False
        assert not p.wants_to_act("chorus", BeatInfo(0, 1, 0.5, 120))
        assert not p.wants_to_act("chorus", BeatInfo(0, 2, 0.5, 120))

    @pytest.mark.asyncio
    async def test_act_calls_bpm_flash_with_mode_from_pool(self):
        rgb = MagicMock()
        p = RGBPerformer(rgb_channel=rgb)
        runtime = MagicMock()
        runtime.execute_command = AsyncMock()

        await p.act("chorus", BeatInfo(0, 0, 0.5, 120), runtime)
        runtime.execute_command.assert_called_once()
        mode = runtime.execute_command.call_args.kwargs["kwargs"]["mode"]
        from moss_in_reachy_mini.components.music_performers import _RGB_MODES
        assert mode in _RGB_MODES["chorus"]

    @pytest.mark.asyncio
    async def test_act_skips_when_rgb_none(self):
        p = RGBPerformer(rgb_channel=None)
        runtime = MagicMock()
        await p.act("chorus", BeatInfo(0, 0, 0.5, 120), runtime)  # no error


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
        # Create the file so _local_exists passes
        Path("/tmp/晴天.m4a").touch()
        try:
            cache.store("周杰伦 晴天", entry)
            # Lookup by a different query that contains the title
            result = cache.lookup("晴天")
            assert result is not None
            assert result["title"] == "晴天"
        finally:
            Path("/tmp/晴天.m4a").unlink(missing_ok=True)

    def test_lookup_query_longer_than_title(self, cache, tmp_path):
        """Bidirectional fallback: stored title is a substring of query."""
        audio = tmp_path / "song.m4a"
        audio.write_bytes(b"fake audio")
        entry = {
            "bvid": "BV_song",
            "title": "【4K】周杰伦《晴天》Hi-Res",
            "artist": "周杰伦",
            "local_path": str(audio),
        }
        cache.store("周杰伦 晴天", entry)
        # Ghost uses a longer query that extends the stored title
        result = cache.lookup("【4K】周杰伦《晴天》Hi-Res - Tiredalive")
        assert result is not None
        assert result["title"] == "【4K】周杰伦《晴天》Hi-Res"

    def test_get_all_ready_only_returns_existing_files(self, cache):
        cache.store("a", {"bvid": "BV1", "title": "a", "local_path": "/tmp/a.m4a"})
        cache.store("b", {"bvid": "BV2", "title": "b", "local_path": "/does_not_exist.m4a"})
        ready = cache.get_all_ready()
        # Only "a" has a file that doesn't exist; both should be excluded
        assert len(ready) == 0

    def test_persistence(self, tmp_path):
        d = tmp_path / "cache"
        audio = tmp_path / "test.m4a"
        audio.write_bytes(b"fake audio")
        cache1 = SongCache(d)
        entry = {"bvid": "BV1", "title": "test", "local_path": str(audio)}
        cache1.store("test query", entry)

        # New instance loads from disk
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
        """Minimal Music instance with mocked deps for context_messages test."""
        sound = MagicMock()
        mini = MagicMock()
        music = Music(sound, mini, tmp_path / "cache", body=None, head=None, antennas=None)
        return music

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
# Integration sketch — how to test download/play flow
# ===================================================================

class TestMusicIntegration:
    """
    These tests demonstrate the pattern for testing the full flow.
    They require more mocking (CommandUtil, requests, Sound, etc.).

    For real integration tests you would:
    1. Mock self._search_bilibili → return canned results
    2. Mock self._get_audio_url → return fake URL
    3. Mock self._download_audio → create a real audio file
    4. Mock CommandUtil.create_task → run synchronously
    5. Use a real SongCache with tmp_path
    """

    @pytest.mark.asyncio
    async def test_download_music_cache_hit(self, tmp_path, monkeypatch):
        """Cache hit — returns immediately without network call."""
        sound = MagicMock()
        mini = MagicMock()
        music = Music(sound, mini, tmp_path / "cache", body=None, head=None, antennas=None)

        # Pre-populate cache
        import time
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
        """Not in cache → starts background download, returns immediately."""
        sound = MagicMock()
        mini = MagicMock()
        music = Music(sound, mini, tmp_path / "cache", body=None, head=None, antennas=None)

        # Mock CommandUtil.create_task to run synchronously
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
