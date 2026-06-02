"""Music search, download, playback with mood-based choreography.

Architecture
------------
download_music(query) — search + download + BPM analysis (background)
play_music(query)     — cache-only playback + choreography engine
context_messages()    — exposes download queue & ready songs to Ghost

All choreography commands flow through the Shell queue — never direct
hardware access.  Body modules are abstracted behind ChoreographyPerformer.
"""

import asyncio
import json
import logging
import os
import re
import time
from pathlib import Path

import av
import librosa
import numpy as np
import requests
from ghoshell_moss import Message, Text
from ghoshell_moss.core import CommandUtil
from ghoshell_moss.core.concepts.channel import ChannelCtx

from moss_in_reachy_mini.components.music_engine import ChoreographyEngine
from moss_in_reachy_mini.components.music_performers import (
    BodyPerformer,
    HeadPerformer,
    AntennasPerformer,
    RGBPerformer,
)

logger = logging.getLogger(__name__)

_MAX_SINGLE_SONG_DURATION = 600
_BILIBILI_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.bilibili.com",
}


# ======================================================================
# Audio analysis (unchanged)
# ======================================================================

def _analyze_audio(path: str) -> dict:
    result: dict = {"duration_s": 0.0, "bpm": 0, "beat_times": []}
    try:
        container = av.open(path)
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            container.close()
            return result

        if stream.duration and stream.time_base:
            result["duration_s"] = round(float(stream.duration * stream.time_base), 1)

        sample_rate = stream.rate or 22050
        samples: list[np.ndarray] = []
        for frame in container.decode(audio=0):
            arr = frame.to_ndarray().mean(axis=0)
            samples.append(arr)
        container.close()

        if not samples:
            return result

        audio = np.concatenate(samples).astype(np.float32)
        tempo, beats = librosa.beat.beat_track(y=audio, sr=sample_rate)
        beat_times = librosa.frames_to_time(beats, sr=sample_rate)

        result["bpm"] = int(round(float(np.atleast_1d(tempo)[0])))
        result["beat_times"] = beat_times.tolist()
    except Exception:
        logger.exception("Failed to analyze audio: %s", path)
    return result


# ======================================================================
# SongCache — bvid-keyed storage with query→bvid reverse index
# ======================================================================

class SongCache:
    """Persistent song cache keyed by Bilibili video ID (bvid).

    Maintains a *query* → *bvid* reverse index so that lookups by the
    original search query are O(1).  This fixes the core bug where the
    old implementation stored by bvid but queried by song name.
    """

    def __init__(self, cache_dir: Path):
        self._dir = Path(cache_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._path = self._dir / "index.json"
        self._index: dict[str, dict] = {}       # bvid → entry
        self._queries: dict[str, str] = {}       # query  → bvid
        self._load()

    # -- public ---------------------------------------------------------------

    def lookup(self, query: str) -> dict | None:
        """Look up a cached song by its original search query."""
        bvid = self._queries.get(query)
        if bvid:
            entry = self._index.get(bvid)
            if entry and self._local_exists(entry):
                return entry
        # Fallback: bidirectional substring match on title.
        # Ghost may pass a query that extends or truncates the stored title
        # (e.g. "Hi-Res - Tiredalive" vs stored "Hi-Res").
        q = query.lower()
        for bvid, entry in self._index.items():
            t = entry.get("title", "").lower()
            if not t or not self._local_exists(entry):
                continue
            if q in t or t in q:
                self._queries[query] = bvid
                self._save()
                return entry
        return None

    def lookup_by_bvid(self, bvid: str) -> dict | None:
        entry = self._index.get(bvid)
        if entry and self._local_exists(entry):
            return entry
        return None

    def get_all_ready(self) -> list[dict]:
        return [e for e in self._index.values() if self._local_exists(e)]

    def store(self, query: str, entry: dict) -> None:
        bvid = entry["bvid"]
        self._index[bvid] = entry
        self._queries[query] = bvid
        self._save()

    # -- internal -------------------------------------------------------------

    def _local_exists(self, entry: dict) -> bool:
        lp = entry.get("local_path")
        return bool(lp and Path(lp).exists())

    def _load(self) -> None:
        if self._path.exists():
            try:
                data = json.loads(self._path.read_text(encoding="utf-8"))
            except Exception:
                logger.warning("Corrupt cache index, starting fresh")
                return
            if isinstance(data, dict):
                if "index" in data and "queries" in data:
                    # New format
                    self._index = data["index"]
                    self._queries = data["queries"]
                else:
                    # Legacy format: {bvid: entry}
                    self._index = data

    def _save(self) -> None:
        payload = {"index": self._index, "queries": self._queries}
        self._path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


# ======================================================================
# Music
# ======================================================================

class Music:
    """Music playback with body-agnostic choreography engine."""

    def __init__(
        self,
        sound,
        mini,
        cache_dir: str | Path,
        body=None,
        head=None,
        antennas=None,
        rgb=None,
        logger=None,
    ):
        self._sound = sound
        self._mini = mini
        self.logger = logger or logging.getLogger("Music")

        self._cache = SongCache(Path(cache_dir))
        self._engine = ChoreographyEngine([
            BodyPerformer(body),
            HeadPerformer(head),
            AntennasPerformer(antennas),
            RGBPerformer(rgb),
        ])

        self._session: requests.Session | None = None

        # Playback
        self._current_song: dict | None = None
        self._engine_task: asyncio.Task | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

        # Download queue (exposed via context_messages)
        self._downloads: dict[str, dict] = {}  # query → {state, error}

        self._sound.set_on_finish(self._on_playback_finish)

    # ==================================================================
    # Public commands (registered in WakenState)
    # ==================================================================

    async def download_music(self, query: str) -> str:
        """Search Bilibili, download audio, and analyze BPM in background.

        Non-blocking.  When the download completes a signal is sent so
        Ghost can notify the user.  Use this BEFORE play_music.

        :param query: exact song name or "artist song", e.g. "周杰伦 晴天"
        """
        if self._cache.lookup(query):
            entry = self._cache.lookup(query)
            return f"'{entry['title']} - {entry['artist']}' 已在缓存中，可以直接播放。"

        if query in self._downloads:
            state = self._downloads[query].get("state", "?")
            return f"'{query}' 正在下载中（{state}）..."

        self._downloads[query] = {"state": "searching", "error": None}
        CommandUtil.create_task(self._do_download(query))
        return f"已开始搜索 '{query}'，下载完成后会通知你。"

    async def play_music(self, query: str) -> str:
        """Play a previously downloaded song from cache.

        Starts mood-based choreography synced with playback.  All
        choreography commands go through the Shell queue.

        :param query: same string used with download_music
        """
        self._loop = asyncio.get_running_loop()
        await self._stop_current()

        song = self._cache.lookup(query)
        if song is None:
            ready = self._cache.get_all_ready()
            hint = ""
            if ready:
                titles = ", ".join(
                    f"'{r['title']} - {r['artist']}'" for r in ready[:5]
                )
                hint = f" 缓存中已有的歌曲: {titles}"
            return CommandUtil.observe(
                f"'{query}' 不在缓存中。请先使用 download_music 下载。" + hint
            )

        for key in ("local_path", "bpm", "beat_times"):
            if not song.get(key):
                return f"歌曲 '{song.get('title', query)}' 缓存数据不完整，请重新下载。"

        self._current_song = song
        await self._sound.play_sound(song["local_path"])

        bpm = song.get("bpm", 120)
        duration_s = song.get("duration_s", 0)
        runtime = ChannelCtx.runtime()
        self._engine_task = asyncio.create_task(self._engine.run(bpm, duration_s, runtime=runtime))

        return (
            f"正在播放: {song['title']} - {song['artist']}"
            f"（BPM={bpm}，{duration_s}秒）"
        )

    async def search_music(self, query: str, count: int = 5) -> str:
        """Search Bilibili and return results without downloading.

        :param query: search keywords
        :param count: number of results (default 5)
        """
        results = await asyncio.to_thread(self._search_bilibili, query, count)
        if not results:
            return f"没有找到 '{query}' 相关的歌曲。"

        lines = [f"搜索 '{query}' 的结果:"]
        for i, item in enumerate(results, 1):
            dur = item.get("duration", "?")
            title = item.get("title", "未知")
            author = item.get("author", "未知")
            lines.append(f"{i}. {title} - {author} ({dur})")
        return "\n".join(lines)

    async def pause_music(self) -> str:
        if self._engine_task and not self._engine_task.done():
            self._engine_task.cancel()
            self._engine_task = None
        await self._sound.pause_sound()
        return "音乐已暂停。"

    async def resume_music(self) -> str:
        await self._sound.resume_sound()
        if self._current_song:
            bpm = self._current_song.get("bpm", 120)
            duration_s = self._current_song.get("duration_s", 0)
            runtime = ChannelCtx.runtime()
            self._engine_task = asyncio.create_task(self._engine.run(bpm, duration_s, runtime=runtime))
        return "音乐已恢复播放。"

    async def stop_music(self) -> str:
        await self._stop_current()
        return "音乐已停止。"

    # ==================================================================
    # Context messages (passive state visible to Ghost)
    # ==================================================================

    async def context_messages(self) -> list:
        parts = []

        if self._current_song:
            parts.append(
                f"正在播放: {self._current_song['title']} - {self._current_song['artist']}"
                f"（BPM={self._current_song['bpm']}）"
            )

        for query, task in self._downloads.items():
            state = task.get("state", "?")
            if state == "ready":
                parts.append(f"已就绪: '{query}' — 使用 play_music 播放")
            elif state == "failed":
                parts.append(f"下载失败: '{query}' — {task.get('error', '未知错误')}")
            else:
                parts.append(f"下载中: '{query}' ({state})")

        ready = self._cache.get_all_ready()
        shown = {d for d in self._downloads}
        for entry in ready[:5]:
            title = entry.get("title", "")
            if title not in shown:
                dl_query = entry.get("query", title)
                parts.append(
                    f"缓存就绪: '{title} - {entry.get('artist', '')}'"
                    f" — 使用 play_music(query='{dl_query}') 播放"
                )

        if not parts:
            return []

        msg = Message.new(name="__music__").with_content(Text(text="\n".join(parts)))
        return [msg]

    # ==================================================================
    # Internal — download pipeline
    # ==================================================================

    async def _do_download(self, query: str) -> None:
        task = self._downloads[query]
        try:
            task["state"] = "searching"
            results = await asyncio.to_thread(self._search_bilibili, query, 1)
            if not results:
                task["state"] = "failed"
                task["error"] = "未找到结果"
                return

            task["state"] = "downloading"
            song = await self._prepare_song(results[0])
            if not song:
                task["state"] = "failed"
                task["error"] = "下载或音频分析失败"
                return

            song["query"] = query
            self._cache.store(query, song)
            task["state"] = "ready"

            try:
                CommandUtil.send_input_signal(
                    f"歌曲已就绪: '{song['title']} - {song['artist']}'"
                    f"（BPM={song['bpm']}，{song['duration_s']}秒）。"
                    f"使用 play_music(query='{query}') 播放。",
                    description=f"music_ready:{query}",
                )
            except Exception:
                logger.exception("Failed to send music_ready signal")

        except Exception as e:
            task["state"] = "failed"
            task["error"] = str(e)
            logger.exception("Download failed for '%s'", query)

    async def _prepare_song(self, result: dict) -> dict | None:
        bvid = result.get("bvid", "")
        title = Music._strip_html(result.get("title", "未知"))
        artist = result.get("author", "未知")

        # Check if already cached via bvid
        cached = self._cache.lookup_by_bvid(bvid)
        if cached and cached.get("bpm") and cached.get("beat_times") is not None:
            return {
                "title": cached["title"], "artist": cached["artist"],
                "bpm": cached["bpm"], "duration_s": cached.get("duration_s", 0),
                "beat_times": cached.get("beat_times", []),
                "local_path": cached["local_path"], "bvid": bvid,
            }

        # Pre-filter by duration from search result
        dur_str = result.get("duration", "")
        if dur_str:
            try:
                parts = dur_str.split(":")
                total_sec = int(parts[0]) * 60 + int(parts[1]) if len(parts) == 2 else 0
                if total_sec > _MAX_SINGLE_SONG_DURATION:
                    logger.info("Skipping %s — duration %s exceeds max", title, dur_str)
                    return None
            except (ValueError, IndexError):
                pass  # parse failed, continue with download

        audio_url = await asyncio.to_thread(self._get_audio_url, bvid)
        if not audio_url:
            logger.warning("No audio URL for %s (%s)", title, bvid)
            return None

        safe_name = re.sub(r'[^\w\-]', '_', title)[:50]
        cache_file = self._cache._dir / f"{safe_name}_{int(time.time())}.m4a"

        ok = await asyncio.to_thread(self._download_audio, audio_url, cache_file)
        if not ok:
            cache_file.unlink(missing_ok=True)
            return None

        info = await asyncio.to_thread(_analyze_audio, str(cache_file))
        duration_s = info.get("duration_s", 0)

        if duration_s > _MAX_SINGLE_SONG_DURATION:
            logger.info("Skipping %s — duration %.0fs exceeds max", title, duration_s)
            cache_file.unlink(missing_ok=True)
            return None

        return {
            "title": title, "artist": artist,
            "bpm": info.get("bpm", 0), "duration_s": duration_s,
            "beat_times": info.get("beat_times", []),
            "local_path": str(cache_file), "bvid": bvid,
        }

    # ==================================================================
    # Internal — playback lifecycle
    # ==================================================================

    async def _stop_current(self) -> None:
        if self._engine_task and not self._engine_task.done():
            self._engine_task.cancel()
            self._engine_task = None
        if self._current_song is not None:
            await self._sound.stop_sound()
        self._current_song = None

    def _on_playback_finish(self, source: str) -> None:
        if self._loop is None or self._current_song is None:
            return
        asyncio.run_coroutine_threadsafe(self._handle_playback_end(), self._loop)

    async def _handle_playback_end(self) -> None:
        if self._engine_task and not self._engine_task.done():
            self._engine_task.cancel()
            self._engine_task = None
        title = self._current_song.get("title", "") if self._current_song else ""
        self._current_song = None
        try:
            CommandUtil.send_input_signal(
                f"歌曲 '{title}' 播放完毕。",
                description="music_playback_ended",
            )
        except Exception:
            pass

    # ==================================================================
    # Internal — Bilibili API (unchanged from original except session reuse)
    # ==================================================================

    @staticmethod
    def _strip_html(text: str) -> str:
        return re.sub(r"<[^>]+>", "", text)

    def _get_session(self) -> requests.Session:
        if self._session is None:
            self._session = requests.Session()
            self._session.headers.update(_BILIBILI_HEADERS)
            sessdata = os.getenv("BILIBILI_SESSDATA", "")
            if sessdata:
                self._session.cookies.set("SESSDATA", sessdata, domain=".bilibili.com")
            try:
                self._session.get("https://www.bilibili.com", timeout=10)
            except Exception:
                logger.warning("Failed to warm Bilibili session")
        return self._session

    def _search_bilibili(self, query: str, count: int = 5) -> list[dict]:
        url = "https://api.bilibili.com/x/web-interface/search/type"
        params = {"search_type": "video", "keyword": query, "page_size": count}
        try:
            resp = self._get_session().get(
                url, params=params, timeout=10,
                headers={"Referer": "https://search.bilibili.com"},
            ).json()
        except Exception as e:
            logger.warning("Bilibili search request failed: %s", e)
            return []

        if resp.get("code") != 0 or not resp.get("data", {}).get("result"):
            return []

        results = []
        for item in resp["data"]["result"][:count]:
            results.append({
                "bvid": item.get("bvid", ""),
                "title": self._strip_html(item.get("title", "")),
                "author": item.get("author", ""),
                "duration": item.get("duration", ""),
            })
        return results

    def _get_audio_url(self, bvid: str) -> str | None:
        try:
            info_url = f"https://api.bilibili.com/x/web-interface/view?bvid={bvid}"
            info = self._get_session().get(info_url, timeout=10).json()
            cid = info["data"]["cid"]
            play_url = (
                f"https://api.bilibili.com/x/player/playurl"
                f"?bvid={bvid}&cid={cid}&fnval=16&fnver=0&fourk=1"
            )
            play = self._get_session().get(play_url, timeout=10).json()
            dash = play.get("data", {}).get("dash")
            if dash and dash.get("audio"):
                return dash["audio"][0]["baseUrl"]
        except Exception:
            logger.exception("Failed to get audio URL for bvid=%s", bvid)
        return None

    def _download_audio(self, audio_url: str, dest: Path) -> bool:
        try:
            resp = self._get_session().get(audio_url, timeout=60, stream=True)
            resp.raise_for_status()
            with open(dest, "wb") as f:
                f.writelines(resp.iter_content(chunk_size=8192))
            return True
        except Exception:
            logger.exception("Failed to download audio to %s", dest)
            return False
