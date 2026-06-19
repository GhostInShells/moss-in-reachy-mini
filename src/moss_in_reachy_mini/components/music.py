"""Music search, download, playback with macro-based choreography.

Architecture
------------
download_music(query)   — search + download + BPM analysis (background)
play_music(query)       — cache-only playback, auto-executes macro or returns
                          a mixed-choreography prompt for Ghost to fill in
clear_choreography(query) — delete the saved macro so the next play regenerates
context_messages()      — exposes download queue, ready songs & playing state

Choreography flow
-----------------
1. Ghost calls play_music(query="...")
2. If a macro exists and its channels match → auto-execute (Ghost does nothing)
3. If no macro or channels changed → delete old macro, return a mixed-choreography
   prompt covering ALL available channels (reachy_mini + rgb + xgo + ...)
4. Ghost generates ONE interleaved CTML, wraps it in
   <save_macro name="song_{bvid}" mode="run"> and saves+executes immediately
5. macro_channels is recorded so the next play detects hardware changes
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
from ghoshell_moss import Message, Text, Observe
from ghoshell_moss.core import ChannelCtx, CommandUtil, MOSShell
from ghoshell_moss.core.concepts.command import CommandStackResult

from moss_in_reachy_mini.components.sound import Sound

_MAX_SINGLE_SONG_DURATION = 600
_BILIBILI_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.bilibili.com",
}

# ======================================================================
# Audio analysis
# ======================================================================

def _analyze_audio(path: str, *, logger: logging.Logger) -> dict:
    """Extract audio features for mood inference and beat detection.

    Returns a dict with at least: bpm, beat_times, duration_s,
    rms_energy, spectral_centroid, zero_crossing_rate.
    """
    result: dict = {"duration_s": 0.0, "bpm": 0, "beat_times": []}
    try:
        container = av.open(path)
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            container.close()
            return result

        sample_rate = stream.rate or 22050
        samples: list[np.ndarray] = []
        for frame in container.decode(audio=0):
            arr = frame.to_ndarray().mean(axis=0)
            samples.append(arr)

        # -- duration: try multiple sources before closing --
        if stream.duration and stream.time_base:
            result["duration_s"] = round(float(stream.duration * stream.time_base), 1)
        if result["duration_s"] <= 0 and container.duration:
            result["duration_s"] = round(float(container.duration / av.time_base), 1)

        container.close()

        if not samples:
            return result

        audio = np.concatenate(samples).astype(np.float32)

        # Estimate duration from samples as last resort.
        if result["duration_s"] <= 0:
            result["duration_s"] = round(len(audio) / sample_rate, 1)

        # -- BPM + beat tracking --
        tempo, beats = librosa.beat.beat_track(y=audio, sr=sample_rate)
        beat_times = librosa.frames_to_time(beats, sr=sample_rate)
        result["bpm"] = int(round(float(np.atleast_1d(tempo)[0])))
        result["beat_times"] = beat_times.tolist()

        # -- RMS energy (overall loudness → intensity) --
        rms = librosa.feature.rms(y=audio).flatten()
        result["rms_mean"] = float(np.mean(rms))
        result["rms_var"] = float(np.var(rms))

        # -- Spectral centroid (brightness → timbre) --
        centroid = librosa.feature.spectral_centroid(y=audio, sr=sample_rate).flatten()
        result["centroid_mean"] = float(np.mean(centroid))
        result["centroid_var"] = float(np.var(centroid))

        # -- Zero-crossing rate (noisiness / percussiveness) --
        zcr = librosa.feature.zero_crossing_rate(y=audio).flatten()
        result["zcr_mean"] = float(np.mean(zcr))
    except Exception:
        logger.exception("Failed to analyze audio: %s", path)
    return result


# ======================================================================
# BeatGrid — shared time base for multi-track choreography
# ======================================================================


# Keywords that override BPM-based mood inference.
_CALM_KEYWORDS = ["治愈", "抒情", "安静", "睡前", "轻音乐", "钢琴", "吉他",
                   "慢歌", "伤感", "温柔", "入睡", "冥想", "民谣", "古风慢",
                   "纯音乐", "摇篮", "晚安", "放松", "舒缓", "慢摇",
                   "雨", "下雨", "眼泪", "离别", "想念", "思念", "夜里",
                   "深夜", "一个人", "孤单", "寂寞", "回忆", "往事"]
_EXCITED_KEYWORDS = ["DJ", "蹦迪", "嗨歌", "电音", "劲爆", "舞曲", "remix",
                      "Remix", "现场", "live", "Live", "演唱会", "摇滚",
                      "说唱", "rap", "Rap", "嘻哈", "重金属", "朋克",
                      "蹦", "燥", "炸", "燃", "派对"]

def _infer_mood(bpm: int, title: str = "", *, features: dict | None = None) -> str:
    """Infer song mood from audio features, not just BPM.

    Multi-dimensional: combines BPM, RMS energy, spectral centroid
    (brightness), and zero-crossing rate.  Title keywords still take
    highest priority because they carry semantic intent.
    """
    # 1. Title keywords — strongest signal (check calm first to avoid
    #    excited keywords inside calm titles).
    title_lower = title.lower()
    for kw in _CALM_KEYWORDS:
        if kw in title:
            return "calm"
    for kw in _EXCITED_KEYWORDS:
        if kw in title_lower:
            return "excited"

    # 2. Multi-feature energy score (0.0 = calm → 1.0 = excited).
    if features:
        # Normalize each feature to [0, 1].
        bpm_norm = min(1.0, max(0.0, (bpm - 60) / 140))       # 60→0, 200→1
        rms_norm = min(1.0, max(0.0, features.get("rms_mean", 0.0) * 10))
        centroid_norm = min(1.0, max(0.0, (features.get("centroid_mean", 1000) - 500) / 3000))
        zcr_norm = min(1.0, max(0.0, features.get("zcr_mean", 0.0) * 10))
        rms_var_norm = min(1.0, max(0.0, features.get("rms_var", 0.0) * 50))

        # Weighted score: centroid (brightness) is the strongest
        # indicator of energy after BPM.  Sad/calm songs are darker.
        score = (
            bpm_norm * 0.25 +
            centroid_norm * 0.30 +
            rms_norm * 0.20 +
            zcr_norm * 0.15 +
            rms_var_norm * 0.10
        )

        if score >= 0.65:
            return "excited"
        elif score >= 0.25:
            return "neutral"
        else:
            return "calm"

    # 3. Fallback to BPM only (for pre-feature songs).
    if bpm >= 130:
        return "excited"
    elif bpm >= 90:
        return "neutral"
    else:
        return "calm"


def _estimate_sections(duration_s: float) -> dict[str, tuple[float, float]]:
    """Estimate song structure (intro/verse/chorus/bridge/outro) by duration ratios.

    Standard pop-song proportions: intro 12%, verse 33%, chorus 30%,
    bridge 13%, outro 12%.
    """
    d = duration_s
    return {
        "intro":  (0.0,               round(d * 0.12, 1)),
        "verse":  (round(d * 0.12, 1), round(d * 0.45, 1)),
        "chorus": (round(d * 0.45, 1), round(d * 0.75, 1)),
        "bridge": (round(d * 0.75, 1), round(d * 0.88, 1)),
        "outro":  (round(d * 0.88, 1), round(d, 1)),
    }


def build_beat_grid(song: dict, mood: str = "") -> dict:
    """Build a shared BeatGrid from analyzed song data.

    The BeatGrid is the immutable time base that all tracks share.
    Every track's sleep/duration is computed against the same BPM,
    so parallel tracks stay in sync without a central clock.

    :param song: dict with bpm, beat_times, duration_s
    :param mood: explicit mood override, or "" to auto-infer from BPM
    :return: BeatGrid dict
    """
    bpm = song.get("bpm", 120)
    duration = song.get("duration_s", 0)
    beat_times = song.get("beat_times", [])
    beat_interval = round(60.0 / bpm, 3) if bpm > 0 else 0.5
    bar_interval = round(beat_interval * 4, 2)
    resolved_mood = mood or _infer_mood(bpm, song.get("title", ""), features=song)

    return {
        "bpm": bpm,
        "beat_interval": beat_interval,
        "bar_interval": bar_interval,
        "beat_times": beat_times,
        "sections": _estimate_sections(duration),
        "duration_s": duration,
        "mood": resolved_mood,
    }


# ======================================================================
# SongCache — bvid-keyed storage with query→bvid reverse index
# ======================================================================

class SongCache:
    """Persistent song cache keyed by Bilibili video ID (bvid).

    Maintains a *query* → *bvid* reverse index.  Each song entry stores
    a beat_grid and the single interleaved macro (``macro_name`` +
    ``macro_channels``) that covers all hardware channels.
    """

    def __init__(self, cache_dir: Path, *, logger: logging.Logger | None = None):
        self._dir = Path(cache_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._path = self._dir / "index.json"
        self._index: dict[str, dict] = {}       # bvid → entry
        self._queries: dict[str, str] = {}       # query  → bvid
        self._logger = logger or logging.getLogger(__name__)
        self._load()

    def lookup(self, query: str) -> dict | None:
        """Look up a cached song by its original search query."""
        bvid = self._queries.get(query)
        if bvid:
            entry = self._index.get(bvid)
            if entry and self._local_exists(entry):
                return entry
        # Fallback: bidirectional substring match on title.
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
        """Store a new song entry, preserving an existing beat_grid."""
        bvid = entry["bvid"]
        existing = self._index.get(bvid)
        if existing:
            entry.setdefault("beat_grid", existing.get("beat_grid"))
        else:
            entry.setdefault("beat_grid", build_beat_grid(entry))

        self._index[bvid] = entry
        self._queries[query] = bvid
        self._save()

    def mark_no_dance(self, bvid: str) -> None:
        """Mark a song so play_music never triggers auto-choreograph."""
        entry = self._index.get(bvid)
        if entry is None:
            return
        entry["_no_dance"] = True
        self._save()

    # ---- internal ----

    def _local_exists(self, entry: dict) -> bool:
        lp = entry.get("local_path")
        return bool(lp and Path(lp).exists())

    def _load(self) -> None:
        if self._path.exists():
            try:
                data = json.loads(self._path.read_text(encoding="utf-8"))
            except Exception:
                self._logger.warning("Corrupt cache index, starting fresh")
                return
            if isinstance(data, dict):
                if "index" in data and "queries" in data:
                    self._index = data["index"]
                    self._queries = data["queries"]
                else:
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
    """Music playback with macro-based choreography via Ghost.

    Dance channels are discovered via positive identification (no blocklist):
    1. Self (the channel this code runs in — ``reachy_mini``)
    2. Remote-hardware proxies (``DuplexChannelProxy`` — ``xgo``, ``jetarm``)
    3. ``apps.bodies_rgb`` explicitly allowlisted

    New hardware lands at root level and is auto-discovered with zero config.
    One song = one interleaved macro covering all available channels.
    """

    # App channels that ARE choreographable (physical output).
    # Nested app channels must be explicitly listed — root-level
    # channels (direct children of main) are auto-discovered.
    _DANCE_APP_CHANNELS = frozenset({
        "apps.bodies_rgb",
    })

    def __init__(
        self,
        sound: Sound,
        mini,
        cache_dir: str | Path,
        *,
        logger=None,
        macro_repo=None,  # MacroRepository | None
    ):
        self._sound = sound
        self._mini = mini
        self.logger = logger or logging.getLogger("Music")

        self._cache = SongCache(Path(cache_dir), logger=self.logger)
        self._macro_repo = macro_repo

        self._session: requests.Session | None = None

        # Playback
        self._current_song: dict | None = None
        self._choreo_task: asyncio.Task | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

        # Download queue (exposed via context_messages)
        self._downloads: dict[str, dict] = {}  # query → {state, error}

        self._sound.set_on_finish(self._on_playback_finish)

    def _discover_dance_channels(self) -> list[str]:
        """Return channel names that should receive choreography.

        Strategy (positive identification — no blocklist)
        -------------------------------------------------
        1. **Self** — the channel this code runs inside (``reachy_mini``).
        2. **Remote-hardware proxies** — ``DuplexChannelProxy`` instances
           (``xgo``, ``jetarm``, …).  New proxy hardware is auto-discovered.
        3. **``apps.bodies_rgb``** — the sole nested app with physical output.

        Everything else (``apps``, ``memory``, ``websearch``, ``sensors.*``,
        ``reachy_mini.sound``, …) is implicitly excluded because it matches
        none of the three positive criteria.
        """
        try:
            runtime = ChannelCtx.runtime()
            if runtime is None:
                raise RuntimeError("No runtime")

            discovered: list[str] = []
            try:
                tree = runtime.tree  # type: ignore[attr-defined]  # AbsChannelRuntime
                if tree is not None:
                    all_rt = tree.all()
                    self.logger.info(
                        "ChannelTree.all() paths: %s",
                        [(str(p), getattr(rt, "name", "?")) for p, rt in all_rt.items()],
                    )
                    for path, ch_rt in all_rt.items():
                        path_str = str(path)

                        # --- positive identification ---
                        if path_str in self._DANCE_APP_CHANNELS:
                            if not getattr(ch_rt, "is_available", lambda: True)():
                                self.logger.info(
                                    "Channel %s: allowlisted but not available, skipping",
                                    path_str,
                                )
                                continue
                        elif self._is_hardware_channel(ch_rt, runtime):
                            if not getattr(ch_rt, "is_available", lambda: True)():
                                self.logger.info(
                                    "Channel %s: running but not available, skipping",
                                    path_str,
                                )
                                continue
                        else:
                            continue  # not hardware, not allowlisted → skip

                        # --- extract short name ---
                        name = path_str.rsplit(".", 1)[-1]
                        if name in ("main", "__main__", "host"):
                            continue
                        if name.startswith("_"):
                            continue
                        discovered.append(name)

            except (AttributeError, RuntimeError) as e:
                self.logger.warning("ChannelTree discovery failed: %s", e)

            if discovered:
                candidates = sorted(set(discovered))
                self.logger.info("Discovered dance channels: %s", candidates)
                return candidates

            # Fallback: mode instruction.
            from ghoshell_moss.core.blueprint.matrix import Matrix
            matrix = runtime.container.force_fetch(Matrix)
            instruction = matrix.mode.instruction if matrix.mode else ""
            import re
            channel_re = re.findall(r'^- (\S+?):', instruction, re.MULTILINE)
            if channel_re:
                candidates = [c for c in channel_re if not c.startswith("_")]
                self.logger.info(
                    "Discovered dance channels via mode instruction: %s", candidates,
                )
                return candidates

            return ["reachy_mini", "rgb"]
        except Exception:
            self.logger.warning("Cannot discover channels, falling back to defaults", exc_info=True)
            return ["reachy_mini", "rgb"]

    # ==================================================================
    # Public commands (registered in WakenState)
    # ==================================================================

    async def download_music(self, query: str) -> Observe:
        """Search Bilibili, download audio, and analyze BPM in background.

        Non-blocking.  When the download completes a signal is sent so
        Ghost can notify the user.  Use this BEFORE play_music.

        :param query: exact song name or "artist song", e.g. "周杰伦 晴天"
        """
        if self._cache.lookup(query):
            entry = self._cache.lookup(query)
            return CommandUtil.observe(
                f"'{entry['title']} - {entry['artist']}' 已在缓存中，可以直接播放。"
            )

        if query in self._downloads:
            state = self._downloads[query].get("state", "?")
            return CommandUtil.observe(f"'{query}' 正在下载中（{state}）...")

        self._downloads[query] = {"state": "searching", "error": None}
        CommandUtil.create_task(self._do_download(query))
        return CommandUtil.observe(f"已开始搜索 '{query}'，下载完成后会通知你。")

    async def play_music(self, query: str, mood: str = ""):
        """Play a song.  One song = one interleaved macro.

        - **Macro exists & channels match**: auto-executes the macro.
          Ghost does nothing.
        - **Macro missing or new channels detected**: deletes old macro
          (if any) and returns a mixed choreography prompt.  Ghost
          generates ONE interleaved CTML covering ALL channels and saves
          with ``<save_macro name=\"song_{bvid}\" mode=\"run\">``.
          ``mode=\"run\"`` saves AND executes immediately — music is
          already playing.
        """
        self._loop = asyncio.get_running_loop()

        song = self._cache.lookup(query)
        if song is None:
            ready = self._cache.get_all_ready()
            hint = ""
            if ready:
                titles = ", ".join(f"'{r['title']} - {r['artist']}'" for r in ready[:5])
                hint = f" 缓存中已有的歌曲: {titles}"
            return CommandUtil.observe(
                f"'{query}' 不在缓存中。请先使用 download_music 下载。" + hint
            )

        for key in ("local_path", "bpm", "beat_times"):
            if not song.get(key):
                return CommandUtil.observe(
                    f"歌曲 '{song.get('title', query)}' 缓存数据不完整，请重新下载。"
                )

        # -- audio: restart only when song changed --
        prev_bvid = self._current_song.get("bvid", "") if self._current_song else ""
        same_song = prev_bvid and prev_bvid == song.get("bvid", "")
        if not same_song:
            await self._stop_current()
            self._current_song = song
            await self._sound.play_sound(song["local_path"])

        beat_grid = song.get("beat_grid")
        if not beat_grid:
            beat_grid = build_beat_grid(song, mood=mood)
            song["beat_grid"] = beat_grid

        no_dance = song.get("_no_dance", False)
        if no_dance:
            return CommandUtil.observe(
                f"🎵 {song.get('title', '')} - {song.get('artist', '')}"
                f"（纯播放模式，不跳舞）"
            )

        all_channels = self._discover_dance_channels()
        macro_name = song.get("macro_name", "")
        macro_channels = song.get("macro_channels", [])

        self.logger.info(
            "play_music: %s — macro=%s macro_ch=%s all_ch=%s",
            song.get("title", ""), macro_name, macro_channels, all_channels,
        )

        # -- case 1: macro exists and covers all channels → execute --
        if macro_name and set(macro_channels) == set(all_channels):
            try:
                _, body = self._macro_repo.load(macro_name)
            except Exception:
                self.logger.warning("Macro %s missing, will re-choreograph", macro_name)
                song.pop("macro_name", None)
                song.pop("macro_channels", None)
                body = ""
            body = body.strip() if body else ""
            if body:
                shell = ChannelCtx.get_contract(MOSShell)

                async def _run_macro():
                    async for task in shell.parse_text_to_tasks(body, ignore_wrong_command=True):
                        yield task

                info = (
                    f"🎵 {song.get('title', '')} - {song.get('artist', '')}"
                    f"（BPM={beat_grid.get('bpm', '?')}，mood={beat_grid.get('mood', '?')}）\n"
                    f"音乐+{len(all_channels)}声部同步启动"
                )
                try:
                    CommandUtil.send_input_signal(info, description=f"playing:{query}")
                except Exception:
                    pass
                return CommandStackResult(_run_macro())
            # fall through to prompt if body is empty

        # -- case 2: new channels detected → delete old macro --
        if macro_name:
            try:
                self._macro_repo.delete(macro_name)
            except Exception:
                pass
            song.pop("macro_name", None)
            song.pop("macro_channels", None)
            self._cache._save()
            self.logger.info(
                "Channels changed for %s (%s → %s), old macro deleted",
                song.get("title", ""), macro_channels, all_channels,
            )

        # -- case 3: no macro → return mixed prompt --
        bvid = song.get("bvid", "")
        prompt = self._gen_mixed_choreo_prompt(beat_grid, all_channels, song)

        # Pre-register the expected macro so subsequent plays find it.
        song["macro_name"] = f"song_{bvid}"
        song["macro_channels"] = all_channels
        self._cache._save()

        return CommandUtil.observe(
            f"🎵 {song.get('title', '')} - {song.get('artist', '')}"
            f"（BPM={beat_grid.get('bpm', '?')}，mood={beat_grid.get('mood', '?')}）\n\n"
            + prompt
        )

    async def clear_choreography(self, query: str = ""):
        """Clear the saved choreography macro for a song, or all songs.

        - ``query="*"`` or ``query=""`` → clear ALL songs
        - ``query="周杰伦 晴天"`` → clear that specific song
        """
        # -- clear all --
        if not query or query.strip() == "*":
            count = 0
            for entry in list(self._cache._index.values()):
                mn = entry.pop("macro_name", None)
                entry.pop("macro_channels", None)
                if mn and self._macro_repo:
                    try:
                        self._macro_repo.delete(mn)
                    except Exception:
                        pass
                    count += 1
            self._cache._save()
            if count:
                return CommandUtil.observe(
                    f"已清除全部 {count} 首歌的编排。"
                )
            return CommandUtil.observe("当前没有任何编排，无需清除。")

        # -- clear one --
        song = self._cache.lookup(query)
        if song is None:
            return CommandUtil.observe(f"'{query}' 不在缓存中。")

        macro_name = song.pop("macro_name", None)
        song.pop("macro_channels", None)
        self._cache._save()

        if macro_name and self._macro_repo:
            try:
                self._macro_repo.delete(macro_name)
            except Exception:
                pass

        if macro_name:
            return CommandUtil.observe(
                f"已清除 {song.get('title', query)} 的编排。"
                f"下次 play_music 将自动重新生成。"
            )
        return CommandUtil.observe(
            f"{song.get('title', query)} 没有编排，无需清除。"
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
        await self._sound.pause_sound()
        return "音乐已暂停。"

    async def resume_music(self) -> str:
        await self._sound.resume_sound()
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
            macro_channels = self._current_song.get("macro_channels", [])
            if macro_channels:
                parts.append(f"已编排声部: {', '.join(macro_channels)}")
            if self._current_song.get("_no_dance"):
                parts.append("纯播放模式（不跳舞）")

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
    # Choreography prompt generation
    # ==================================================================

    # mood → (energy_label, style_hint, primary_dances, primary_emotions)
    _MOOD_PROFILE: dict[str, tuple[str, str, str, str]] = {
        "excited": (
            "高能快歌", "节奏密集、爆发力强",
            "spin_jump, wave, excited_shake, double_nod",
            "😊, 🤗, ✨",
        ),
        "neutral": (
            "中等节奏", "律动感强、张弛有度",
            "side_glance_flick, uh_huh_tilt, side_peekaboo, simple_nod",
            "😌, 😏, 🤔",
        ),
        "calm": (
            "慢歌/抒情", "情感丰富、节奏舒缓",
            "gentle_sway, slow_tilt, simple_nod, head_shake",
            "😌, 😢, 🥺",
        ),
    }

    @staticmethod
    def _section_beat_counts(beat_grid: dict) -> str:
        """Format section boundaries with beat counts for the prompt."""
        sections = beat_grid.get("sections", {})
        beat_dur = beat_grid.get("beat_interval", 0.5)

        lines = []
        section_order = [
            ("intro", "前奏"), ("verse", "主歌"), ("chorus", "副歌"),
            ("bridge", "bridge"), ("outro", "尾奏"),
        ]
        for key, label in section_order:
            if key in sections:
                start, end = sections[key]
                sec_dur = round(end - start, 1)
                beats = max(0, round(sec_dur / beat_dur)) if beat_dur > 0 else 0
                dances = max(1, round(sec_dur / 4))
                lines.append(
                    f"  {label} {start}s~{end}s（{sec_dur}s）：至少 {dances} 个 dance（约 {beats} 拍）"
                )
        return "\n".join(lines)

    def _gen_mixed_choreo_prompt(
        self,
        beat_grid: dict,
        channels: list[str],
        song: dict,
    ) -> str:
        """Generate ONE prompt for interleaved multi-track choreography.

        Ghost produces a SINGLE ``<save_macro>`` block whose CTML body
        interleaves commands from ALL *channels* (reachy_mini dance,
        emotion, rgb lights, etc.) and covers the ENTIRE song duration.
        After the song ends, the system extracts per-channel macros
        automatically.
        """
        title = song.get("title", "")
        artist = song.get("artist", "")
        bvid = song.get("bvid", "")
        mood = beat_grid.get("mood", "neutral")
        bpm = beat_grid["bpm"]
        duration_s = beat_grid["duration_s"]
        beat_dur = beat_grid["beat_interval"]
        bar_dur = beat_grid["bar_interval"]
        sections = beat_grid.get("sections", {})

        energy, style_hint, primary_dances, primary_emotions = self._MOOD_PROFILE.get(
            mood, self._MOOD_PROFILE["neutral"]
        )

        # Estimate the command count Ghost must generate.
        avg_step_s = 0.8  # dance + sleep (~0.5 + 0.3)
        est_commands = max(10, round(duration_s / avg_step_s))
        est_reachy = max(10, round(duration_s / avg_step_s * 0.6))
        est_rgb = max(6, round(duration_s / 5))  # 灯光每 5s 换一次

        header = (
            f"歌曲《{title}》- {artist}\n"
            f"风格：{energy}（BPM={bpm}，{style_hint}，mood={mood}）\n"
            f"总时长：{duration_s}s，每拍：{beat_dur}s，每小节：{bar_dur}s\n"
            f"可用声部：{', '.join(channels)}\n\n"
            f"⚠️ 音乐已经在播放！生成一个交织 CTML，所有声部命令交叉排列。\n"
            f"⚠️ 命令+sleep 总时长必须精确等于 {duration_s}s——歌曲结束动作也必须同步结束！\n"
            f"⚠️ 估算需要约 {est_commands} 行命令（reachy_mini~{est_reachy} 行 + rgb~{est_rgb} 行 + sleep）。\n"
            f"⚠️ 最后 3-5 行是收尾序列：身体回正、灯光熄灭、机器狗坐下。\n"
            f"⚠️ 用 <save_macro name=\"song_{bvid}\" mode=\"run\"> 包裹全部内容。\n"
            f"⚠️ mode=\"run\" 一边保存一边执行——音乐不等人！\n"
        )

        # Generate per-channel guideline bodies.
        bodies: list[str] = []
        for ch in channels:
            if self._channel_matches(ch, "reachy_mini"):
                bodies.append(self._gen_reachy_mini_body(
                    beat_grid, sections, duration_s, bpm, beat_dur, bar_dur,
                    mood, primary_dances, primary_emotions,
                    max(1, round(duration_s / 4)),
                ))
            elif self._channel_matches(ch, "rgb"):
                bodies.append(self._gen_rgb_body(bpm, beat_dur, sections))
            elif self._channel_matches(ch, "jetarm"):
                bodies.append(self._gen_jetarm_body(sections, beat_dur))
            elif self._channel_matches(ch, "xgo"):
                bodies.append(self._gen_xgo_body(sections, beat_dur))
            else:
                bodies.append(f"=== {ch} 声部 ===\n请根据该 channel 的能力自行编排，使用 <{ch}:xxx /> 格式。\n")

        channel_example = " + ".join(channels)
        interleave_guide = (
            f"\n\n=== 交织编排规则（最重要！） ===\n"
            f"你必须将所有声部（{channel_example}）的命令交织成**一个** CTML 流。\n"
            f"格式示例（{channel_example} 交织）：\n"
            f"  <reachy_mini:emotion emoji=\"😊\"/>\n"
            f"  <reachy_mini:dance name=\"side_to_side_sway\"/>\n"
        )
        if "rgb" in str(channels) or "bodies_rgb" in str(channels):
            interleave_guide += f"  <apps.bodies_rgb:bpm_flash bpm=\"{bpm}\" mode=\"chase_clear\" duration=\"6\"/>\n"
        if "xgo" in str(channels):
            interleave_guide += f"  <xgo:action action_name=\"wave_hand\"/>\n"
        if "jetarm" in str(channels):
            interleave_guide += f"  <jetarm:action name=\"wave\" />\n"
        interleave_guide += (
            f"  <sleep duration=\"0.5\"/>\n"
            f"  ... 一直延续到 {duration_s}s 结束\n"
            f"  <!-- ⏹ 歌曲结束时必须重置所有身体 -->\n"
            f"  <reachy_mini:emotion emoji=\"😊\"/>\n"
            f"  <reachy_mini:dance name=\"simple_nod\"/>\n"
        )
        if "xgo" in str(channels):
            interleave_guide += f"  <xgo:action action_name=\"sit_down\"/>\n"
        if "rgb" in str(channels) or "bodies_rgb" in str(channels):
            interleave_guide += f"  <apps.bodies_rgb:blackout duration=\"2\"/>\n"
        interleave_guide += (
            f"\n"
            f"规则：\n"
            f"  1. 所有声道的命令混排在一个流里，交替出现\n"
            f"  2. ⚠️ 命令+sleep 总时长必须 = {duration_s}s（精确！）—— 音乐结束动作也必须结束\n"
            f"  3. 每个 reachy_mini dance 后跟 sleep 0.3~0.8s，再跟下一个命令\n"
            f"  4. RGB 灯光每个命令 5~8s duration，覆盖段落时长\n"
            f"  5. emotion 穿插在 dance 之间，每 15~20s 至少一个\n"
            f"  6. ⚠️ 最后 3-5 行必须是收尾序列（见上方 ⏹ 标记），让所有身体恢复初始状态\n"
            f"  7. 最后一行的 sleep 结束时正好 = {duration_s}s，然后立刻 stop\n"
        )

        return header + "\n".join(bodies) + interleave_guide

    @staticmethod
    def _channel_matches(name: str, kind: str) -> bool:
        """Check if a discovered channel *name* is of the given *kind*.

        Handles both short names (``rgb``) and full paths (``apps.bodies_rgb``).
        """
        if name == kind:
            return True
        # Full-path variants: "apps.bodies_rgb" matches "rgb", etc.
        if kind == "rgb" and name.endswith((".bodies_rgb", "_rgb")):
            return True
        return False

    @staticmethod
    def _is_hardware_channel(ch_rt, self_runtime) -> bool:
        """Return True if *ch_rt* is a physical-output channel.

        Positive identification — no blocklist:
        1. It is the channel we are executing inside (``reachy_mini``).
        2. It is a ``DuplexChannelProxy`` runtime (``xgo``, ``jetarm``, …).
        """
        # 1. Self — the channel running this discover call.
        if ch_rt is self_runtime or ch_rt.id == self_runtime.id:
            return True

        # 2. Remote-hardware proxy.
        try:
            from ghoshell_moss.core.duplex.proxy import DuplexChannelProxy
            if isinstance(ch_rt.channel, DuplexChannelProxy):
                return True
        except Exception:
            pass

        return False

    def _gen_reachy_mini_body(
        self,
        beat_grid: dict,
        sections: dict,
        duration_s: float,
        bpm: int,
        beat_dur: float,
        bar_dur: float,
        mood: str,
        primary_dances: str,
        primary_emotions: str,
        min_dances: int,
    ) -> str:
        """Generate the reachy_mini channel prompt body."""
        section_beat_info = self._section_beat_counts(beat_grid)
        min_emotions = max(len(sections), round(duration_s / 15))

        return (
            f"\n=== reachy_mini 身体动作规则 ===\n"
            f"\n"
            f"在你的交织 CTML 中，reachy_mini 部分负责身体动作：\n"
            f"dance、emotion、head_move、antennas_move、sleep。\n"
            f"你必须把这些命令和灯光/机械臂/机器狗的命令混排在一起。\n"
            f"\n"
            f"【当前歌曲情绪：{mood}】\n"
            f"  首选 dance 类型：{primary_dances}\n"
            f"  推荐 emoji（emotion 命令）：{primary_emotions}\n"
            f"\n"
            f"【段落时间轴】\n"
            f"{section_beat_info}\n"
            f"\n"
            f"【emotion 编排规则 — 舞蹈只有 20 多种容易重复，emotion 有丰富的动作库必须大量使用】\n"
            f"  - 最少 {min_emotions} 个 emotion，分散在全曲中\n"
            f"  - 每 3~5 个 dance 之后插入一个 emotion（不是只在段落开头！）\n"
            f"  - emotion 本身有动画时长（通常 1~3s），插在 dance 之间替代 sleep\n"
            f"  - 情绪变化要跟着歌曲走：前奏/尾奏偏温和 → 主歌中性 → 副歌/高潮偏强烈\n"
            f"  - {mood} 情绪下首选: {primary_emotions}，但也要穿插 😌😏😲😳🤩🥺 等增加表情丰富度\n"
            f"\n"
            f"【dance 编排规则】\n"
            f"  - dance + emotion + 灯光 混合编排，覆盖全曲 {duration_s}s\n"
            f"  - 最少 {min_dances} 个 dance（emotion 不计入 dance 数量）\n"
            f"  - 段落内部动作之间 sleep 0.3~0.8s\n"
            f"  - 段落切换时 sleep 明显加长（1~3s），制造呼吸感\n"
            f"  - 前奏/尾奏：轻缓 dance + emotion + head_move + antennas_move，穿插较大段 sleep\n"
            f"  - 主歌/副歌：dance 和 emotion 密集交替\n"
            f"  - 最小 sleep 不低于 0.3s\n"
            f"  - {mood} 情绪：{primary_dances} 优先使用\n"
            f"\n"
            f"【动作多样性 — 最重要！】\n"
            f"  ❌ 禁止: A B A B A B 模式（两个动作来回切）\n"
            f"  ❌ 禁止: 同一个 dance 在一个段落内出现超过 2 次\n"
            f"  ✅ 要求: 用 emotion 打断 dance 重复\n"
            f"  ✅ 要求: 副歌段落的动作组合要跟前奏/主歌有明显不同\n"
        )

    @staticmethod
    def _gen_rgb_body(bpm: int, beat_dur: float, sections: dict) -> str:
        """Generate the RGB channel prompt body."""
        section_lines = []
        section_order = [
            ("intro", "前奏"), ("verse", "主歌"), ("chorus", "副歌"),
            ("bridge", "bridge"), ("outro", "尾奏"),
        ]
        for key, label in section_order:
            if key in sections:
                start, end = sections[key]
                sec_dur = round(end - start, 1)
                section_lines.append(f"  {label}: {start}s~{end}s（{sec_dur}s）")
        section_info = "\n".join(section_lines)

        return (
            f"\n=== RGB 灯光规则 ===\n"
            f"\n"
            f"在你的交织 CTML 中，灯光部分使用 apps.bodies_rgb 通道。\n"
            f"命令格式：<apps.bodies_rgb:bpm_flash bpm={bpm} mode=... duration=.../>\n"
            f"把这些灯光命令和 reachy_mini 的 dance/emotion 命令交织排列。\n"
            f"\n"
            f"【歌曲段落时间轴】\n"
            f"{section_info}\n"
            f"\n"
            f"【灯光模式库】\n"
            f"  安静/铺垫: running, chase_clear, bounce, gradient(slow)\n"
            f"  稳定律动: alter, gradient, heartbeat, cylon, rainbow_pulse\n"
            f"  高能释放: all, disco, strobe, meteor, sparkle\n"
            f"  过渡/收尾: fire, heartbeat, rainbow_pulse, gradient(dim)\n"
            f"\n"
            f"【编排要求 — 灯带必须持续变换！一个模式到底是最差的效果】\n"
            f"  - 每个灯光命令 duration 控制在 5~8s，用多个短命令覆盖每个段落\n"
            f"  - 同一个段落内至少切换 3~5 次灯光模式（不要一个模式 30 秒！）\n"
            f"  - 副歌部分切换更快（3~5s 换一次），制造高频能量感\n"
            f"  - 段落切换时灯光模式跟着情绪走（安静→稳定→高能→过渡→收尾）\n"
            f"  - 前奏不要太亮、副歌要炸、尾奏渐暗收束\n"
            f"  - duration 累加覆盖整首歌，不要留空隙\n"
            f"\n"
            f"【错误示例】❌ 前奏一个命令 32s → 太单调观众会以为灯坏了\n"
            f"【正确示例】✅ 前奏 32s 拆成: running 6s → chase_clear 5s → bounce 6s → chase_clear 5s → gradient 5s → bounce 5s\n"
            f"\n"
            f"只输出 CTML 标签，不要说话。\n"
        )

    @staticmethod
    def _gen_jetarm_body(sections: dict, beat_dur: float) -> str:
        """Generate the jetarm channel prompt body."""
        return (
            f"\n=== jetarm 机械臂规则 ===\n"
            f"\n"
            f"在你的交织 CTML 中，机械臂部分使用 <jetarm:... /> 命令。\n"
            f"在每个音乐段落中穿插 1-2 个机械臂动作，和 dance/灯光命令交织排列。\n"
        )

    @staticmethod
    def _gen_xgo_body(sections: dict, beat_dur: float) -> str:
        """Generate the xgo channel prompt body."""
        return (
            f"\n=== xgo 机器狗规则 ===\n"
            f"\n"
            f"在你的交织 CTML 中，机器狗使用 <xgo:action action_name=\"...\"/> 命令。\n"
            f"在每个音乐段落中穿插 1-2 个机器狗动作，和 dance/灯光命令交织排列。\n"
            f"\n"
            f"🚫 绝对禁止的 xgo 动作（不要用！）：\n"
            f"  - bark（叫声）—— 干扰听歌，全程不要叫\n"
            f"  - pee（撒尿）—— 不雅观，绝对不要\n"
            f"✅ 推荐动作：wave_hand, stretch, dance, squat, stand_up, "
            f"turn_around, sit_down, handshake, push_up, crawl 等肢体动作\n"
        )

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

            has_tracks = bool(song.get("tracks"))
            choreo_hint = ""
            if not has_tracks:
                choreo_hint = (
                    " 播放时自动编排 Reachy Mini 舞蹈。"
                )
            try:
                CommandUtil.send_input_signal(
                    f"歌曲已就绪: '{song['title']} - {song['artist']}'"
                    f"（BPM={song['bpm']}，{song['duration_s']}秒）。"
                    f"使用 play_music(query='{query}') 播放。{choreo_hint}",
                    description=f"music_ready:{query}",
                )
            except Exception:
                self.logger.exception("Failed to send music_ready signal")

        except Exception as e:
            task["state"] = "failed"
            task["error"] = str(e)
            self.logger.exception("Download failed for '%s'", query)

    async def _prepare_song(self, result: dict) -> dict | None:
        bvid = result.get("bvid", "")
        title = Music._strip_html(result.get("title", "未知"))
        artist = result.get("author", "未知")

        cached = self._cache.lookup_by_bvid(bvid)
        if cached and cached.get("bpm") and cached.get("beat_times") is not None:
            return {
                "title": cached["title"], "artist": cached["artist"],
                "bpm": cached["bpm"], "duration_s": cached.get("duration_s", 0),
                "beat_times": cached.get("beat_times", []),
                "local_path": cached["local_path"], "bvid": bvid,
                "rms_mean": cached.get("rms_mean", 0),
                "rms_var": cached.get("rms_var", 0),
                "centroid_mean": cached.get("centroid_mean", 0),
                "centroid_var": cached.get("centroid_var", 0),
                "zcr_mean": cached.get("zcr_mean", 0),
            }

        dur_str = result.get("duration", "")
        if dur_str:
            try:
                parts = dur_str.split(":")
                total_sec = int(parts[0]) * 60 + int(parts[1]) if len(parts) == 2 else 0
                if total_sec > _MAX_SINGLE_SONG_DURATION:
                    self.logger.info("Skipping %s — duration %s exceeds max", title, dur_str)
                    return None
            except (ValueError, IndexError):
                pass

        audio_url = await asyncio.to_thread(self._get_audio_url, bvid)
        if not audio_url:
            self.logger.warning("No audio URL for %s (%s)", title, bvid)
            return None

        safe_name = re.sub(r'[^\w\-]', '_', title)[:50]
        cache_file = self._cache._dir / f"{safe_name}_{int(time.time())}.m4a"

        ok = await asyncio.to_thread(self._download_audio, audio_url, cache_file)
        if not ok:
            cache_file.unlink(missing_ok=True)
            return None

        info = await asyncio.to_thread(_analyze_audio, str(cache_file), logger=self.logger)
        duration_s = info.get("duration_s", 0)

        if duration_s > _MAX_SINGLE_SONG_DURATION:
            self.logger.info("Skipping %s — duration %.0fs exceeds max", title, duration_s)
            cache_file.unlink(missing_ok=True)
            return None

        return {
            "title": title, "artist": artist,
            "bpm": info.get("bpm", 0), "duration_s": duration_s,
            "beat_times": info.get("beat_times", []),
            "local_path": str(cache_file), "bvid": bvid,
            # Audio features for mood inference.
            "rms_mean": info.get("rms_mean", 0),
            "rms_var": info.get("rms_var", 0),
            "centroid_mean": info.get("centroid_mean", 0),
            "centroid_var": info.get("centroid_var", 0),
            "zcr_mean": info.get("zcr_mean", 0),
        }

    # ==================================================================
    # Internal — playback lifecycle
    # ==================================================================

    async def _stop_current(self) -> None:
        if self._choreo_task and not self._choreo_task.done():
            self._choreo_task.cancel()
            self._choreo_task = None
        if self._current_song is not None:
            await self._sound.stop_sound()
        self._current_song = None

    def _on_playback_finish(self, source: str) -> None:
        if self._loop is None or self._current_song is None:
            return
        asyncio.run_coroutine_threadsafe(self._handle_playback_end(), self._loop)

    async def _handle_playback_end(self) -> None:
        if self._choreo_task and not self._choreo_task.done():
            self._choreo_task.cancel()
            self._choreo_task = None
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
    # Internal — Bilibili API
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
                self.logger.warning("Failed to warm Bilibili session")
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
            self.logger.warning("Bilibili search request failed: %s", e)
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
            self.logger.exception("Failed to get audio URL for bvid=%s", bvid)
        return None

    def _download_audio(self, audio_url: str, dest: Path) -> bool:
        try:
            resp = self._get_session().get(audio_url, timeout=60, stream=True)
            resp.raise_for_status()
            with open(dest, "wb") as f:
                f.writelines(resp.iter_content(chunk_size=8192))
            return True
        except Exception:
            self.logger.exception("Failed to download audio to %s", dest)
            return False
