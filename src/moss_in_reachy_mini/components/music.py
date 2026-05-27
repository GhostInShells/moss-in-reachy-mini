import asyncio
import json
import logging
import math
import os
import random
import re
import time
from pathlib import Path
from typing import List

import av
import librosa
import numpy as np
import requests
from ghoshell_moss import Message, Text
from ghoshell_moss.core.concepts.command import CommandTaskResult
from reachy_mini import ReachyMini
from reachy_mini_dances_library import DanceMove
from reachy_mini_dances_library.collection.dance import AVAILABLE_MOVES

from moss_in_reachy_mini.components.sound import Sound

logger = logging.getLogger(__name__)

_AUTO_FAST_DANCES = [
    "headbanger_combo", "chicken_peck", "yeah_nod", "neck_recoil",
    "grid_snap", "sharp_side_tilt", "chin_lead",
]
_AUTO_SLOW_DANCES = [
    "pendulum_swing", "side_to_side_sway", "simple_nod", "head_tilt_roll",
    "groovy_sway_and_roll", "uh_huh_tilt", "side_glance_flick",
]

# BPM >= threshold → fast dances, else slow
_BPM_FAST_THRESHOLD = 100

# loop 模式每个循环单元的目标时长（秒）
_LOOP_TARGET_SECONDS = 20.0

# Head reset after each dance adds ~0.5s
_HEAD_RESET_OVERHEAD = 0.5

# Max single song duration (longer = compilation, skip)
_MAX_SINGLE_SONG_DURATION = 600

_BILIBILI_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Referer": "https://www.bilibili.com",
}


# ------------------------------------------------------------------
# Audio analysis
# ------------------------------------------------------------------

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


# ------------------------------------------------------------------
# Music
# ------------------------------------------------------------------

class Music:
    """Music playback with choreography support.

    Commands are registered externally in WakenState.own_commands().
    """

    def __init__(
        self,
        sound: Sound,
        mini: ReachyMini,
        cache_dir: str | Path,
        emotions: dict | None = None,
        body=None,
        logger=None,
    ):
        self._sound = sound
        self._mini = mini
        self._body = body
        self._emotions = emotions or {}
        self.logger = logger or logging.getLogger("Music")

        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self._cache_dir / "index.json"
        self._index: dict = self._load_index()

        self._session: requests.Session | None = None

        # Playback state
        self._current_song: dict | None = None
        self._playlist: list[dict] = []
        self._playlist_index: int = 0
        self._pending_results: list[dict] = []
        self._prefetch_task: asyncio.Task | None = None
        self._perf_task: asyncio.Task | None = None
        self._duration_timer: asyncio.Task | None = None
        self._per_song_duration: float = -1.0

        self._stopping: bool = False
        self._playback_start_time: float | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

        # loop mode: stored dance names for replay
        self._loop_dances: list[str] = []
        self._loop_dance_index: int = 0

        self._sound.set_on_finish(self._on_playback_finish)

    # -- cache -----------------------------------------------------------------

    def _load_index(self) -> dict:
        if self._index_path.exists():
            try:
                return json.loads(self._index_path.read_text(encoding="utf-8"))
            except Exception:
                logger.warning("Failed to load music cache index, starting fresh")
        return {}

    def _save_index(self) -> None:
        self._index_path.write_text(
            json.dumps(self._index, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _lookup_cache_by_bvid(self, bvid: str) -> dict | None:
        for entry in self._index.values():
            if entry.get("bvid") == bvid and entry.get("local_path") and Path(entry["local_path"]).exists():
                return entry
        return None

    def _lookup_cache(self, query: str) -> dict | None:
        entry = self._index.get(query)
        if entry and entry.get("local_path") and Path(entry["local_path"]).exists():
            return entry
        return None

    # -- Bilibili --------------------------------------------------------------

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
                logger.warning("Failed to fetch Bilibili homepage for cookies")
        return self._session

    @staticmethod
    def _strip_html(text: str) -> str:
        return re.sub(r"<[^>]+>", "", text)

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

    # -- Song preparation ------------------------------------------------------

    async def _prepare_song(self, result: dict) -> dict | None:
        bvid = result["bvid"]
        title = self._strip_html(result.get("title", "未知"))
        artist = result.get("author", "未知")

        cached = self._lookup_cache_by_bvid(bvid)
        if cached and cached.get("bpm") and cached.get("beat_times") is not None:
            return {
                "title": cached["title"], "artist": cached["artist"],
                "bpm": cached["bpm"], "duration_s": cached.get("duration_s", 0),
                "beat_times": cached.get("beat_times", []),
                "local_path": cached["local_path"], "bvid": bvid,
            }

        audio_url = await asyncio.to_thread(self._get_audio_url, bvid)
        if not audio_url:
            logger.warning("No audio URL for %s (%s)", title, bvid)
            return None

        safe_name = re.sub(r'[^\w\-]', '_', title)[:50]
        cache_file = self._cache_dir / f"{safe_name}_{int(time.time())}.m4a"
        ok = await asyncio.to_thread(self._download_audio, audio_url, cache_file)
        if not ok:
            return None

        info = await asyncio.to_thread(_analyze_audio, str(cache_file))
        duration_s = info.get("duration_s", 0)

        if duration_s > _MAX_SINGLE_SONG_DURATION:
            logger.info("Skipping %s — duration %.0fs exceeds max", title, duration_s)
            cache_file.unlink(missing_ok=True)
            return None

        self._index[bvid] = {
            "title": title, "artist": artist, "source": "bilibili",
            "bvid": bvid, "local_path": str(cache_file),
            "cached_at": int(time.time()),
            "bpm": info.get("bpm", 0), "duration_s": duration_s,
            "beat_times": info.get("beat_times", []),
        }
        self._save_index()

        return {
            "title": title, "artist": artist,
            "bpm": info.get("bpm", 0), "duration_s": duration_s,
            "beat_times": info.get("beat_times", []),
            "local_path": str(cache_file), "bvid": bvid,
        }

    # -- Playback lifecycle ----------------------------------------------------

    async def _reset_playback(self) -> None:
        if self._duration_timer and not self._duration_timer.done():
            self._duration_timer.cancel()
            self._duration_timer = None
        if self._prefetch_task and not self._prefetch_task.done():
            self._prefetch_task.cancel()
            self._prefetch_task = None
        if self._perf_task and not self._perf_task.done():
            self._perf_task.cancel()
            self._perf_task = None
        if self._current_song is not None:
            self._stopping = True
            await self._sound.stop_sound()
            self._stopping = False
        self._current_song = None
        self._playback_start_time = None
        self._playlist = []
        self._playlist_index = 0
        self._pending_results = []
        self._loop_dances = []
        self._loop_dance_index = 0

    def _on_playback_finish(self, source: str) -> None:
        if self._loop is None or self._current_song is None or self._stopping:
            return
        asyncio.run_coroutine_threadsafe(self._handle_song_finish(), self._loop)

    async def _handle_song_finish(self) -> None:
        if self._current_song is None:
            return
        if self._duration_timer and not self._duration_timer.done():
            self._duration_timer.cancel()
            self._duration_timer = None

        self._playlist_index += 1

        if self._playlist_index < len(self._playlist):
            next_song = self._playlist[self._playlist_index]
            self._current_song = next_song
            await self._sound.play_sound(next_song["local_path"])
            self._playback_start_time = time.monotonic()
            remaining_s = self._start_duration_timer(next_song)
            self._start_choreography(next_song, remaining_s)
        elif self._pending_results:
            song = None
            while self._pending_results and song is None:
                result = self._pending_results.pop(0)
                song = await self._prepare_song(result)
            if song:
                self._playlist.append(song)
                self._current_song = song
                await self._sound.play_sound(song["local_path"])
                self._playback_start_time = time.monotonic()
                remaining_s = self._start_duration_timer(song)
                self._start_choreography(song, remaining_s)
                self._start_prefetch()
            else:
                self._current_song = None
                self._playback_start_time = None
        else:
            self._current_song = None
            self._playback_start_time = None

    def _start_duration_timer(self, song: dict) -> float:
        song_dur = song.get("duration_s", 0)
        if self._per_song_duration > 0:
            remaining_s = min(self._per_song_duration, song_dur)
            if remaining_s < song_dur:
                self._duration_timer = asyncio.create_task(
                    self._stop_after_duration(remaining_s)
                )
            return remaining_s
        return song_dur

    async def _stop_after_duration(self, duration_s: float) -> None:
        try:
            await asyncio.sleep(duration_s)
            if self._current_song is None:
                return
            self._stopping = True
            await self._sound.stop_sound()
            self._stopping = False
            self._duration_timer = None
            await self._handle_song_finish()
        except asyncio.CancelledError:
            self._stopping = False
        except Exception:
            self._stopping = False
            logger.exception("Error in duration timer")

    # -- Prefetch --------------------------------------------------------------

    async def _prefetch_next(self) -> None:
        while self._pending_results:
            result = self._pending_results.pop(0)
            try:
                song = await self._prepare_song(result)
                if song is not None:
                    self._playlist.append(song)
                    logger.info("Prefetched: %s (%.0fs)", song["title"], song["duration_s"])
                    return
            except Exception:
                logger.exception("Prefetch failed for %s", result.get("title", "?"))

    def _start_prefetch(self) -> None:
        if not self._pending_results:
            return
        if self._prefetch_task and not self._prefetch_task.done():
            return
        self._prefetch_task = asyncio.create_task(self._prefetch_next())

    # -- Choreography dispatch -------------------------------------------------

    def _start_choreography(self, song: dict, remaining_s: float) -> None:
        mode = os.getenv("REACHY_MINI_PERFORMANCE_MODE", "rich")
        bpm = song.get("bpm", 120)
        if mode == "auto":
            self._perf_task = asyncio.create_task(
                self._run_auto_choreography(bpm, remaining_s)
            )
        elif mode == "loop":
            self._perf_task = asyncio.create_task(
                self._run_loop_choreography(bpm, remaining_s)
            )

    # -- Choreography: rich prompt (returned to LLM via CommandTaskResult) ------

    def _build_choreography_prompt(self, song: dict) -> Message:
        from moss_in_reachy_mini.components.body import EMOJI_MAP

        title = song.get("title", "")
        artist = song.get("artist", "")
        bpm = song.get("bpm", 0)
        duration_s = song.get("duration_s", 0)
        beat_dur = round(60.0 / bpm, 2) if bpm > 0 else 0.5
        bar_dur = round(beat_dur * 4, 2)

        if bpm >= 130:
            energy = "高能快歌"
            style_hint = "节奏密集、爆发力强"
        elif bpm >= 90:
            energy = "中等节奏"
            style_hint = "律动感强、张弛有度"
        else:
            energy = "慢歌/抒情"
            style_hint = "情感丰富、节奏舒缓"

        internal_beat_dur = 60.0 / DanceMove.default_bpm
        dance_lines = []
        for name, move in AVAILABLE_MOVES.items():
            _func, _params, meta = move
            beats = meta.get("default_duration_beats", 4)
            total_dur = round(internal_beat_dur * beats + _HEAD_RESET_OVERHEAD, 1)
            dance_lines.append(f"  {name}: {total_dur}s")
        dance_table = "\n".join(dance_lines)

        name_to_emoji = {v: k for k, v in EMOJI_MAP.items()}
        emoji_lines = []
        for name, desc in sorted(self._emotions.items()):
            emoji = name_to_emoji.get(name)
            if emoji and emoji in EMOJI_MAP:
                emoji_lines.append(f"  {emoji}: {desc}")
        emoji_table = "\n".join(emoji_lines) if emoji_lines else "（无额外描述）"

        prompt = (
            f"歌曲《{title}》- {artist} 正在播放。\n"
            f"风格：{energy}（BPM={bpm}，{style_hint}）\n"
            f"时长：{duration_s}秒，每拍：{beat_dur}s，每小节（4拍）：{bar_dur}s\n"
            f"\n"
            f"请为这首歌编排舞蹈动作。使用以下命令：\n"
            f"- dance(name=\"...\")  持续2.6~5.8s的完整律动段\n"
            f"- emotion(emoji=\"...\")  约1.5s的姿态定格\n"
            f"- head_move(yaw=..., pitch=..., duration=...)  头部律动\n"
            f"- antennas_move(left=..., right=..., duration=...)  天线摆动\n"
            f"\n"
            f"=== 舞蹈动作库 ===\n"
            f"{dance_table}\n"
            f"\n"
            f"=== emotion 动作库 ===\n"
            f"{emoji_table}\n"
            f"\n"
            f"=== 编排原则 ===\n"
            f"1. 总时长覆盖约 {duration_s}s，合理安排动作密度\n"
            f"2. dance 尽量用到多种不同动作，不连续重复同一个\n"
            f"3. emotion 的 emoji 尽量丰富多变\n"
            f"4. 不同段落的动作组合要有明显的情绪对比\n"
            f"5. 现在就开始输出动作命令，不要说话\n"
        )
        return Message.new(name="__music_choreography__").with_content(Text(text=prompt))

    def _build_loop_prompt(self, song: dict, loop_dur: float) -> Message:
        title = song.get("title", "")
        artist = song.get("artist", "")
        bpm = song.get("bpm", 0)
        beat_dur = round(60.0 / bpm, 2) if bpm > 0 else 0.5

        internal_beat_dur = 60.0 / DanceMove.default_bpm
        dance_lines = []
        for name, move in AVAILABLE_MOVES.items():
            _func, _params, meta = move
            beats = meta.get("default_duration_beats", 4)
            total_dur = round(internal_beat_dur * beats + _HEAD_RESET_OVERHEAD, 1)
            dance_lines.append(f"  {name}: {total_dur}s")
        dance_table = "\n".join(dance_lines)

        prompt = (
            f"歌曲 {title} - {artist} 正在播放（BPM={bpm}）。\n"
            f"请为这首歌生成一个约 {loop_dur} 秒的循环动作单元，系统会自动把它重复到歌曲结束。\n"
            f"\n"
            f"=== 节拍信息 ===\n"
            f"每拍时长: {beat_dur}s（BPM={bpm}）；循环单元约 {loop_dur}s\n"
            f"\n"
            f"=== 动作时长表 ===\n"
            f"{dance_table}\n"
            f"  emotion: ~1.5s  head_move: 由duration决定  antennas_move: 由duration决定\n"
            f"\n"
            f"=== 编排要求 ===\n"
            f"1. 只生成约 {loop_dur} 秒的内容（不要超出），动作要多样\n"
            f"2. dance 尽量用到多种动作，不连续重复\n"
            f"3. 不要说话，只输出动作命令\n"
        )
        return Message.new(name="__music_loop__").with_content(Text(text=prompt))

    # -- Choreography: auto mode (programmatic) --------------------------------

    async def _run_auto_choreography(self, bpm: int, remaining_s: float) -> None:
        beat_dur = 60.0 / bpm if bpm > 0 else 0.5
        dances = _AUTO_FAST_DANCES if bpm >= _BPM_FAST_THRESHOLD else _AUTO_SLOW_DANCES
        seg_beats = 8
        seg_dur = round(beat_dur * seg_beats, 1)

        elapsed = 0.0
        try:
            while elapsed < remaining_s and self._current_song:
                dance = random.choice(dances)
                if self._body is not None:
                    await self._body.dance(dance)
                else:
                    await self._mini.async_play_move(DanceMove(dance))
                elapsed += seg_dur
        except asyncio.CancelledError:
            pass

    # -- Choreography: loop mode (programmatic repeat) -------------------------

    @staticmethod
    def _loop_unit_duration(bpm: int) -> float:
        beat_dur = 60.0 / bpm if bpm > 0 else 0.5
        loop_beats = max(8, round(_LOOP_TARGET_SECONDS / beat_dur / 4) * 4)
        return round(loop_beats * beat_dur, 1)

    async def _run_loop_choreography(self, bpm: int, remaining_s: float) -> None:
        """Replay stored loop dances. If none stored, fall back to auto mode."""
        beat_dur = 60.0 / bpm if bpm > 0 else 0.5
        seg_beats = 8
        seg_dur = round(beat_dur * seg_beats, 1)
        dances = _AUTO_FAST_DANCES if bpm >= _BPM_FAST_THRESHOLD else _AUTO_SLOW_DANCES

        elapsed = 0.0
        try:
            while elapsed < remaining_s and self._current_song:
                if self._loop_dances:
                    dance_name = self._loop_dances[self._loop_dance_index % len(self._loop_dances)]
                    self._loop_dance_index += 1
                else:
                    dance_name = random.choice(dances)

                if self._body is not None:
                    await self._body.dance(dance_name)
                else:
                    await self._mini.async_play_move(DanceMove(dance_name))
                elapsed += seg_dur
        except asyncio.CancelledError:
            pass

    # -- context_messages (passive state for LLM) ------------------------------

    async def context_messages(self) -> List[Message]:
        if self._current_song is None:
            return []
        title = self._current_song.get("title", "")
        artist = self._current_song.get("artist", "")
        bpm = self._current_song.get("bpm", 0)
        msg = Message.new(name="__music__").with_content(
            Text(text=(
                f"音乐正在播放: {title} - {artist}（BPM={bpm}）。"
                f"可以用dance/emotion/head_move/antennas_move命令自由编排舞蹈动作。"
                f"编排过程中不要说话，只输出动作命令。"
            )),
        )
        return [msg]

    # -- Public commands (registered in WakenState) ----------------------------

    async def play_music(self, query: str, count: int = 1, duration: float = -1.0) -> CommandTaskResult:
        """搜索并播放音乐。query 必须是具体的「歌手+歌名」或「歌名」。

        禁止将用户的模糊描述（如"下雨天适合听的歌"）直接作为 query。
        当用户给出心情/场景/风格描述时，先推荐具体歌曲，再用具体歌名调用。

        :param query: 具体歌名或歌手+歌名，如"周杰伦 晴天"
        :param count: 播放歌曲数量，默认1
        :param duration: 不要传此参数，除非用户明确要求只听指定秒数
        """
        self._loop = asyncio.get_running_loop()
        await self._reset_playback()
        self._per_song_duration = duration

        mode = os.getenv("REACHY_MINI_PERFORMANCE_MODE", "rich")

        # Check cache
        if count == 1:
            cached = self._lookup_cache(query)
            if cached and cached.get("local_path") and Path(cached["local_path"]).exists():
                local_path = cached["local_path"]
                if cached.get("bpm") and cached.get("beat_times") is not None:
                    info = {"bpm": cached["bpm"], "duration_s": cached.get("duration_s", 0),
                            "beat_times": cached.get("beat_times", [])}
                else:
                    info = await asyncio.to_thread(_analyze_audio, local_path)
                    cached["bpm"] = info.get("bpm", 0)
                    cached["duration_s"] = info.get("duration_s", 0)
                    cached["beat_times"] = info.get("beat_times", [])
                    self._save_index()

                song = {
                    "title": cached["title"], "artist": cached["artist"],
                    "bpm": info["bpm"], "duration_s": info["duration_s"],
                    "beat_times": info["beat_times"], "local_path": local_path,
                    "bvid": cached.get("bvid", ""),
                }
                self._playlist = [song]
                self._playlist_index = 0
                self._current_song = song
                await self._sound.play_sound(local_path)
                self._playback_start_time = time.monotonic()
                remaining_s = self._start_duration_timer(song)

                return self._build_play_result(song, remaining_s, mode)

        # Search Bilibili
        search_count = max(count * 2, 5)
        results = await asyncio.to_thread(self._search_bilibili, query, search_count)
        if not results:
            return CommandTaskResult(result=f"没有找到 '{query}' 相关的音乐")

        # Download first song, play immediately
        first_song = None
        remaining_results = list(results)
        while remaining_results and first_song is None:
            result = remaining_results.pop(0)
            first_song = await self._prepare_song(result)

        if not first_song:
            return CommandTaskResult(result=f"找到了 '{query}' 但无法获取可用的音频")

        self._playlist = [first_song]
        self._playlist_index = 0
        self._current_song = first_song
        self._pending_results = remaining_results[:count - 1]

        await self._sound.play_sound(first_song["local_path"])
        self._playback_start_time = time.monotonic()
        remaining_s = self._start_duration_timer(first_song)
        self._start_prefetch()

        return self._build_play_result(first_song, remaining_s, mode)

    def _build_play_result(self, song: dict, remaining_s: float, mode: str) -> CommandTaskResult:
        title = song.get("title", "")
        artist = song.get("artist", "")
        bpm = song.get("bpm", 0)
        result_text = f"正在播放: {title} - {artist}，BPM={bpm}，时长{remaining_s}秒"

        if mode == "auto":
            self._perf_task = asyncio.create_task(
                self._run_auto_choreography(bpm, remaining_s)
            )
            return CommandTaskResult(result=f"{result_text}（自动编舞）")

        if mode == "loop":
            loop_dur = self._loop_unit_duration(bpm)
            self._perf_task = asyncio.create_task(
                self._run_loop_choreography(bpm, remaining_s)
            )
            return CommandTaskResult(
                observe=True,
                result=f"{result_text}（loop模式，循环单元约{loop_dur}s）",
                messages=[self._build_loop_prompt(song, loop_dur)],
            )

        # rich mode
        return CommandTaskResult(
            observe=True,
            result=result_text,
            messages=[self._build_choreography_prompt(song)],
        )

    async def search_music(self, query: str, count: int = 5) -> str:
        """搜索音乐返回结果列表，不自动播放。

        :param query: 搜索关键词
        :param count: 返回的结果数量，默认5
        """
        results = await asyncio.to_thread(self._search_bilibili, query, count)
        if not results:
            return f"没有找到 '{query}' 相关的音乐"

        lines = [f"搜索 '{query}' 的结果:"]
        for i, item in enumerate(results, 1):
            title = item.get("title", "未知")
            author = item.get("author", "未知")
            duration = item.get("duration", "")
            lines.append(f"{i}. {title} - {author} ({duration})")
        return "\n".join(lines)

    async def pause_music(self) -> str:
        """暂停音乐播放。"""
        if self._perf_task and not self._perf_task.done():
            self._perf_task.cancel()
            self._perf_task = None
        await self._sound.pause_sound()
        return "音乐已暂停。"

    async def resume_music(self) -> str:
        """恢复音乐播放。"""
        await self._sound.resume_sound()
        self._playback_start_time = time.monotonic()

        if self._current_song:
            mode = os.getenv("REACHY_MINI_PERFORMANCE_MODE", "rich")
            bpm = self._current_song.get("bpm", 120)
            dur = self._current_song.get("duration_s", 0)
            if mode == "auto":
                self._perf_task = asyncio.create_task(
                    self._run_auto_choreography(bpm, dur)
                )
            elif mode == "loop":
                self._perf_task = asyncio.create_task(
                    self._run_loop_choreography(bpm, dur)
                )
        return "音乐已恢复播放。"

    async def stop_music(self) -> str:
        """停止音乐播放。"""
        await self._reset_playback()
        return "音乐已停止。"
