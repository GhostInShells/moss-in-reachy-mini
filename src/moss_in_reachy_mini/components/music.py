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
from ghoshell_common.contracts import Workspace
from ghoshell_container import INSTANCE, IoCContainer, Provider
from ghoshell_moss import Message, Text
from reachy_mini_dances_library import DanceMove
from reachy_mini_dances_library.collection.dance import AVAILABLE_MOVES

from framework.abcd.agent_event import CTMLAgentEvent, ReactAgentEvent, ProgramInputAgentEvent
from framework.abcd.agent_hub import EventBus
from framework.moss_contrib.ctml_repo import CtmlRepo
from moss_in_reachy_mini.components.sound import Sound

logger = logging.getLogger(__name__)

# Performance mode constants
_LOOP_TARGET_SECONDS = 20.0  # loop 模式每个循环单元的目标时长（秒）

# auto 模式舞蹈列表（按 BPM 分快慢）
_AUTO_FAST_DANCES = [
    "headbanger_combo", "chicken_peck", "yeah_nod", "neck_recoil",
    "grid_snap", "sharp_side_tilt", "chin_lead",
]
_AUTO_SLOW_DANCES = [
    "pendulum_swing", "side_to_side_sway", "simple_nod", "head_tilt_roll",
    "groovy_sway_and_roll", "uh_huh_tilt", "side_glance_flick",
]
_AUTO_RGB_MODES = ["all", "alter", "running", "gradient", "meteor", "sparkle", "bounce", "strobe", "fire", "chase_clear", "cylon", "heartbeat", "disco", "rainbow_pulse"]

_BILIBILI_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Referer": "https://www.bilibili.com",
}

# Max duration (seconds) for a single song. Longer clips are likely compilations.
_MAX_SINGLE_SONG_DURATION = 600

# Head reset after each dance adds ~0.5s
_HEAD_RESET_OVERHEAD = 0.5

# ------------------------------------------------------------------
# Audio analysis
# ------------------------------------------------------------------


def _analyze_audio(path: str) -> dict:
    """Analyze a local audio file and return duration_s, bpm, and beat_times."""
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
            arr = frame.to_ndarray().mean(axis=0)  # mono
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
# MusicSearch class
# ------------------------------------------------------------------


class MusicSearch:
    """Search music via Bilibili and play through the existing Sound component."""

    def __init__(self, sound: Sound, workspace: Workspace, eventbus: EventBus, ctml_repo: CtmlRepo) -> None:
        self._sound = sound
        self._eventbus = eventbus
        self._ctml_repo = ctml_repo
        self._emotion_descriptions: dict[str, str] = self._load_emotion_descriptions(workspace)
        self._cache_dir = Path(workspace.runtime().abspath()) / "music_cache"
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self._cache_dir / "index.json"
        self._index: dict = self._load_index()
        self._session: requests.Session | None = None

        # Playlist state
        self._playlist: list[dict] = []
        self._playlist_index: int = 0
        self._current_song: dict | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

        # Beat-sync: playback start time (monotonic) for beat alignment
        self._playback_start_time: float | None = None

        # Prefetch state
        self._pending_results: list[dict] = []  # Search results not yet downloaded
        self._prefetch_task: asyncio.Task | None = None

        # Duration limiting
        self._duration_timer: asyncio.Task | None = None
        self._per_song_duration: float = -1.0  # -1 means play full song

        # Continuous mode: when True, system prompts LLM to pick next song after each finishes
        self._continuous: bool = False

        # Guard flag: prevents _on_playback_finish callback from firing during intentional stops
        self._stopping: bool = False

        # Set by stop_music() to reject stale continuous callbacks from queued events
        self._music_stopped: bool = False

        # Last successfully played song — retained after playback ends for save_performance
        self._last_song: dict | None = None

        # Whether to skip saved choreography and regenerate (set per play_music call)
        self._refresh: bool = False

        # auto/loop mode background task
        self._perf_task: asyncio.Task | None = None

        # Register playback finish callback
        self._sound.set_on_finish(self._on_playback_finish)

    # ------------------------------------------------------------------
    # Cache helpers
    # ------------------------------------------------------------------

    def _load_index(self) -> dict:
        if self._index_path.exists():
            try:
                return json.loads(self._index_path.read_text(encoding="utf-8"))
            except Exception:
                logger.warning("Failed to load music cache index, starting fresh")
        return {}

    @staticmethod
    def _load_emotion_descriptions(workspace: Workspace) -> dict[str, str]:
        """从 reachy_mini_emotions/*.json 读取每个 emotion 的 description 字段。返回 {name: description}"""
        result = {}
        try:
            storage = workspace.configs().sub_storage("reachy_mini_emotions")
            for filename in storage.dir("", False):
                if not filename.endswith(".json"):
                    continue
                name = filename[:-5]  # strip .json
                try:
                    data = json.loads(storage.get(filename))
                    desc = data.get("description", "")
                    if desc:
                        result[name] = desc
                except Exception:
                    pass
        except Exception:
            logger.warning("Failed to load emotion descriptions")
        return result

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

    # ------------------------------------------------------------------
    # Bilibili session + search + audio extraction (synchronous)
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # Song download + analyze
    # ------------------------------------------------------------------

    async def _prepare_song(self, result: dict) -> dict | None:
        """Download and analyze a single search result. Returns song dict or None."""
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

    # ------------------------------------------------------------------
    # Prefetch: download next song in background while current plays
    # ------------------------------------------------------------------

    async def _prefetch_next(self) -> None:
        """Download and analyze the next pending search result in background."""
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
        """Start a background prefetch task if there are pending results."""
        if not self._pending_results:
            return
        if self._prefetch_task and not self._prefetch_task.done():
            return
        self._prefetch_task = asyncio.create_task(self._prefetch_next())

    # ------------------------------------------------------------------
    # Playback finish callback & playlist progression
    # ------------------------------------------------------------------

    async def _reset_playback(self) -> None:
        """Stop music and clear ALL playback/playlist state. Called at the start of every play_music."""
        # Cancel duration timer
        if self._duration_timer and not self._duration_timer.done():
            self._duration_timer.cancel()
            self._duration_timer = None
        # Cancel prefetch
        if self._prefetch_task and not self._prefetch_task.done():
            self._prefetch_task.cancel()
            self._prefetch_task = None
        # Cancel auto/loop performance task
        if self._perf_task and not self._perf_task.done():
            self._perf_task.cancel()
            self._perf_task = None
        # Stop sound with _stopping guard so callback is a no-op
        if self._current_song is not None:
            self._stopping = True
            await self._sound.stop_sound()
            self._stopping = False
        # Clear all state
        self._current_song = None
        self._playback_start_time = None
        self._playlist = []
        self._playlist_index = 0
        self._pending_results = []
        self._per_song_duration = -1.0

    def _on_playback_finish(self, source: str) -> None:
        """Called from file_player worker thread when playback finishes normally."""
        if self._loop is None or self._current_song is None or self._stopping:
            return
        asyncio.run_coroutine_threadsafe(self._handle_song_finish(), self._loop)

    def _start_duration_timer(self, song: dict) -> float:
        """Start duration timer if per_song_duration is set. Returns the effective remaining_s."""
        song_dur = song.get("duration_s", 0)
        if self._per_song_duration > 0:
            remaining_s = min(self._per_song_duration, song_dur)
            if remaining_s < song_dur:
                self._duration_timer = asyncio.create_task(
                    self._stop_after_duration(remaining_s)
                )
            return remaining_s
        return song_dur

    async def _handle_song_finish(self) -> None:
        """Handle song finish: play next in playlist or notify end."""
        if self._current_song is None:
            return  # Already handled or reset — nothing to do
        # Cancel any duration timer
        if self._duration_timer and not self._duration_timer.done():
            self._duration_timer.cancel()
            self._duration_timer = None
        # Clear remaining dance commands from previous song
        # In loop mode, the CTML loop primitive will still be running after the song ends — interrupt it
        mode = os.getenv("REACHY_MINI_PERFORMANCE_MODE", "rich")
        if mode == "loop":
            await self._eventbus.put(CTMLAgentEvent(
                ctml='<interrupt/><clear chan="reachy_mini"/>',
                priority=2,
            ))
        else:
            await self._eventbus.put(CTMLAgentEvent(
                ctml='<clear chan="reachy_mini"/>',
                priority=2,
            ))

        self._playlist_index += 1

        if self._playlist_index < len(self._playlist):
            # More songs ready — transition to next
            prev = self._current_song
            next_song = self._playlist[self._playlist_index]
            self._current_song = next_song
            self._last_song = next_song

            await self._sound.play_sound(next_song["local_path"])
            self._playback_start_time = time.monotonic()
            remaining_s = self._start_duration_timer(next_song)

            # Push transition speech, then choreography for new song
            await self._push_song_transition_event(prev, next_song)
            await self._dispatch_choreography_event(next_song, remaining_s=remaining_s)

            # Prefetch the one after that
            self._start_prefetch()

        elif self._pending_results:
            # Next song not in playlist yet — download now
            prev = self._current_song
            song = None
            while self._pending_results and song is None:
                result = self._pending_results.pop(0)
                song = await self._prepare_song(result)

            if song:
                self._playlist.append(song)
                self._current_song = song
                self._last_song = song
                await self._sound.play_sound(song["local_path"])
                self._playback_start_time = time.monotonic()
                remaining_s = self._start_duration_timer(song)
                await self._push_song_transition_event(prev, song)
                await self._dispatch_choreography_event(song, remaining_s=remaining_s)
                self._start_prefetch()
            else:
                # All remaining downloads failed
                last = self._current_song
                self._current_song = None
                self._playback_start_time = None
                self._playlist = []
                self._playlist_index = 0
                self._pending_results = []
                await self._push_song_end_event(last["title"], last["artist"])
        else:
            # No more songs in playlist
            last = self._current_song
            self._current_song = None
            self._playback_start_time = None
            self._playlist = []
            self._playlist_index = 0
            await self._push_song_end_event(last["title"], last["artist"])

    async def _push_song_end_event(self, title: str, artist: str) -> None:
        """Notify the LLM that a song has finished playing."""
        if self._continuous:
            prompt = (
                f"歌曲 {title} - {artist} 已播放完毕。"
                f"\n请简短自然地评价这首歌（一两句话即可），不要重复固定话术，"
                f"然后继续用play_music选择下一首歌并播放，不要停下来问用户。"
            )
        else:
            prompt = (
                f"歌曲 {title} - {artist} 已播放完毕。"
                f"\n请简短自然地评价这首歌（一两句话即可），不要重复固定话术。"
                f"\n可以问问用户还想听什么。"
            )
        await self._eventbus.put(ReactAgentEvent(
            messages=[Message.new(role="system").with_content(Text(text=prompt))],
            priority=0,
        ))

    async def _push_song_transition_event(self, prev: dict, next_song: dict) -> None:
        """Push a ReactAgentEvent for the LLM to speak a transition line."""
        prompt = (
            f"歌曲 {prev['title']} - {prev['artist']} 播完了。"
            f"\n现在开始播放: {next_song['title']} - {next_song['artist']}。"
            f"\n请用一句话自然过渡（简短评价上一首或期待下一首）。"
            f"\n**只说一句过渡语，不要输出dance/emotion等CTML动作标签**，编舞请求会单独发给你。"
        )
        await self._eventbus.put(ReactAgentEvent(
            messages=[Message.new(role="system").with_content(Text(text=prompt))],
            priority=1,
        ))

    # ------------------------------------------------------------------
    # Choreography dispatch (rich / loop / auto)
    # ------------------------------------------------------------------

    @staticmethod
    def _loop_unit_duration(bpm: int) -> float:
        """计算 loop 模式每个循环单元的时长（秒），对齐到4拍小节。"""
        beat_dur = 60.0 / bpm if bpm > 0 else 0.5
        loop_beats = max(8, round(_LOOP_TARGET_SECONDS / beat_dur / 4) * 4)
        return round(loop_beats * beat_dur, 1)

    async def _dispatch_choreography_event(self, song: dict, remaining_s: float | None = None) -> None:
        """根据 REACHY_MINI_PERFORMANCE_MODE 分发到对应的编排策略。"""
        mode = os.getenv("REACHY_MINI_PERFORMANCE_MODE", "rich")
        if mode == "loop":
            await self._start_loop_choreography(song, remaining_s)
        elif mode == "auto":
            bpm = song.get("bpm", 120)
            dur = remaining_s if remaining_s is not None else song.get("duration_s", 0)
            self._perf_task = asyncio.create_task(self._run_auto_choreography(bpm, dur))
        else:
            # rich 模式：有保存的编排且不强制刷新时直接复用
            bvid = song.get("bvid", "")
            save_name = f"song_{bvid}" if bvid else None
            if save_name and not self._refresh and self._ctml_repo.has_ctml(save_name):
                logger.info("Using saved choreography for %s (%s)", song.get("title", ""), save_name)
                await self._eventbus.put(CTMLAgentEvent(
                    ctml=f'<execute_ctml name="{save_name}"/>',
                    priority=2,
                ))
            else:
                await self._push_rich_choreography_event(song, remaining_s)

    async def _push_rich_choreography_event(self, song: dict, remaining_s: float | None = None, save_name: str | None = None) -> None:
        """rich 模式：让 LLM 一次性编排整首歌，直接内联输出执行。"""
        from moss_in_reachy_mini.components.body import EMOJI_MAP
        title = song.get("title", "")
        artist = song.get("artist", "")
        bpm = song.get("bpm", 0)
        duration_s = remaining_s if remaining_s is not None else song.get("duration_s", 0)
        beat_dur = round(60.0 / bpm, 2) if bpm > 0 else 0.5
        bar_dur = round(beat_dur * 4, 2)

        # 根据 BPM 判断歌曲能量风格
        if bpm >= 130:
            energy = "高能快歌"
            style_hint = "节奏密集、爆发力强"
        elif bpm >= 90:
            energy = "中等节奏"
            style_hint = "律动感强、张弛有度"
        else:
            energy = "慢歌/抒情"
            style_hint = "情感丰富、节奏舒缓"

        # Build dance duration table with style tags (全部 20 种，标签仅供参考)
        internal_beat_dur = 60.0 / DanceMove.default_bpm
        _DANCE_STYLE = {
            "headbanger_combo":    "高能爆发",
            "chicken_peck":        "高能爆发",
            "yeah_nod":            "高能爆发",
            "neck_recoil":         "高能爆发",
            "grid_snap":           "高能爆发",
            "sharp_side_tilt":     "高能爆发",
            "side_to_side_sway":   "律动流畅",
            "groovy_sway_and_roll":"律动流畅",
            "chin_lead":           "律动流畅",
            "uh_huh_tilt":         "律动流畅",
            "side_glance_flick":   "律动流畅",
            "pendulum_swing":      "律动流畅",
            "simple_nod":          "趣味个性",
            "head_tilt_roll":      "趣味个性",
            "dizzy_spin":          "趣味个性",
            "stumble_and_recover": "趣味个性",
            "polyrhythm_combo":    "长段展示",
            "interwoven_spirals":  "长段展示",
            "side_peekaboo":       "长段展示",
            "jackson_square":      "长段展示",
        }
        dance_lines = []
        for name, move in AVAILABLE_MOVES.items():
            _func, _params, meta = move
            beats = meta.get("default_duration_beats", 4)
            total_dur = round(internal_beat_dur * beats + _HEAD_RESET_OVERHEAD, 1)
            tag = _DANCE_STYLE.get(name, "")
            dance_lines.append(f"  {name}: {total_dur}s [{tag}]")
        dance_table = "\n".join(dance_lines)

        # 构建 emoji → 动作描述 的完整列表（从 json 文件读取）
        from moss_in_reachy_mini.components.body import EMOJI_MAP
        all_valid = set(EMOJI_MAP.keys())
        # name→emoji 反查表
        name_to_emoji = {v: k for k, v in EMOJI_MAP.items()}
        emoji_lines = []
        for name, desc in sorted(self._emotion_descriptions.items()):
            emoji = name_to_emoji.get(name)
            if emoji and emoji in all_valid:
                emoji_lines.append(f"  {emoji} ({name}): {desc}")
        emoji_table = "\n".join(emoji_lines)

        # 估算段落时间轴
        intro_end = round(duration_s * 0.12, 1)
        verse_end = round(duration_s * 0.45, 1)
        chorus_end = round(duration_s * 0.75, 1)
        bridge_end = round(duration_s * 0.88, 1)
        outro_end = round(duration_s, 1)

        prompt = (
            f"歌曲《{title}》- {artist} 正在播放。\n"
            f"风格：{energy}（BPM={bpm}，{style_hint}）\n"
            f"剩余时长：{duration_s}秒，每拍：{beat_dur}s，每小节（4拍）：{bar_dur}s\n"
            f"\n"
            f"=== 动作语义 ===\n"
            f"你有三类物理动作可以自由组合，每类都有明确的身体语言意图：\n"
            f"\n"
            f"【dance】持续 2.6~5.8s 的完整律动段，身体做节拍性的循环或连续运动。\n"
            f"  用在：需要持续律动感的拍段，一个 dance 覆盖 1~2 小节\n"
            f"\n"
            f"【emotion】持续约 1.5s 的瞬间姿态定格，像舞台上的一个 pose 或表情瞬间。\n"
            f"  emotion 是比 dance 更短、更灵活的动作单元，可以单独使用，也可以连续叠加 2~3 个。\n"
            f"  多个 emotion 连续叠加：快速变换 pose，制造高密度的表情变化\n"
            f"  emotion 在节拍强点出现：踩准拍点的一瞬间定格，比 dance 更精准地命中节拍\n"
            f"  用在：段落开头的姿态宣示、强拍节点的爆发、dance 之间的衔接、尾奏的收束\n"
            f"\n"
            f"【head_move + antennas_move】身体局部的细节律动，叠加在 dance/emotion 空隙里。\n"
            f"  head_move（yaw -60~+60°，pitch -40~+40°）：甩头、点头、侧看，强化节拍感\n"
            f"  antennas_move（left/right 0.0~1.0）：天线摆动，增加活泼感和情绪层次\n"
            f"  参数每次都要变，不要重复相同数值\n"
            f"\n"
            f"=== 段落策略（仅参考，按你对歌曲的感受调整）===\n"
            f"  前奏 0s~{intro_end}s：antennas 低压蓄力，sleep 留白，RGB: running/chase_clear\n"
            f"  主歌 {intro_end}s~{verse_end}s：律动流畅类 dance + 情感/开放类 emotion 自由组合\n"
            f"  副歌 {verse_end}s~{chorus_end}s：爆发舞动类 emotion 密集出现，高能 dance，RGB: all/disco/strobe\n"
            f"  bridge {chorus_end}s~{bridge_end}s：个性/意外类 emotion，antennas 大幅摆动，RGB: heartbeat/rainbow_pulse\n"
            f"  尾奏 {bridge_end}s~{outro_end}s：sleep 留白，收势类 emotion 结束\n"
            f"\n"
            f"=== 舞蹈动作库（全部可用）===\n"
            f"{dance_table}\n"
            f"\n"
            f"=== emotion 动作库（全部可用，每种都是真实物理动作）===\n"
            f"{emoji_table}\n"
            f"用法：<reachy_mini:emotion emoji=\"💃\"/>\n"
            f"\n"
            f"=== RGB 灯光（随段落切换，每段 duration ≤ {round(beat_dur * 16, 1)}s）===\n"
            f"<rgb:bpm_flash bpm={bpm} mode=... duration=.../>\n"
            f"  前奏/间奏: running, chase_clear, bounce\n"
            f"  主歌: alter, gradient, heartbeat, cylon\n"
            f"  副歌/高潮: all, disco, strobe, meteor, sparkle\n"
            f"  bridge: heartbeat, rainbow_pulse, fire\n"
            f"  慢歌通用: fire, gradient, rainbow_pulse\n"
            f"\n"
            f"=== 机械臂（**必须**穿插）===\n"
            f"<jetarm:motion .../>\n"
            f"=== 机器狗（**必须**穿插）===\n"
            f"叫声：<xgo:bark .../>\n"
            f"动作：<xgo:action .../>或者是<xgo:move .../>\n"
            f"\n"
            f"=== 节拍停顿 ===\n"
            f"<sleep duration=\"{beat_dur}\"/>（一拍）  <sleep duration=\"{bar_dur}\"/>（一小节）\n"
            f"\n"
            f"=== 编排原则 ===\n"
            f"1. 总时长覆盖 {duration_s}s，逐个写出每个动作，不要用 loop\n"
            f"2. 根据音乐感受自由决定每个位置用 dance 还是 emotion，不受固定比例约束\n"
            f"   —— 副歌高潮可以连续多个 emotion 密集爆发，主歌可以 dance 为主偶尔插 emotion\n"
            f"   —— 让每个动作的出现都有音乐上的理由，而不是按规则填空\n"
            f"3. dance 尽量用到多种不同动作，不连续重复同一个\n"
            f"4. emotion 的 emoji 尽量丰富多变，同一 emoji 不要反复出现\n"
            f"5. 不同段落的动作组合要有明显的情绪对比\n"
            f"6. 不要说话，只输出 CTML 动作标签\n"
        )
        if save_name:
            prompt += (
                f"11. **必须**：把所有动作序列整体包在 <save_ctml name=\"{save_name}\">...</save_ctml> 里，"
                f"系统会自动保存并执行\n"
            )
        logger.info("Pushing rich choreography for %s (BPM=%d, %.1fs)", title, bpm, duration_s)
        await self._eventbus.put(ProgramInputAgentEvent(
            prompt=Message.new(role="system").with_content(Text(text=prompt)),
            priority=0,
        ))

    async def _start_loop_choreography(self, song: dict, remaining_s: float | None = None) -> None:
        """loop 模式：让 LLM 生成一个循环单元并保存，后台任务直接 replay 不再调用 LLM。"""
        bpm = song.get("bpm", 0)
        total_s = remaining_s if remaining_s is not None else song.get("duration_s", 0)
        loop_dur = self._loop_unit_duration(bpm)

        # 清除上一首歌的 music_loop，确保新歌生成新序列
        self._ctml_repo.delete_ctml("music_loop")

        # 先为全曲发一个覆盖整体时长的 RGB 命令（非阻塞后台运行）
        rgb_mode = random.choice(_AUTO_RGB_MODES)
        await self._eventbus.put(CTMLAgentEvent(
            ctml=f'<rgb:bpm_flash bpm="{bpm}" mode="{rgb_mode}" duration="{total_s}"/>',
            priority=2,
        ))

        await self._push_loop_unit_event(song, loop_dur)

        self._perf_task = asyncio.create_task(
            self._loop_repeat_task(song, loop_dur, total_s)
        )

    async def _push_loop_unit_event(self, song: dict, loop_dur: float) -> None:
        """loop 模式：向 LLM 请求一个循环单元，并要求 save_ctml 保存为 music_loop。"""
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
            f"=== 机械臂（**必须**加入）===\n"
            f"- <jetarm:motion .../>\n"
            f"=== 动作时长表 ===\n"
            f"{dance_table}\n"
            f"  emotion: ~1.5s  head_move: 由duration决定  antennas_move: 由duration决定\n"
            f"\n"
            f"=== 可用动作CTML命令 ===\n"
            f'- <reachy_mini:dance name="..."/>\n'
            f'- <reachy_mini:emotion emoji="..."/>\n'
            f'- <reachy_mini:head_move yaw=".." pitch=".." duration=".."/>\n'
            f'- <reachy_mini:antennas_move left=".." right=".." duration=".."/>\n'
            f"- <jetarm:motion .../>\n"
            f'- <sleep duration=".."/>  节拍停顿\n'
            f"\n"
            f"=== 编排要求 ===\n"
            f"1. 只生成约 {loop_dur} 秒的内容（不要超出），动作要多样\n"
            f"2. 用<sleep duration=\"{beat_dur}\"/>踩准节奏\n"
            f"3. **必须**包含至少1个jetarm:motion命令\n"
            f"4. **只输出** <save_ctml name=\"music_loop\">...动作序列...</save_ctml>，不要在外面再重复输出动作\n"
            f"5. 不要说话，只输出save_ctml标签\n"
        )
        logger.info("Pushing loop unit for %s (BPM=%d, loop=%.1fs)", title, bpm, loop_dur)
        await self._eventbus.put(ReactAgentEvent(
            messages=[Message.new(role="system").with_content(Text(text=prompt))],
            priority=0,
        ))

    async def _loop_repeat_task(self, song: dict, loop_dur: float, total_s: float) -> None:
        """轮询等待 LLM 保存 music_loop，然后发一次 loop 原语覆盖整首歌（避免输出翻倍导致截断）。"""
        try:
            poll_interval = 2.0
            max_wait = loop_dur + 15.0
            waited = 0.0
            while waited < max_wait:
                await asyncio.sleep(poll_interval)
                waited += poll_interval
                if not self._current_song:
                    return
                if self._ctml_repo.has_ctml("music_loop"):
                    break
            else:
                logger.warning("music_loop not saved within %.0fs, skipping loop repeat", max_wait)
                return

            loop_ctml = self._ctml_repo.get_ctml("music_loop")
            if not loop_ctml:
                return
            remaining_s = total_s - waited
            if remaining_s <= 0:
                return
            times = max(1, math.ceil(remaining_s / loop_dur))
            await self._eventbus.put(CTMLAgentEvent(
                ctml=f'<loop times="{times}">{loop_ctml}</loop>',
                priority=2,
            ))
        except asyncio.CancelledError:
            pass

    async def _run_auto_choreography(self, bpm: int, remaining_s: float) -> None:
        """auto 模式：程序化循环，按 BPM 发送固定 CTML 模板，不调用 LLM。"""
        beat_dur = 60.0 / bpm if bpm > 0 else 0.5
        dances = _AUTO_FAST_DANCES if bpm >= 100 else _AUTO_SLOW_DANCES
        # 每段 = 8 拍，与一次 bpm_flash 对齐
        seg_beats = 8
        seg_dur = round(beat_dur * seg_beats, 1)

        mode_idx = 0
        elapsed = 0.0
        try:
            while elapsed < remaining_s and self._current_song:
                dance = random.choice(dances)
                rgb_mode = _AUTO_RGB_MODES[mode_idx % len(_AUTO_RGB_MODES)]
                ant_pos = round(random.uniform(0.3, 1.0), 2)
                ctml = (
                    f'<reachy_mini:dance name="{dance}"/>'
                    f'<reachy_mini:antennas_move left="{ant_pos}" right="{1.0 - ant_pos}" duration="{beat_dur * 2}"/>'
                    f'<rgb:bpm_flash bpm="{bpm}" mode="{rgb_mode}" duration="{seg_dur}"/>'
                )
                await self._eventbus.put(CTMLAgentEvent(ctml=ctml, priority=2))
                mode_idx += 1
                await asyncio.sleep(seg_dur)
                elapsed += seg_dur
        except asyncio.CancelledError:
            pass


    async def _stop_after_duration(self, duration_s: float) -> None:
        """Stop playback after specified duration."""
        try:
            await asyncio.sleep(duration_s)
            if self._current_song is None:
                return
            # Set _stopping so the worker-thread callback becomes a no-op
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

    # ------------------------------------------------------------------
    # Context messages (music-playing state for LLM)
    # ------------------------------------------------------------------

    async def context_messages(self) -> List[Message]:
        """Return context messages about current music playback state."""
        if self._current_song is None:
            return []
        msg = Message.new(role="user", name="__music__")
        title = self._current_song.get("title", "")
        artist = self._current_song.get("artist", "")
        bpm = self._current_song.get("bpm", 0)
        total = len(self._playlist) + len(self._pending_results)
        idx = self._playlist_index + 1
        playlist_info = f"（第{idx}/{total}首）" if total > 1 else ""
        msg.with_content(
            Text(text=(
                f"⚠️ 音乐正在播放: {title} - {artist}{playlist_info}（BPM={bpm}）。"
                f"当收到编舞请求时，请用dance/emotion/head_move/antennas_move等CTML命令自由编排舞蹈动作。"
                f"编排过程中不要说话，只输出CTML动作标签。"
                f"歌曲结束时系统会自动通知你。"
            )),
        )
        return [msg]

    # ------------------------------------------------------------------
    # Public async API (exposed as CTML commands)
    # ------------------------------------------------------------------

    async def play_music(self, query: str, count: int = 1, duration: float = -1.0) -> str:
        """搜索并播放音乐。query 必须是具体的「歌手+歌名」或「歌名」。

        禁止将用户的模糊描述（如"下雨天适合听的歌"）直接作为 query。
        当用户给出心情/场景/风格描述时，先推荐具体歌曲，再用具体歌名调用。

        :param query: 具体歌名或歌手+歌名，如"周杰伦 晴天"、"光年之外"
        :param count: 播放歌曲数量，默认1
        :param duration: 不要传此参数，除非用户明确要求只听指定秒数。默认-1播完整首歌
        """
        continuous = False
        refresh = False
        self._loop = asyncio.get_running_loop()
        self._refresh = refresh

        # Reject stale continuous callbacks that arrive after stop_music
        if self._music_stopped:
            self._music_stopped = False
            if continuous:
                return "音乐已停止。"

        # Always reset ALL state first — clean slate for every play request
        await self._reset_playback()

        # Store session settings
        self._per_song_duration = duration
        if continuous:
            self._continuous = True
        # Don't set _continuous = False here; only stop_music clears it

        # 1. Check cache (single song)
        if count == 1:
            cached = self._lookup_cache(query)
            if cached and cached.get("local_path") and Path(cached["local_path"]).exists():
                local_path = cached["local_path"]
                if cached.get("bpm") and cached.get("beat_times") is not None:
                    info = {
                        "bpm": cached["bpm"],
                        "duration_s": cached.get("duration_s", 0),
                        "beat_times": cached.get("beat_times", []),
                    }
                else:
                    info = await asyncio.to_thread(_analyze_audio, local_path)
                    cached["bpm"] = info.get("bpm", 0)
                    cached["duration_s"] = info.get("duration_s", 0)
                    cached["beat_times"] = info.get("beat_times", [])
                    self._save_index()
                title = cached["title"]
                artist = cached["artist"]
                song = {
                    "title": title, "artist": artist,
                    "bpm": info["bpm"], "duration_s": info["duration_s"],
                    "beat_times": info["beat_times"], "local_path": local_path,
                }
                self._playlist = [song]
                self._playlist_index = 0
                self._current_song = song
                await self._sound.play_sound(local_path)
                self._playback_start_time = time.monotonic()
                remaining_s = self._start_duration_timer(song)
                await self._dispatch_choreography_event(song, remaining_s=remaining_s)
                return (
                    f"正在播放: {title} - {artist}（缓存）。"
                    f"时长: {remaining_s}秒，BPM: {info['bpm']}。"
                )

        # 2. Search Bilibili
        search_count = max(count * 2, 5)
        results = await asyncio.to_thread(self._search_bilibili, query, search_count)
        if not results:
            return f"没有找到 '{query}' 相关的音乐"

        # 3. Download ONLY the first song → play immediately
        first_song = None
        remaining_results = list(results)
        while remaining_results and first_song is None:
            result = remaining_results.pop(0)
            first_song = await self._prepare_song(result)

        if not first_song:
            return f"找到了 '{query}' 但无法获取可用的音频"

        # 4. Set up playlist with first song, save remaining for prefetch
        self._playlist = [first_song]
        self._playlist_index = 0
        self._current_song = first_song
        self._last_song = first_song
        # Keep up to (count - 1) remaining results for prefetch
        self._pending_results = remaining_results[:count - 1]

        # 5. Start playing immediately + push choreography event
        await self._sound.play_sound(first_song["local_path"])
        self._playback_start_time = time.monotonic()
        remaining_s = self._start_duration_timer(first_song)
        await self._dispatch_choreography_event(first_song, remaining_s=remaining_s)

        # 6. Start prefetching next song in background
        self._start_prefetch()

        # 7. Build result string
        total = 1 + len(self._pending_results)
        if total == 1:
            return (
                f"正在播放: {first_song['title']} - {first_song['artist']}。"
                f"时长: {remaining_s}秒，BPM: {first_song['bpm']}。"
            )
        return (
            f"正在播放: {first_song['title']} - {first_song['artist']}"
            f"（时长: {remaining_s}秒，BPM: {first_song['bpm']}）。"
            f"\n还有{len(self._pending_results)}首歌在后台准备中，会自动接续播放。"
        )

    async def search_music(self, query: str, count: int = 5) -> str:
        """搜索音乐返回结果列表，不自动播放。用于让用户选择。

        :param query: 搜索关键词，如"周杰伦"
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
        await self._sound.pause_sound()
        # Cancel background perf task and interrupt any running CTML loop/dance
        mode = os.getenv("REACHY_MINI_PERFORMANCE_MODE", "rich")
        if mode in ("loop", "auto"):
            if self._perf_task and not self._perf_task.done():
                self._perf_task.cancel()
                self._perf_task = None
            await self._eventbus.put(CTMLAgentEvent(
                ctml='<interrupt/>',
                priority=2,
            ))
        return "音乐已暂停。"

    async def stop_music(self) -> str:
        """停止音乐播放。"""
        self._music_stopped = True  # Block stale continuous callbacks
        await self._reset_playback()
        self._continuous = False  # Explicitly stop continuous mode
        # Interrupt any running CTML loop and clear reachy_mini channel
        await self._eventbus.put(CTMLAgentEvent(
            ctml='<interrupt/><clear chan="reachy_mini"/>',
            priority=2,
        ))
        return "音乐已停止。"

    async def save_performance(self) -> str:
        """保存当前（或最近播放）歌曲的舞蹈编排，以便下次播放同一首歌时直接复用，无需重新调用LLM。
        当用户表示"这段舞蹈跳得不错，保存下来"时调用。会重新生成一次编排并保存（近似版本）。
        仅在 rich 模式下有意义。
        """
        song = self._current_song or self._last_song
        if song is None:
            return "没有可保存的歌曲编排，请先播放一首歌。"
        bvid = song.get("bvid", "")
        if not bvid:
            return "无法获取歌曲ID，保存失败。"
        save_name = f"song_{bvid}"
        duration_s = song.get("duration_s", 0)
        logger.info("Saving performance for %s -> %s", song.get("title", ""), save_name)
        await self._push_rich_choreography_event(song, remaining_s=duration_s, save_name=save_name)
        return f"正在为《{song.get('title', '')}》重新生成并保存编排，下次播放时将直接复用。"

    async def resume_music(self) -> str:
        """恢复音乐播放，并继续配合动作。"""
        status = await asyncio.to_thread(self._sound._player.status)
        remaining_s = 0.0
        if status.duration_s and status.position_s:
            remaining_s = round(max(0, status.duration_s - status.position_s), 1)

        await self._sound.resume_sound()
        self._playback_start_time = time.monotonic()  # reset for beat-sync

        # Push a new choreography event with accurate remaining time
        if self._current_song and remaining_s > 0:
            await self._dispatch_choreography_event(self._current_song, remaining_s=remaining_s)

        return f"音乐已恢复播放，剩余约{remaining_s:.0f}秒。"


class MusicSearchProvider(Provider[MusicSearch]):
    def singleton(self) -> bool:
        return True

    def factory(self, con: IoCContainer) -> INSTANCE:
        sound = con.force_fetch(Sound)
        ws = con.force_fetch(Workspace)
        eventbus = con.force_fetch(EventBus)
        ctml_repo = con.force_fetch(CtmlRepo)
        return MusicSearch(sound, ws, eventbus, ctml_repo)
