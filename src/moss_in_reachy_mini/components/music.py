"""Music search, download, playback with three-mode choreography.

Architecture
------------
download_music(query) — search + download + BPM analysis (background)
play_music(query)     — cache-only playback + choreography dispatch
context_messages()    — exposes download queue & ready songs to Ghost

Choreography modes (env REACHY_MINI_PERFORMANCE_MODE):
  auto  — code-driven random dance/emotion/head/antennas/rgb picks (default)
  rich  — Ghost receives a signal with the full prompt and outputs CTML inline
"""

import asyncio
import json
import logging
import os
import random
import re
import time
from pathlib import Path

import av
import librosa
import numpy as np
import requests
from ghoshell_moss import Message, Text, Observe
from ghoshell_moss.core import CommandUtil
from ghoshell_moss.core.concepts.channel import ChannelRuntime, ChannelCtx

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
# Mood vocabulary
# ======================================================================

VALID_MOODS = {"intro", "verse", "chorus", "bridge", "outro"}

# ======================================================================
# Dance pools (per mood)
# ======================================================================

_INTRO_DANCES = ["side_to_side_sway", "head_tilt_roll", "pendulum_swing"]
_VERSE_DANCES = ["groovy_sway_and_roll", "simple_nod", "uh_huh_tilt", "side_glance_flick"]
_CHORUS_DANCES = ["headbanger_combo", "chicken_peck", "neck_recoil", "grid_snap", "sharp_side_tilt", "chin_lead"]
_BRIDGE_DANCES = ["side_glance_flick", "uh_huh_tilt", "simple_nod", "pendulum_swing", "grid_snap"]
_OUTRO_DANCES = ["side_to_side_sway", "pendulum_swing", "simple_nod", "head_tilt_roll"]

_DANCE_POOLS: dict[str, list[str]] = {
    "intro": _INTRO_DANCES, "verse": _VERSE_DANCES, "chorus": _CHORUS_DANCES,
    "bridge": _BRIDGE_DANCES, "outro": _OUTRO_DANCES,
}

_INTRO_EMOTIONS = ["🧘", "😊", "🤔", "👀", "😶", "🧏"]
_VERSE_EMOTIONS = ["😊", "😎", "😏", "🎵", "✨", "🎶", "😌", "🤗"]
_CHORUS_EMOTIONS = ["😲", "🤩", "⚡", "🔥", "🥳", "💀", "😤", "🫨"]
_BRIDGE_EMOTIONS = ["😐", "😟", "🤔", "🧘", "😌", "🙄", "😏"]
_OUTRO_EMOTIONS = ["😌", "🧘", "🙏", "✨", "😊", "😴"]

_EMOTION_POOLS: dict[str, list[str]] = {
    "intro": _INTRO_EMOTIONS, "verse": _VERSE_EMOTIONS, "chorus": _CHORUS_EMOTIONS,
    "bridge": _BRIDGE_EMOTIONS, "outro": _OUTRO_EMOTIONS,
}

_DANCE_PROB: dict[str, float] = {
    "intro": 0.15, "verse": 0.45, "chorus": 0.65, "bridge": 0.35, "outro": 0.15,
}
_EMOTION_PROB: dict[str, float] = {
    "intro": 0.30, "verse": 0.25, "chorus": 0.50, "bridge": 0.35, "outro": 0.45,
}
_CHAIN_EMOTION_PROB: dict[str, float] = {
    "intro": 0.0, "verse": 0.05, "chorus": 0.30, "bridge": 0.10, "outro": 0.05,
}

_HEAD_RANGES: dict[str, dict[str, tuple[float, float]]] = {
    "intro":   {"yaw": (-15, 15), "pitch": (-10, 10)},
    "verse":   {"yaw": (-30, 30), "pitch": (-20, 15)},
    "chorus":  {"yaw": (-50, 50), "pitch": (-35, 30)},
    "bridge":  {"yaw": (-35, 35), "pitch": (-25, 20)},
    "outro":   {"yaw": (-15, 15), "pitch": (-10, 10)},
}
_HEAD_PROB: dict[str, float] = {
    "intro": 0.35, "verse": 0.45, "chorus": 0.55, "bridge": 0.50, "outro": 0.30,
}

_ANTENNAS_RANGES: dict[str, dict[str, tuple[float, float]]] = {
    "intro":   {"left": (0, 0.3), "right": (0, 0.3)},
    "verse":   {"left": (0, 0.6), "right": (0, 0.6)},
    "chorus":  {"left": (0, 1.0), "right": (0, 1.0)},
    "bridge":  {"left": (0, 0.7), "right": (0, 0.7)},
    "outro":   {"left": (0, 0.3), "right": (0, 0.3)},
}
_ANTENNAS_PROB: dict[str, float] = {
    "intro": 0.40, "verse": 0.50, "chorus": 0.60, "bridge": 0.55, "outro": 0.35,
}

_RGB_MODES: dict[str, list[str]] = {
    "intro":   ["running", "chase_clear", "bounce", "gradient", "fire"],
    "verse":   ["gradient", "alter", "cylon", "fire", "rainbow_pulse"],
    "chorus":  ["all", "disco", "strobe", "meteor", "sparkle", "rainbow_pulse", "running"],
    "bridge":  ["heartbeat", "rainbow_pulse", "fire", "gradient", "cylon"],
    "outro":   ["fire", "gradient", "rainbow_pulse", "chase_clear", "running"],
}
_RGB_PROB: dict[str, float] = {
    "intro": 0.40, "verse": 0.55, "chorus": 0.85, "bridge": 0.60, "outro": 0.35,
}


def _pick(pool: list[str], avoid: str | None = None) -> str:
    if not pool:
        return ""
    if len(pool) == 1:
        return pool[0]
    candidates = [x for x in pool if x != avoid]
    return random.choice(candidates) if candidates else random.choice(pool)


# ======================================================================
# Audio analysis
# ======================================================================

def _analyze_audio(path: str, *, logger: logging.Logger | None = None) -> dict:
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
        _log = logger or logging.getLogger(__name__)
        _log.exception("Failed to analyze audio: %s", path)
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
        bvid = entry["bvid"]
        self._index[bvid] = entry
        self._queries[query] = bvid
        self._save()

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
    """Music playback with code-driven auto choreography or Ghost-generated rich
    choreography, dispatched by REACHY_MINI_PERFORMANCE_MODE env var."""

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

        self._cache = SongCache(Path(cache_dir), logger=self.logger)

        # Hardware refs for availability checks in auto mode.
        self._body = body
        self._head = head
        self._antennas = antennas
        self._rgb = rgb

        self._session: requests.Session | None = None

        # Playback
        self._current_song: dict | None = None
        self._choreo_task: asyncio.Task | None = None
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

    async def play_music(self, query: str) -> Observe | str:
        """Play a previously downloaded song from cache.

        Dispatches choreography based on REACHY_MINI_PERFORMANCE_MODE:
        - auto (default): code-driven random dance picks synced to beat
        - rich: Ghost receives a signal to generate CTML choreography inline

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

        mode = os.getenv("REACHY_MINI_PERFORMANCE_MODE", "rich")
        if mode == "rich":
            prompt = self._gen_rich_choreography_prompt(song)
            return CommandUtil.observe(prompt)
        else:
            bpm = song.get("bpm", 120)
            duration_s = song.get("duration_s", 0)
            runtime = ChannelCtx.runtime()
            self._choreo_task = asyncio.create_task(
                self._auto_choreography(bpm, duration_s, runtime)
            )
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
        if self._choreo_task and not self._choreo_task.done():
            self._choreo_task.cancel()
            self._choreo_task = None
        await self._sound.pause_sound()
        return "音乐已暂停。"

    async def resume_music(self) -> str:
        await self._sound.resume_sound()
        if self._current_song:
            bpm = self._current_song.get("bpm", 120)
            duration_s = self._current_song.get("duration_s", 0)
            runtime = ChannelCtx.runtime()
            self._choreo_task = asyncio.create_task(
                self._auto_choreography(bpm, duration_s, runtime)
            )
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
    # Auto choreography (code-driven, no LLM)
    # ==================================================================

    async def _auto_choreography(
        self, bpm: int, duration_s: float, runtime: ChannelRuntime
    ) -> None:
        """Code-driven choreography loop: per-bar random picks from mood pools.

        All commands flow through runtime.execute_command() — the same
        serialised command queue used by the old Performer system.
        """
        beat_dur = 60.0 / bpm if bpm > 0 else 0.5
        bar_dur = beat_dur * 4
        total_beats = int(duration_s / beat_dur) if beat_dur > 0 else 0

        last_dance: str | None = None
        last_emotion: str | None = None

        bar_index = 0
        try:
            while self._current_song is not None:
                current_beat = int(bar_index * 4)
                if current_beat >= total_beats:
                    break

                mood = _resolve_mood(current_beat)

                # -- Body: dance or emotion --
                if random.random() < _DANCE_PROB.get(mood, 0.3):
                    dance = _pick(_DANCE_POOLS.get(mood, _VERSE_DANCES), last_dance)
                    last_dance = dance
                    try:
                        await runtime.execute_command("dance", kwargs={"name": dance})
                    except Exception:
                        self.logger.exception("Auto choreo: dance(%s) failed", dance)

                elif random.random() < _EMOTION_PROB.get(mood, 0.3):
                    emoji = _pick(_EMOTION_POOLS.get(mood, _VERSE_EMOTIONS), last_emotion)
                    last_emotion = emoji
                    count = 2 if random.random() < _CHAIN_EMOTION_PROB.get(mood, 0.1) else 1
                    for _ in range(count):
                        try:
                            await runtime.execute_command("emotion", kwargs={"emoji": emoji})
                        except Exception:
                            self.logger.exception("Auto choreo: emotion(%s) failed", emoji)

                # -- Head --
                if random.random() < _HEAD_PROB.get(mood, 0.4):
                    r = _HEAD_RANGES.get(mood, _HEAD_RANGES["verse"])
                    yaw = round(random.uniform(*r["yaw"]), 1)
                    pitch = round(random.uniform(*r["pitch"]), 1)
                    dur = round(beat_dur * 2, 2)
                    try:
                        await runtime.execute_command(
                            "head_move",
                            kwargs={"yaw": yaw, "pitch": pitch, "duration": dur},
                        )
                    except Exception:
                        self.logger.exception("Auto choreo: head_move failed")

                # -- Antennas --
                if random.random() < _ANTENNAS_PROB.get(mood, 0.5):
                    r = _ANTENNAS_RANGES.get(mood, _ANTENNAS_RANGES["verse"])
                    left = round(random.uniform(*r["left"]), 2)
                    right = round(random.uniform(*r["right"]), 2)
                    dur = round(beat_dur * 2, 2)
                    try:
                        await runtime.execute_command(
                            "antennas_move",
                            kwargs={"left": left, "right": right, "duration": dur},
                        )
                    except Exception:
                        self.logger.exception("Auto choreo: antennas_move failed")

                # -- RGB (first beat of each bar only) --
                if bar_index % 4 == 0 and random.random() < _RGB_PROB.get(mood, 0.5):
                    pool = _RGB_MODES.get(mood, _RGB_MODES["verse"])
                    mode = random.choice(pool)
                    dur = round(beat_dur * 12, 1)
                    try:
                        await runtime.execute_command(
                            "bpm_flash",
                            kwargs={"bpm": bpm, "mode": mode, "duration": dur},
                        )
                    except Exception:
                        self.logger.exception("Auto choreo: bpm_flash(%s) failed", mode)

                await asyncio.sleep(bar_dur)
                bar_index += 1

        except asyncio.CancelledError:
            pass

    # ==================================================================
    # Rich choreography (Ghost generates CTML via signal)
    # ==================================================================

    def _gen_rich_choreography_prompt(self, song: dict) -> str:
        """Send a signal to Ghost asking it to generate CTML choreography."""
        title = song.get("title", "")
        artist = song.get("artist", "")
        bpm = song.get("bpm", 120)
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
            f"\n"
            f"=== emotion 动作库（全部可用，每种都是真实物理动作）===\n"
            f"\n"
            f"=== RGB 灯光（随段落切换，每段 duration ≤ {round(beat_dur * 16, 1)}s）===\n"
            f"<apps.body_rgb bpm={bpm} mode=... duration=.../>\n"
            f"  前奏/间奏: running, chase_clear, bounce\n"
            f"  主歌: alter, gradient, heartbeat, cylon\n"
            f"  副歌/高潮: all, disco, strobe, meteor, sparkle\n"
            f"  bridge: heartbeat, rainbow_pulse, fire\n"
            f"  慢歌通用: fire, gradient, rainbow_pulse\n"
            f"\n"
            f"=== 存在机械臂channel时（**必须**穿插）===\n"
            f"<jetarm:motion .../>\n"
            f"=== 存在机器狗channel时（**必须**穿插）===\n"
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

        return prompt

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


# ======================================================================
# Default mood progression (used when Ghost provides no mood_map)
# ======================================================================

def _resolve_mood(beat: int) -> str:
    """Simple proportional progression: intro → verse → chorus → bridge → outro."""
    if beat < 32:
        return "intro"
    elif beat < 128:
        return "verse"
    elif beat < 192:
        return "chorus"
    elif beat < 256:
        return "bridge"
    else:
        return "outro"
