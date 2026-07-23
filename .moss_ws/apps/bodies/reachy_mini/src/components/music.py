"""Music search, download, playback with macro-based choreography.

Architecture
------------
download_music(query) — search + download + BPM analysis (background)
play_music(query)     — cache-only playback (no choreography dispatch)
choreograph(query, name) — pre-bind macro name to song, return prompt string
context_messages()    — exposes download queue, ready songs & available macros to Ghost

Choreography is handled by Ghost via:
  choreograph → save_macro(name, ctml__, mode="dry") → run_macro(name)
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
from ghoshell_moss.core import CommandUtil

from components.sound import Sound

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
        existing = self._index.get(bvid)
        if existing:
            entry.setdefault("macros", existing.get("macros", []))
        else:
            entry.setdefault("macros", [])
        self._index[bvid] = entry
        self._queries[query] = bvid
        self._save()

    def add_macro(self, bvid: str, name: str) -> None:
        entry = self._index.get(bvid)
        if entry is None:
            return
        macros = entry.setdefault("macros", [])
        if name not in macros:
            macros.append(name)
            self._save()

    def remove_macro(self, bvid: str, name: str) -> None:
        entry = self._index.get(bvid)
        if entry and name in entry.get("macros", []):
            entry["macros"].remove(name)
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
    """Music playback with macro-based choreography via Ghost."""

    def __init__(
        self,
        sound: Sound,
        mini,
        cache_dir: str | Path,
        logger=None,
    ):
        self._sound = sound
        self._mini = mini
        self.logger = logger or logging.getLogger("Music")

        self._cache = SongCache(Path(cache_dir), logger=self.logger)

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

        self._downloads[query] = {"state": "downloading", "error": None}
        CommandUtil.create_task(self._do_download(query))
        return CommandUtil.observe(f"开始下载 '{query}'，完成后会通知你。")

    async def play_music(self, query: str):
        """Play a previously downloaded song from cache.

        Choreography is handled separately via choreograph() → save_macro() → run_macro().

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
                return CommandUtil.observe(
                    f"歌曲 '{song.get('title', query)}' 缓存数据不完整，请重新下载。"
                )

        self._current_song = song
        await self._sound.play_sound(song["local_path"])

        macros = song.get("macros", [])
        if not macros:
            return CommandUtil.observe(
                f"正在播放: {song['title']} - {song['artist']}。"
                f"这首歌还没有编排舞蹈。请询问用户是否需要编排。"
            )
        macro_list = ", ".join(macros)
        return CommandUtil.observe(
            f"正在播放: {song['title']} - {song['artist']}。"
            f"可用macro编舞名有: {macro_list}。"
            f"只输出 <run_macro name=\"...\"/> 不要输出其他动作"
        )

    async def choreograph(self, query: str, name: str):
        """Generate a choreography prompt for a cached song and pre-bind the macro name.

        Immediately binds name → bvid via SongCache.add_macro(), then returns an
        Observe with the choreography prompt. Ghost should respond with
        save_macro(name="{name}", ctml__=..., mode="run").

        :param query: same query used with download_music / play_music
        :param name: macro name (must be reused in save_macro)
        """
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

        self._cache.add_macro(song["bvid"], name)
        prompt = self._gen_rich_choreography_prompt(song)
        prompt += (
            f"\n\n请使用 <save_macro name=\"{name}\" mode=\"run\"> ... </save_macro> 包裹编舞内容。"
        )
        return CommandUtil.observe(prompt)

    async def search_music(self, query: str, count: int = 5) -> Observe:
        """Search Bilibili and return results without downloading.

        :param query: search keywords
        :param count: number of results (default 5)
        """
        results = await asyncio.to_thread(self._search_bilibili, query, count)
        if not results:
            return CommandUtil.observe(f"没有找到 '{query}' 相关的歌曲。")

        lines = [f"搜索 '{query}' 的结果:"]
        for i, item in enumerate(results, 1):
            dur = item.get("duration", "?")
            title = item.get("title", "未知")
            author = item.get("author", "未知")
            lines.append(f"{i}. {title} - {author} ({dur})")
        return CommandUtil.observe("\n".join(lines))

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
            macros = self._current_song.get("macros", [])
            if macros:
                parts.append(f"可用舞蹈: {', '.join(macros)}")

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
            f"=== 可用输出通道（各通道并行执行，互不阻塞）===\n"
            f"\n"
            f"这是一场多通道的 CTML 演出。你输出的所有通道命令会并行执行，请在以下每个通道中都编排内容：\n"
            f"\n"
            f"【Channel 1: apps.bodies_reachy_mini 身体动作】—— 主力通道，消耗时间\n"
            f"  dance：持续 2.6~5.8s 的完整律动段，控制全身（含头部）。\n"
            f"    具体动作列表见 dance 命令的 docstring，每个 dance 标注了实际秒数。\n"
            f"  head_move（yaw -60~+60°，pitch -40~+40°）和 antennas_move（left/right 0.0~1.0）：\n"
            f"    仅在无 dance 的段落使用（前奏、尾奏、sleep 留白处）。\n"
            f"    原因：dance 接管全身包括头部，head_move/antennas_move 紧挨 dance 会被立即覆盖，\n"
            f"    导致天线乱甩。dance 密集的段落不用 head_move/antennas_move，靠 dance 自身表现力即可。\n"
            f"    使用时要给足够的 duration 和前后 sleep，让动作完整执行。\n"
            f"\n"
            f"【Channel 2: RGB 灯光】—— 并行通道，不消耗时间，随段落切换\n"
            f"  <apps.body_rgb:bpm_flash bpm={bpm} mode=... duration=.../>\n"
            f"  前奏/间奏: running, chase_clear, bounce\n"
            f"  主歌: alter, gradient, heartbeat, cylon\n"
            f"  副歌/高潮: all, disco, strobe, meteor, sparkle\n"
            f"  bridge: heartbeat, rainbow_pulse, fire\n"
            f"  慢歌通用: fire, gradient, rainbow_pulse\n"
            f"  每段 duration ≤ {round(beat_dur * 16, 1)}s\n"
            f"\n"
            f"【Channel 3: jetarm 机械臂】—— 并行通道，不消耗时间\n"
            f"  <jetarm:motion .../>  如果该 channel 存在，必须在每个段落穿插机械臂动作。\n"
            f"\n"
            f"【Channel 4: xgo 机器狗】—— 并行通道，不消耗时间\n"
            f"  叫声：<xgo:bark .../>  动作：<xgo:action .../> 或 <xgo:move .../>\n"
            f"  如果该 channel 存在，必须在每个段落穿插机器狗动作或叫声。\n"
            f"\n"
            f"=== 段落编排（每个段落必须输出四个通道的内容）===\n"
            f"\n"
            f"每个段落至少包含：多个 dance + 1 个 RGB + 1 个 jetarm + 1 个 xgo。\n"
            f"段落之间用明显长的 sleep（1~3s）隔开，制造呼吸感。\n"
            f"\n"
            f"  前奏 0s~{intro_end}s：轻缓类 dance 为主，穿插 head_move + antennas_move，sleep 较多，RGB: running/chase_clear\n"
            f"  主歌 {intro_end}s~{verse_end}s：律动类 dance 密集，dance 之间 sleep 短（0.3~0.5s），RGB: alter/gradient/heartbeat/cylon\n"
            f"  副歌 {verse_end}s~{chorus_end}s：高能 dance 最密集，sleep 很短（0.3~0.4s），RGB: all/disco/strobe\n"
            f"  bridge {chorus_end}s~{bridge_end}s：变化类 dance，RGB: heartbeat/rainbow_pulse\n"
            f"  尾奏 {bridge_end}s~{outro_end}s：收束类 dance + 末尾大段 sleep 补满剩余时间，RGB: fire/gradient\n"
            f"\n"
            f"=== sleep 原则（重要！）===\n"
            f"sleep 的长度必须随段落变化，严禁每个 dance 后都写相同 sleep。\n"
            f"  段落内部：dance 之间 sleep 0.3~0.8s。\n"
            f"  段落切换：sleep 明显加长（1~3s），让观众感受到段落转换。\n"
            f"  前奏/尾奏：可以有大段 sleep 留白。\n"
            f"注意：0.2s 以下的 sleep 肉眼无法感知，等于没写。最小 sleep 不低于 0.3s。\n"
            f"\n"
            f"=== 编排原则 ===\n"
            f"1. 总时长覆盖 {duration_s}s，逐个写出每个动作，不要用 loop\n"
            f"2. 每个段落都要有：dance + RGB + jetarm + xgo，四个通道不可缺\n"
            f"3. dance 尽量用到多种不同动作，不连续重复同一个\n"
            f"4. 不同段落的 dance 组合要有明显的情绪对比\n"
            f"5. head_move/antennas_move 只放在无 dance 段落，dance 密集段不用\n"
            f"6. 不要说话，只输出 CTML 动作标签\n"
            f"\n"
            f"=== 时间预算（必须严格遵守！）===\n"
            f"歌曲 {duration_s}s。每个 dance 约 4s（以 docstring 中标注的秒数为准）。\n"
            f"\n"
            f"计算公式：{duration_s}s ÷ 4s/dance = {round(duration_s / 4)} 个 dance（最少）。\n"
            f"加上段落间的 sleep，你一共需要输出至少 {round(duration_s / 4)} 个 dance。\n"
            f"\n"
            f"dance 名只有 20 个左右，但你需要 {round(duration_s / 4)} 个 dance——\n"
            f"所以必然要循环使用，只要不连续重复同一个即可。\n"
            f"\n"
            f"每段最少 dance 数：\n"
            f"  前奏 0s~{intro_end}s（{intro_end}s）：至少 {max(0, round(intro_end / 4))} 个\n"
            f"  主歌 {intro_end}s~{verse_end}s（{round(verse_end - intro_end, 1)}s）：至少 {max(1, round((verse_end - intro_end) / 4))} 个\n"
            f"  副歌 {verse_end}s~{chorus_end}s（{round(chorus_end - verse_end, 1)}s）：至少 {max(1, round((chorus_end - verse_end) / 4))} 个\n"
            f"  bridge {chorus_end}s~{bridge_end}s（{round(bridge_end - chorus_end, 1)}s）：至少 {max(1, round((bridge_end - chorus_end) / 4))} 个\n"
            f"  尾奏 {bridge_end}s~{outro_end}s（{round(outro_end - bridge_end, 1)}s）：至少 {max(1, round((outro_end - bridge_end) / 4))} 个\n"
            f"\n"
            f"输出前自查：数一下你一共写了几个 <apps.bodies_reachy_mini:dance .../>，必须 ≥ {round(duration_s / 4)} 个。\n"
            f"不够就加 dance（可以循环使用 dance 名），超了就删。\n"
            f"全部 dance 秒数 + 全部 sleep 秒数 必须 ≥ {duration_s}s。"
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

            macro_hint = ""
            if not song.get("macros"):
                macro_hint = (
                    " 要为这首歌编排舞蹈吗？"
                    "请使用 choreograph(query='...', name='...') 开始编排。"
                )
            try:
                CommandUtil.send_input_signal(
                    f"歌曲已就绪: '{song['title']} - {song['artist']}'"
                    f"（BPM={song['bpm']}，{song['duration_s']}秒）。"
                    f"使用 play_music(query='{query}') 播放。{macro_hint}",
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
            info_resp = self._get_session().get(info_url, timeout=10)
            info = info_resp.json()
            if info.get("code") != 0:
                self.logger.warning("Bilibili view API error for %s: code=%s message=%s",
                                    bvid, info.get("code"), info.get("message"))
                return None
            cid = info["data"]["cid"]
            # fnval=4048: DASH(16) + dolby(64) + Hi-Res(256) + 8K(1024) + AV1(2048) + 4K(512)
            play_url = (
                f"https://api.bilibili.com/x/player/playurl"
                f"?bvid={bvid}&cid={cid}&fnval=4048&fnver=0&fourk=1"
            )
            play_resp = self._get_session().get(play_url, timeout=10)
            play = play_resp.json()
            if play.get("code") != 0:
                self.logger.warning("Bilibili playurl API error for %s(cid=%s): code=%s message=%s",
                                    bvid, cid, play.get("code"), play.get("message"))
                return None
            dash = play.get("data", {}).get("dash")
            if not dash:
                self.logger.warning("No DASH data for %s(cid=%s), playurl data keys=%s",
                                    bvid, cid, list(play.get("data", {}).keys()))
                return None
            if not dash.get("audio"):
                self.logger.warning("No audio in DASH for %s(cid=%s), dash keys=%s",
                                    bvid, cid, list(dash.keys()))
                return None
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

