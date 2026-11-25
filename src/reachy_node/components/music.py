"""Music search, download, playback with path-addressed choreography.

Architecture
------------
download_music(query) — search + download + BPM analysis (background)
play_music(query)     — cache-only playback; returns the choreography .ctml path
choreograph(query, name) — bind <name> to a .ctml path under dances_dir, return prompt
context_messages()    — exposes download queue, ready songs & bound ctml path to Ghost

Choreography is path-addressed (same vocabulary as the root primitives): the app
owns the landing directory and is the only producer of the absolute path; the song
entry stores `ctml_path`; Ghost only copies the path it is handed.

  choreograph → macro_save → macro (b2 session store on the Ghost host)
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
from reachy_node.components.sound import Sound
from ghoshell_moss import Message, Observe, Text
from ghoshell_moss.core import CommandUtil
from reachy_node.music_visual.beat import beat_view

_MAX_SINGLE_SONG_DURATION = 600

# Page name of the groove screen on the webview side (maps to the `music` entry
# in the webview's `configs/pages.yml`). Only the name, never a URL: port/address
# changes stay on the pages.yml side so the prompt does not drift with them.
_GROOVE_PAGE_TARGET = "music"
_WEBVIEW_OPEN = f'<matrix.mesh.web_webview:open target="{_GROOVE_PAGE_TARGET}"/>'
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

def _ctml_stem(name: str) -> str:
    """Dance name → .ctml filename stem.

    Filename only: strips a user-supplied .ctml suffix, collapses illegal
    characters such as path separators into ``_``, and rejects the empty string.
    CJK characters and ``-``/``_`` are preserved. **Never resolves paths** —
    paths are produced exclusively by Music.
    """
    raw = (name or "").strip()
    if raw.lower().endswith(".ctml"):
        raw = raw[:-5]
    stem = re.sub(r"[^\w\-]", "_", raw).strip("_")
    return stem or "dance"


class SongCache:
    """Persistent song cache keyed by Bilibili video ID (bvid).

    Maintains a *query* → *bvid* reverse index so that lookups by the
    original search query are O(1).  This fixes the core bug where the
    old implementation stored by bvid but queried by song name.
    """

    def __init__(
        self,
        cache_dir: Path,
        *,
        logger: logging.Logger | None = None,
        legacy_ctml_root: str | Path | None = None,
    ):
        self._dir = Path(cache_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._path = self._dir / "index.json"
        self._index: dict[str, dict] = {}       # bvid → entry
        self._queries: dict[str, str] = {}       # query  → bvid
        self._logger = logger or logging.getLogger(__name__)
        # One-shot migration resolution root for legacy macros (name lists) → ctml_path; None = skip migration.
        self._legacy_ctml_root = (
            Path(legacy_ctml_root) if legacy_ctml_root is not None else None
        )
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
            entry.setdefault("ctml_path", existing.get("ctml_path", ""))
        else:
            entry.setdefault("ctml_path", "")
        self._index[bvid] = entry
        self._queries[query] = bvid
        self._save()

    def set_ctml_path(self, bvid: str, path: str) -> None:
        """Bind this song to a .ctml file (the path is the identity; empty string = not choreographed)."""
        entry = self._index.get(bvid)
        if entry is None:
            return
        if entry.get("ctml_path") != path:
            entry["ctml_path"] = path
            self._save()

    def clear_ctml_path(self, bvid: str) -> None:
        entry = self._index.get(bvid)
        if entry and entry.get("ctml_path"):
            entry["ctml_path"] = ""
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
        self._migrate_legacy_macros()

    def _migrate_legacy_macros(self) -> None:
        """One-shot: legacy entries ``macros: [name]`` → ``ctml_path``.

        Legacy names no longer point at any file (the macro store is retired), so
        we can only guess once against the new location; if the guess fails we drop
        the binding (playback will ask the user again) and log a warning for
        traceability. The migration runs only once — entries with a written-back
        ctml_path no longer trigger it.
        """
        changed = False
        for entry in self._index.values():
            if "ctml_path" in entry:
                continue
            names = entry.pop("macros", None) or []
            resolved = ""
            if self._legacy_ctml_root is not None:
                for name in names:
                    candidate = self._legacy_ctml_root / f"{_ctml_stem(name)}.ctml"
                    if candidate.exists():
                        resolved = str(candidate)
                        break
            entry["ctml_path"] = resolved
            if names and resolved:
                self._logger.info(
                    "legacy macros migrated for bvid=%s: %s -> %s",
                    entry.get("bvid"), names, resolved,
                )
            elif names:
                self._logger.warning(
                    "legacy macros dropped for bvid=%s: %s (no .ctml under %s)",
                    entry.get("bvid"), names, self._legacy_ctml_root,
                )
            changed = True
        if changed:
            self._save()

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
    """Music playback with path-addressed choreography via Ghost."""

    def __init__(
        self,
        sound: Sound,
        mini,
        cache_dir: str | Path,
        dances_dir: str | Path | None = None,
        logger=None,
    ):
        self._sound = sound
        self._mini = mini
        self.logger = logger or logging.getLogger("Music")

        # Landing directory for choreography .ctml files: owned by the app, a sibling of music_cache. Music is the only place that produces paths.
        self._dances_dir = (
            Path(dances_dir) if dances_dir is not None
            else Path(cache_dir).parent / "dances"
        )
        self._dances_dir.mkdir(parents=True, exist_ok=True)

        self._cache = SongCache(
            Path(cache_dir),
            logger=self.logger,
            legacy_ctml_root=self._dances_dir,
        )

        self._session: requests.Session | None = None

        # Playback
        self._current_song: dict | None = None
        self._choreo_task: asyncio.Task | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

        # Download queue (exposed via context_messages)
        self._downloads: dict[str, dict] = {}  # query → {state, error}

        self._sound.set_on_finish(self._on_playback_finish)

    # ==================================================================
    # Internal — ctml path (single source of truth)
    # ==================================================================

    def _ctml_path(self, name: str) -> str:
        """Dance name → absolute .ctml path under this app's landing directory. Paths are produced only here.

        A dance's identity is its path: the same name always maps to the same file;
        a different name means a different choreography.
        """
        return str(self._dances_dir / f"{_ctml_stem(name)}.ctml")

    # ==================================================================
    # Internal — groove screen state (read from HTTP handler threads)
    # ==================================================================

    def groove_state(self) -> dict:
        """Current state requested by the groove screen. **Synchronous** — HTTP handler threads cannot read the event loop.

        Passive surface: reflects only the music currently playing (the playback
        position is read straight from the player state, with no second copy of the
        progress). When there is no current track it returns an idle snapshot so the
        page can go into standby: no errors, no blank screen.
        """
        status = None
        try:
            status = self._sound.playback_status()
        except Exception:
            self.logger.warning("groove: playback status unavailable", exc_info=True)

        state = str(getattr(status, "state", "idle") or "idle")
        playing = state == "playing"

        def _num(value, default: float = 0.0) -> float:
            try:
                return float(value)
            except (TypeError, ValueError):
                return default

        position = _num(getattr(status, "position_s", 0.0))

        song = self._current_song
        if not song:
            return {
                "state": state, "playing": False,
                "title": "", "artist": "", "bpm": 0,
                "position_s": round(position, 3), "duration_s": 0.0,
                "beat_index": -1, "beat_in_bar": -1, "since_beat": 0.0,
                "beat_interval": 0.0, "next_beat_in": 0.0,
            }

        bpm = int(song.get("bpm") or 0)
        duration = _num(song.get("duration_s") or getattr(status, "duration_s", 0))
        # If the player is unreadable, report no beat position: better to skip beats than feed the page a fake position.
        if status is None:
            view = {
                "beat_index": -1, "beat_in_bar": -1, "since_beat": 0.0,
                "beat_interval": round(60.0 / bpm, 4) if bpm > 0 else 0.0,
                "next_beat_in": 0.0,
            }
        else:
            view = beat_view(song.get("beat_times"), position, bpm=bpm)
        return {
            "state": state, "playing": playing,
            "title": song.get("title", ""), "artist": song.get("artist", ""),
            "bpm": bpm,
            "position_s": round(position, 3), "duration_s": round(duration, 3),
            **view,
        }

    # ==================================================================
    # Public commands (registered in WakenState)
    # ==================================================================

    async def download_music(self, query: str) -> Observe:
        """Search Bilibili, download audio, and analyze BPM in background.

        Non-blocking.  When the download completes a signal is sent so
        Ghost can notify the user.  Use this BEFORE play_music.

        :param query: exact song name or "artist song", e.g. "Jay Chou - Qing Tian"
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

        Two branches, both handed to Ghost as a complete, copyable next step:
        - legacy choreography on disk → report the file and its host requirements;
        - otherwise → ask the user before calling choreograph(query, name).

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

        ctml_path = song.get("ctml_path", "")
        if ctml_path and Path(ctml_path).exists():
            return CommandUtil.observe(
                f"正在播放: {song['title']} - {song['artist']}。"
                f"旧版编舞文件：{ctml_path}（节点本地）。"
                "仅在 Ghost 可访问该文件并明确提供 Lynn 的 run_ctml 时回放。"
                "标准 b2 可用 choreograph 重新生成会话宏。"
            )

        title = song.get("title", query)
        return CommandUtil.observe(
            f"正在播放: {song['title']} - {song['artist']}。"
            f"这首歌还没有编排舞蹈。先把律动屏打开:\n"
            f"仅在该命令可用时执行：{_WEBVIEW_OPEN}\n"
            f"然后询问用户要不要编排；用户同意后再调用 "
            f'当前身体的 body:choreograph，query={query!r}，name={title!r}。'
            "从当前 mesh 通道树取身体别名。"
        )

    async def choreograph(self, query: str, name: str):
        """Prepare a choreography prompt for a host-side b2 session macro.

        :param query: same query used with download_music / play_music
        :param name: dance name; used as the session macro label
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

        from html import escape

        label = escape(f"reachy_{song['bvid']}_{_ctml_stem(name)}", quote=True)
        prompt = self._gen_rich_choreography_prompt(song)
        prompt += (
            "\n\n使用 Ghost 的 b2 宏命令保存并回放（仅当前会话，不写节点文件）：\n"
            f'<macro_save label="{label}"><![CDATA[ ... ]]></macro_save>\n'
            f'保存成功后执行 <macro ref="{label}"/>。若 host 未注册宏命令，'
            "按当前通道树直接执行编排，不调用不存在的命令。"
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
            ctml_path = self._current_song.get("ctml_path", "")
            if ctml_path and Path(ctml_path).exists():
                parts.append(f"已编舞: {ctml_path}")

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
    # Choreography (Ghost generates CTML in its own macro store)
    # ==================================================================

    def _gen_rich_choreography_prompt(self, song: dict) -> str:
        """Build a Reachy-only choreography brief for the Ghost."""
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

        # Estimate the section timeline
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
            f"从当前 mesh 通道树解析身体路径。默认只编排 Reachy，其他节点不参与。\n"
            f"\n"
            f"【Channel 1: 当前 Reachy Mini 的 body 子通道】—— 主力通道，消耗时间\n"
            f"  dance：持续 2.6~5.8s 的完整律动段，控制全身（含头部）。\n"
            f"    具体动作列表见 dance 命令的 docstring，每个 dance 标注了实际秒数。\n"
            f"  head_move（yaw -60~+60°，pitch -40~+40°）和 antennas_move（left/right 0.0~1.0）：\n"
            f"    仅在无 dance 的段落使用（前奏、尾奏、sleep 留白处）。\n"
            f"    原因：dance 接管全身包括头部，head_move/antennas_move 紧挨 dance 会被立即覆盖，\n"
            f"    导致天线乱甩。dance 密集的段落不用 head_move/antennas_move，靠 dance 自身表现力即可。\n"
            f"    使用时要给足够的 duration 和前后 sleep，让动作完整执行。\n"
            f"\n"
            f"=== 段落编排 ===\n"
            f"\n"
            f"段落之间用明显长的 sleep（1~3s）隔开，制造呼吸感。\n"
            f"\n"
            f"  前奏 0s~{intro_end}s：轻缓类 dance 为主，穿插 head_move + antennas_move，sleep 较多\n"
            f"  主歌 {intro_end}s~{verse_end}s：律动类 dance 密集，dance 之间 sleep 短（0.3~0.5s）\n"
            f"  副歌 {verse_end}s~{chorus_end}s：高能 dance 最密集，sleep 很短（0.3~0.4s）\n"
            f"  bridge {chorus_end}s~{bridge_end}s：变化类 dance\n"
            f"  尾奏 {bridge_end}s~{outro_end}s：收束类 dance + 末尾大段 sleep 补满剩余时间\n"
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
            f"2. 只使用当前 Reachy 暴露的动作；缺少 dance 时先检查当前身体状态\n"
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
            f"输出前自查：当前 body 的 dance 命令必须 ≥ {round(duration_s / 4)} 个。\n"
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

            entry = self._cache.lookup_by_bvid(song["bvid"]) or song
            choreo_hint = ""
            if not entry.get("ctml_path"):
                choreo_hint = (
                    f" 要为这首歌编排舞蹈吗？请先询问用户，用户同意后再调用 "
                    f'当前 mesh 中 Reachy Mini 的 body:choreograph，'
                    f'query={query!r}，name={song["title"]!r}。'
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
