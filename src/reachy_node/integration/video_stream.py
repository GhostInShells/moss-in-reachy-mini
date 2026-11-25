"""Real-time video stream resource (video-stream://) — the resource layer for video streams carried by locators.

Design decisions (second round, 2026-09-08, vision-wall-locator):

1. **Disk index, not in-memory**: ResourceRegistry is one per cell process
   (InMemoryResourceRegistryProvider builds a new instance on every factory call), and
   in-memory storage is visible only to the process that wrote it — so the host
   bridging approach broke end-to-end and was abandoned. The only mechanism that makes
   a file-based scheme consistent across processes is a shared disk (following
   LocalVideoStorage's JSONL index paradigm); once the stream storage uses a disk
   index, producers write directly and any cell's registry reads the same index, so
   cross-process behavior works naturally.
2. **Producers write directly, zero runtime writes**: webcam / reachymini upsert on
   startup and remove on exit (following the hub importer's store_local precedent —
   build a same-root storage locally and write the shared index), never touching the
   index at runtime. No event surface: an offline window is self-detected by the
   consumer when the connection drops.
3. **Liveness = the stream's own physical fact, probed by the consumer**: the index
   only tracks "who has declared themselves"; filter_alive() does a TCP connectivity
   probe against stream_url (in parallel, timeout PROBE_TIMEOUT), filtering out rows
   whose port does not respond — "a camera that isn't running" is simply invisible on
   the consumer side. The heartbeat approach (producers periodically touching ts) was
   rejected: it creates a second liveness channel inside the shared file, duplicating
   the physical fact and adding periodic write churn plus read-modify-write races.
4. **Shared root path**: ``{workspace.assets()}/streams/`` is derived uniformly by
   streams_root(); the meta factory and producers share the same function instead of
   relying on string alignment. Like other resources it lives under assets/ (on the
   same layer as pil-images/videos/audios/svgs), no longer under runtime (consistency
   with convention takes priority).

locator shape: ``video-stream://{kind}/{device}`` — the host segment is the **kind
declared by the producer** (camera / video call / network live stream, etc., defined
by the producer itself), and the path is the concrete device or stream within that
kind. The framework does not preset a kind list: the meta declaration in resources.py
only registers a seed host, and rows written by producers for any host will appear in
the shared index.

Known limitations: 1) killed/crashed rows are not physically removed from the file
(filtered out as dead by the probe, invisible; renaming a locator orphans the old
row, which needs manual cleanup of the runtime data). 2) Read-modify-write is
lock-free (online/offline only, same as LocalVideoStorage). 3) registry.get() routes
by (scheme, host), so it only works for hosts with registered meta; consumers always
go through list_infos(host=None) aggregation + locator matching + liveness probe, so
they are not limited by this. 4) Liveness is at the "port is listening" level;
pixel-level liveness is handled by the window connection.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Sequence
from urllib.parse import urlparse

from ghoshell_container import IoCContainer
from ghoshell_moss.contracts.resource import (
    ResourceInfo,
    ResourceItem,
    ResourceStorage,
    ResourceStorageMeta,
)
from pydantic import Field

__all__ = [
    "HOST",
    "VideoStreamResourceMeta",
    "VideoStreamStorage",
    "PROBE_TIMEOUT",
    "VideoStreamInfo",
    "VideoStreamItem",
    "filter_alive",
    "streams_root",
]

# Seed host: the default kind shared by meta registration and the producer (webcam).
# locator shape video-stream://webcam/{device}.
HOST = "webcam"

# Liveness semantics: the consumer probes stream_url with a TCP connectivity check —
# the stream is alive as long as the server port is listening. Liveness is the
# stream's own physical fact; producers keep no heartbeat state (the heartbeat
# approach was rejected: it creates a second liveness channel inside the shared file,
# duplicating the physical fact and adding periodic write churn + read-modify-write races).
PROBE_TIMEOUT = 0.5  # per-stream probe timeout (seconds); gathered in parallel, typically <50ms locally


def streams_root(workspace) -> Path:
    """Shared root directory of the stream index (same path in every process, the cross-process consistency medium).

    Like other resources it lives under workspace.assets() (assets/streams/live.jsonl).
    """
    return Path(workspace.assets().abspath()) / "streams"


def _parse_locator(locator: str) -> tuple[str, str, str]:
    """locator → (scheme, host, path). Raises ValueError on a malformed format."""
    if "://" not in locator:
        raise ValueError(f"不是完整 locator: {locator!r}")
    scheme, rest = locator.split("://", 1)
    if "/" not in rest:
        raise ValueError(f"locator 缺 path: {locator!r}")
    host, path = rest.split("/", 1)
    return scheme, host, path


async def _probe_alive(stream_url: str, timeout: float) -> bool:
    """TCP connectivity probe: being able to connect to the stream server's port counts as alive (connect, then disconnect immediately).

    No frame is read — "the port is listening" is enough to tell whether the process is
    alive; pixel-level liveness is handled by the window connection.
    """
    parsed = urlparse(stream_url)
    host = parsed.hostname
    if not host:
        return False
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        _, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port), timeout=timeout
        )
    except Exception:
        return False
    writer.close()
    try:
        await writer.wait_closed()
    except Exception:
        pass
    return True


async def filter_alive(
    infos: Sequence[VideoStreamInfo], timeout: float = PROBE_TIMEOUT
) -> list[VideoStreamInfo]:
    """Probe in parallel and return the streams that are still connectable. Index rows for "a camera that isn't running" (port not responding) are filtered out."""
    if not infos:
        return []
    results = await asyncio.gather(
        *(_probe_alive(info.stream_url, timeout) for info in infos)
    )
    return [info for info, ok in zip(infos, results) if ok]


class VideoStreamInfo(ResourceInfo):
    """Metadata of one online video stream. description is the UI/conversation display name."""

    label: str = Field(default="", description="UI 显示名(如 电脑摄像头)")
    stream_url: str = Field(default="", description="视频流地址,如 http://host:port/stream")

    @classmethod
    def scheme(cls) -> str:
        return "video-stream"

    @classmethod
    def scheme_description(cls) -> str:
        return "实时视频流:video-stream://{kind}/{device}(格式由 stream_url 携带)"


class VideoStreamItem(ResourceItem[VideoStreamInfo, str]):
    """A single stream resource item. get() returns stream_url (fed directly to the video player by the consumer)."""

    def __init__(self, meta: VideoStreamInfo) -> None:
        self._meta = meta

    @classmethod
    def meta_type(cls) -> type[VideoStreamInfo]:
        return VideoStreamInfo

    @property
    def info(self) -> VideoStreamInfo:
        return self._meta

    async def get(self) -> str:
        return self._meta.stream_url


class VideoStreamStorage(ResourceStorage[VideoStreamInfo, str]):
    """Disk-indexed stream source storage (following LocalVideoStorage's paradigm).

    Directory layout:
      {root_dir}/
        live.jsonl    # index file (one VideoStreamInfo JSON per line)

    host is the **registration bucket name** (registry routes by (scheme, host)); index
    rows may carry a host of any kind. list_infos returns all rows (for the host=None
    aggregate consumer); get/put/delete only act on rows in this bucket's host (correct
    ABC semantics). Producers use upsert_stream/remove_stream (by locator).
    """

    INDEX_FILE = "live.jsonl"

    def __init__(self, root_dir: str | Path, host: str) -> None:
        self._root_dir = Path(root_dir).resolve()
        self._host = host
        self._index_path = self._root_dir / self.INDEX_FILE
        self._root_dir.mkdir(parents=True, exist_ok=True)

    def scheme(self) -> str:
        return "video-stream"

    def scheme_description(self) -> str:
        return VideoStreamInfo.scheme_description()

    @property
    def host(self) -> str:
        return self._host

    def usage(self) -> str:
        return (
            "locator 格式: video-stream://{kind}/{device}(kind 由生产端声明,如 webcam/call/stream)\n"
            "当前在线流源见 list_infos(host=None 聚合);label/stream_url 直接内嵌在 info 里,"
            "呈现由 hud/vision_wall 完成。"
        )

    async def help(self, question: str | None = None) -> str:
        base = self.usage()
        if question is None:
            return base
        return f"{base}\n(question={question!r} 无专项问答,请直接 list_infos)"

    async def list_infos(
        self, query: str | None = None, limit: int = -1
    ) -> Sequence[VideoStreamInfo]:
        # Re-read the index on every call: cross-process write visibility relies on
        # "read from disk on read", with no caching.
        # Return rows of all kinds; liveness filtering is done by the consumer via
        # filter_alive(stream_url probe) — the index only tracks "who has declared
        # themselves", not "who is still alive".
        infos: list[VideoStreamInfo] = []
        for line in self._read_lines():
            meta = VideoStreamInfo.model_validate_json(line)
            if query and query not in meta.path and query not in meta.label:
                continue
            infos.append(meta)
            if limit >= 0 and len(infos) >= limit:
                break
        return infos

    async def get(self, path: str) -> VideoStreamItem | None:
        meta = self._find_own_meta(path)
        return VideoStreamItem(meta) if meta is not None else None

    async def put(self, item: ResourceItem[VideoStreamInfo, str]) -> str:
        meta = item.info
        meta.host = self._host
        self._upsert_meta(meta)
        return meta.locator

    async def delete(self, path: str) -> bool:
        return self._remove_meta(self._host, path)

    # -- Producer direct-write interface (synchronous, low-frequency events) --

    def upsert_stream(self, info: VideoStreamInfo) -> None:
        """Bring a stream online / update it. info carries kind (host) + device (path); host is not overwritten."""
        self._upsert_meta(info)

    def remove_stream(self, locator: str) -> bool:
        """Take a stream offline (by full locator). Returns whether something was actually removed."""
        scheme, host, path = _parse_locator(locator)
        if scheme != self.scheme():
            return False
        return self._remove_meta(host, path)

    # -- internal (following LocalVideoStorage) --

    def _find_own_meta(self, path: str) -> VideoStreamInfo | None:
        for line in self._read_lines():
            meta = VideoStreamInfo.model_validate_json(line)
            if meta.host == self._host and meta.path == path:
                return meta
        return None

    def _remove_meta(self, host: str, path: str) -> bool:
        found = False
        kept: list[str] = []
        for line in self._read_lines():
            meta = VideoStreamInfo.model_validate_json(line)
            if meta.host == host and meta.path == path:
                found = True
            else:
                kept.append(line)
        if found:
            self._write_lines(kept)
        return found

    def _upsert_meta(self, meta: VideoStreamInfo) -> None:
        lines = self._read_lines()
        kept = [
            line for line in lines
            if VideoStreamInfo.model_validate_json(line).locator != meta.locator
        ]
        kept.append(meta.model_dump_json())
        self._write_lines(kept)

    def _read_lines(self) -> list[str]:
        if not self._index_path.exists():
            return []
        text = self._index_path.read_text(encoding="utf-8")
        return [line for line in text.splitlines() if line.strip()]

    def _write_lines(self, lines: list[str]) -> None:
        content = "\n".join(lines)
        if content:
            content += "\n"
        self._index_path.write_text(content, encoding="utf-8")


class VideoStreamResourceMeta(ResourceStorageMeta):
    """Registration declaration for the video-stream:// scheme (seed bucket).

    The host is given explicitly by the declaring side in resources.py (currently
    webcam); rows of other kinds are visible to the list_infos(host=None) aggregate
    without registration. The factory builds a disk-index storage from streams_root()
    (like LocalVideoResourceMeta: pure construction, no side effects).
    """

    def __init__(self, host: str) -> None:
        self._host = host

    def scheme(self) -> str:
        return "video-stream"

    @property
    def host(self) -> str:
        return self._host

    def description(self) -> str:
        return (
            "实时视频流:video-stream://{kind}/{device},"
            "生产端上线/下线直写共享索引"
        )

    def factory(self, con: IoCContainer) -> VideoStreamStorage:
        from ghoshell_moss.contracts.workspace import Workspace

        workspace = con.force_fetch(Workspace)
        return VideoStreamStorage(streams_root(workspace), host=self._host)
