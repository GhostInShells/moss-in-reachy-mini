"""toolbox 纯逻辑单测：scan_files / _desc / _import_items / 三个 importer。

不触碰 Qt 控件层；storage 一律用 mock，纯离线。
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from src.toolbox import (
    _AUDIO_EXTENSIONS, _IMAGE_EXTENSIONS, _desc, _import_audio, _import_image,
    _import_items, _import_video, _info_entry, scan_files,
)


class FakeStorage:
    def __init__(self, existing: list[str] | None = None,
                 fail_names: set[str] | None = None):
        self.existing = existing or []
        self.fail_names = fail_names or set()
        self.put_items = []

    async def list_infos(self, limit=-1):
        return [SimpleNamespace(file_name=n) for n in self.existing]

    async def put(self, item):
        name = getattr(getattr(item, "info", item), "file_name", None) or self._name_of(item)
        if name in self.fail_names:
            raise RuntimeError("disk full")
        self.put_items.append(item)
        return f"fake://host/{name}"

    @staticmethod
    def _name_of(item) -> str:
        for attr in ("file_name", "path", "name"):
            v = getattr(item, attr, None)
            if isinstance(v, str):
                return Path(v).name
        return "unknown"


def _touch(directory: Path, *names: str) -> None:
    for n in names:
        (directory / n).write_bytes(b"x")


# ---- scan_files ----

def test_scan_files_filters_by_extension(tmp_path):
    _touch(tmp_path, "a.mp3", "b.txt", "c.wav")
    got = scan_files(tmp_path, {".mp3", ".wav"})
    assert [p.name for p in got] == ["a.mp3", "c.wav"]


def test_scan_files_case_insensitive_suffix(tmp_path):
    _touch(tmp_path, "LOUD.MP3", "quiet.mp3")
    got = scan_files(tmp_path, {".mp3"})
    assert [p.name for p in got] == ["LOUD.MP3", "quiet.mp3"]


def test_scan_files_ignores_subdirectories(tmp_path):
    (tmp_path / "sub").mkdir()
    _touch(tmp_path / "sub", "nested.mp3")
    _touch(tmp_path, "top.mp3")
    got = scan_files(tmp_path, {".mp3"})
    assert [p.name for p in got] == ["top.mp3"]


def test_scan_files_sorted(tmp_path):
    _touch(tmp_path, "zzz.mp3", "aaa.mp3", "mmm.mp3")
    got = scan_files(tmp_path, {".mp3"})
    assert got == sorted(got)


# ---- _desc ----

def test_desc_replaces_separators_and_drops_suffix():
    assert _desc(Path("peach_blossom-spring.mp3")) == "peach blossom spring"


# ---- _info_entry ----

def test_info_entry_with_description():
    info = SimpleNamespace(path="a.mp3", file_name="a.mp3",
                           description="peach blossom")
    assert _info_entry(info) == ("a.mp3", "a.mp3", "peach blossom")


def test_info_entry_strips_blank_description():
    info = SimpleNamespace(path="a.mp3", file_name="a.mp3", description="  ")
    assert _info_entry(info) == ("a.mp3", "a.mp3", "")


def test_info_entry_falls_back_between_path_and_file_name():
    only_file = SimpleNamespace(path="", file_name="b.mp4", description="")
    assert _info_entry(only_file) == ("b.mp4", "b.mp4", "")
    only_path = SimpleNamespace(path="c.png", file_name="", description="")
    assert _info_entry(only_path) == ("c.png", "c.png", "")


# ---- _import_items ----

def _progress_recorder():
    calls = []

    def on_progress(i, total, name, status):
        calls.append((i, total, name, status))

    return calls, on_progress


@pytest.mark.asyncio
async def test_import_items_imports_new_files(tmp_path):
    _touch(tmp_path, "a.mp3", "b.mp3")
    storage = FakeStorage()
    calls, on_progress = _progress_recorder()

    stats = await _import_items(
        storage, scan_files(tmp_path, {".mp3"}), lambda p: p, on_progress,
    )

    assert stats == {"imported": 2, "skipped": 0, "errors": 0}
    assert len(storage.put_items) == 2
    assert [(i, total) for i, total, *_ in calls] == [(0, 2), (1, 2)]


@pytest.mark.asyncio
async def test_import_items_skips_existing_by_file_name(tmp_path):
    _touch(tmp_path, "old.mp3", "new.mp3")
    storage = FakeStorage(existing=["old.mp3"])
    calls, on_progress = _progress_recorder()

    stats = await _import_items(
        storage, scan_files(tmp_path, {".mp3"}), lambda p: p, on_progress,
    )

    assert stats == {"imported": 1, "skipped": 1, "errors": 0}
    assert [p.name for p in storage.put_items] == ["new.mp3"]
    skipped = [c for c in calls if c[2] == "old.mp3"]
    assert skipped and "跳过" in skipped[0][3]


@pytest.mark.asyncio
async def test_import_items_error_counts_and_continues(tmp_path):
    _touch(tmp_path, "bad.mp3", "good.mp3")
    storage = FakeStorage(fail_names={"bad.mp3"})
    calls, on_progress = _progress_recorder()

    stats = await _import_items(
        storage, scan_files(tmp_path, {".mp3"}), lambda p: p, on_progress,
    )

    assert stats == {"imported": 1, "skipped": 0, "errors": 1}
    assert [p.name for p in storage.put_items] == ["good.mp3"]
    failed = [c for c in calls if c[2] == "bad.mp3"]
    assert failed and "错误" in failed[0][3]


@pytest.mark.asyncio
async def test_import_items_empty_paths():
    storage = FakeStorage()
    stats = await _import_items(storage, [], lambda p: p, lambda *a: None)
    assert stats == {"imported": 0, "skipped": 0, "errors": 0}
    assert storage.put_items == []


# ---- importers：storage 落点与 host 透传 ----

@pytest.fixture
def capture_storage(monkeypatch):
    """把三个 storage 类换成记录 (assets_dir, host) 的工厂。"""
    created = {}

    def factory_for(key):
        def factory(assets_dir, host):
            created[key] = (Path(assets_dir), host)
            return FakeStorage()
        return factory

    monkeypatch.setattr("src.toolbox.LocalAudioStorage", factory_for("audio"))
    monkeypatch.setattr("src.toolbox.LocalImageStorage", factory_for("image"))
    monkeypatch.setattr("src.toolbox.LocalVideoStorage", factory_for("video"))
    return created


@pytest.mark.asyncio
async def test_import_audio_uses_audios_subdir(tmp_path, capture_storage):
    _touch(tmp_path, "song.mp3")
    assets = tmp_path / "assets"

    stats = await _import_audio(assets, tmp_path, "my-host", lambda *a: None)

    assert capture_storage["audio"] == (assets / "audios", "my-host")
    assert stats["imported"] == 1


@pytest.mark.asyncio
async def test_import_image_uses_pil_images_subdir(tmp_path, capture_storage):
    _touch(tmp_path, "pic.png")
    assets = tmp_path / "assets"

    stats = await _import_image(assets, tmp_path, "my-host", lambda *a: None)

    assert capture_storage["image"] == (assets / "pil-images", "my-host")
    assert stats["imported"] == 1


@pytest.mark.asyncio
async def test_import_video_uses_videos_subdir(tmp_path, capture_storage):
    _touch(tmp_path, "clip.mp4")
    assets = tmp_path / "assets"

    stats = await _import_video(assets, tmp_path, "my-host", lambda *a: None)

    assert capture_storage["video"] == (assets / "videos", "my-host")
    assert stats["imported"] == 1


def test_extension_sets_do_not_overlap():
    assert not (_AUDIO_EXTENSIONS & _IMAGE_EXTENSIONS)
