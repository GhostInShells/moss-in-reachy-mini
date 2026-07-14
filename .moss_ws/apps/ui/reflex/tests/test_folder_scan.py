"""folder_scan 纯函数单测 —— tmp_path 真实文件系统,零 mock、零网络。"""

import os

from viewkit.helpers.folder_scan import (
    MAX_ENTRIES,
    FolderEntry,
    FolderView,
    diff_folder,
    format_size,
    scan_folder,
)


# ── format_size ──

def test_format_size():
    assert format_size(0) == "0 B"
    assert format_size(1023) == "1023 B"
    assert format_size(1024) == "1.0 KB"
    assert format_size(1536) == "1.5 KB"
    assert format_size(1024 * 1024) == "1.0 MB"
    assert format_size(3 * 1024 ** 3) == "3.0 GB"
    assert format_size(2 * 1024 ** 4) == "2.0 TB"


# ── scan_folder ──

def test_scan_sorts_dirs_first_then_name(tmp_path):
    (tmp_path / "b.txt").write_text("x")
    (tmp_path / "a.txt").write_text("y")
    (tmp_path / "zdir").mkdir()
    (tmp_path / "adir").mkdir()
    view = scan_folder(str(tmp_path))
    assert not view.missing
    assert [e.name for e in view.entries] == ["adir", "zdir", "a.txt", "b.txt"]
    assert [e.is_dir for e in view.entries] == [True, True, False, False]


def test_scan_dir_has_empty_size_file_has_size(tmp_path):
    (tmp_path / "d").mkdir()
    (tmp_path / "f.txt").write_bytes(b"12345")
    view = scan_folder(str(tmp_path))
    by_name = {e.name: e for e in view.entries}
    assert by_name["d"].size == ""
    assert by_name["f.txt"].size == "5 B"


def test_scan_missing_path(tmp_path):
    view = scan_folder(str(tmp_path / "nope"))
    assert view.missing
    assert view.entries == []


def test_scan_expands_tilde(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "dl").mkdir()
    (tmp_path / "dl" / "a.txt").write_text("x")
    view = scan_folder("~/dl")
    assert not view.missing
    assert view.path == "~/dl"  # 原样保留,展开只发生在扫盘时
    assert [e.name for e in view.entries] == ["a.txt"]


def test_scan_truncates_at_max_entries(tmp_path):
    for i in range(MAX_ENTRIES + 20):
        (tmp_path / f"f{i:04d}.txt").write_text("x")
    view = scan_folder(str(tmp_path))
    assert len(view.entries) == MAX_ENTRIES


def test_scan_does_not_follow_symlinks(tmp_path):
    target = tmp_path / "real_dir"
    target.mkdir()
    (tmp_path / "link").symlink_to(target)
    view = scan_folder(str(tmp_path))
    by_name = {e.name: e for e in view.entries}
    assert by_name["link"].is_dir is False  # 不跟符号链接:link 不算目录


# ── diff_folder ──

def _view(path, *entries):
    return FolderView(path=path, entries=list(entries))


def _entry(name, mtime=1.0, size="1 B", **kw):
    return FolderEntry(name=name, mtime=mtime, size=size, **kw)


def test_diff_first_scan_all_normal():
    curr = _view("/p", _entry("a"))
    out = diff_folder(None, curr)
    assert [e.status for e in out.entries] == ["normal"]


def test_diff_added():
    prev = _view("/p", _entry("a"))
    curr = _view("/p", _entry("a"), _entry("b"))
    out = diff_folder(prev, curr)
    assert {e.name: e.status for e in out.entries} == {"a": "normal", "b": "added"}


def test_diff_modified_on_mtime_or_size():
    prev = _view("/p", _entry("a", mtime=1.0), _entry("b", size="1 B"))
    curr = _view("/p", _entry("a", mtime=2.0), _entry("b", size="2 B"))
    out = diff_folder(prev, curr)
    assert {e.name: e.status for e in out.entries} == {"a": "modified", "b": "modified"}


def test_diff_removed_ghost_lives_one_round():
    prev = _view("/p", _entry("a"), _entry("b"))
    curr = _view("/p", _entry("a"))
    out1 = diff_folder(prev, curr)
    assert {e.name: e.status for e in out1.entries} == {"a": "normal", "b": "removed"}
    # 幽灵只活一轮:下一轮 diff 后消失
    out2 = diff_folder(out1, curr)
    assert [e.name for e in out2.entries] == ["a"]


def test_diff_decay_added_and_modified_to_normal():
    prev = _view("/p", _entry("a", status="added"), _entry("b", status="modified"))
    curr = _view("/p", _entry("a"), _entry("b"))
    out = diff_folder(prev, curr)
    assert all(e.status == "normal" for e in out.entries)


def test_diff_missing_passthrough():
    curr = FolderView(path="/p", missing=True)
    assert diff_folder(_view("/p", _entry("a")), curr) is curr
    # prev missing → 视同首扫
    prev = FolderView(path="/p", missing=True)
    curr2 = _view("/p", _entry("a"))
    out = diff_folder(prev, curr2)
    assert [e.status for e in out.entries] == ["normal"]


def test_diff_result_sorted(tmp_path):
    # removed 幽灵重排后仍按 目录优先+名称 排序
    prev = _view("/p", _entry("zz"), _entry("aa"))
    curr = _view("/p", _entry("aa"))
    out = diff_folder(prev, curr)
    assert [e.name for e in out.entries] == ["aa", "zz"]


def test_real_cycle_scan_then_diff(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("x")
    v1 = scan_folder(str(tmp_path))
    (tmp_path / "b.txt").write_text("y")
    os.utime(f, (1e9, 1e9))
    v2 = diff_folder(v1, scan_folder(str(tmp_path)))
    assert {e.name: e.status for e in v2.entries} == {"a.txt": "modified", "b.txt": "added"}
