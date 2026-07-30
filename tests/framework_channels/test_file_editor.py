"""FileEditor 单元测试 —— 独立于 MOSS 框架，直接测试核心编辑逻辑。"""

from pathlib import Path

import pytest
from framework.channels.text_edit import FileEditError
from framework.file_editor import FileEditor, StaleFileError


@pytest.fixture
def editor(tmp_path: Path) -> FileEditor:
    """创建一个预播种的 FileEditor 实例。"""
    root = tmp_path / "course"
    root.mkdir()
    (root / "01-all.md").write_text("line 1\nline 2\nMARKER\nline 4\n", encoding="utf-8")
    return FileEditor(root)


# ── read ─────────────────────────────────────────────────────────────────

def test_read_returns_content(editor: FileEditor):
    text = editor.read("01-all.md")
    assert "MARKER" in text
    assert "line 1" in text


def test_read_nonexistent_file_raises(editor: FileEditor):
    with pytest.raises(FileEditError, match="不存在"):
        editor.read("nope.md")


# ── edit ─────────────────────────────────────────────────────────────────

def test_edit_replaces_content(editor: FileEditor):
    loc = editor.edit("01-all.md", "<<<<<<< SEARCH\nMARKER\n=======\nREPLACED\n>>>>>>> REPLACE")
    assert loc == "文首"
    text = editor.read("01-all.md")
    assert "REPLACED" in text
    assert "MARKER" not in text


def test_edit_zero_match_raises(editor: FileEditor):
    with pytest.raises(FileEditError, match="0 处"):
        editor.edit("01-all.md", "<<<<<<< SEARCH\nNONEXISTENT\n=======\nX\n>>>>>>> REPLACE")


def test_edit_multiple_match_raises(editor: FileEditor):
    with pytest.raises(FileEditError, match="\\d+ 处"):
        editor.edit("01-all.md", "<<<<<<< SEARCH\nline\n=======\nX\n>>>>>>> REPLACE")


def test_edit_nonexistent_file_raises(editor: FileEditor):
    with pytest.raises(FileEditError, match="不存在"):
        editor.edit("nope.md", "<<<<<<< SEARCH\nX\n=======\nY\n>>>>>>> REPLACE")


# ── append ───────────────────────────────────────────────────────────────

def test_append_adds_to_end(editor: FileEditor):
    editor.append("01-all.md", "\nAPPENDED")
    text = editor.read("01-all.md")
    assert text.endswith("APPENDED")


# ── write ────────────────────────────────────────────────────────────────

def test_write_overwrites(editor: FileEditor):
    editor.write("01-all.md", "OVERWRITTEN")
    assert editor.read("01-all.md") == "OVERWRITTEN"


# ── 路径穿越 ─────────────────────────────────────────────────────────────

def test_path_traversal_rejected(editor: FileEditor):
    with pytest.raises(FileEditError, match="越界"):
        editor.read("../escape.md")


# ── 乐观锁 ───────────────────────────────────────────────────────────────

def test_stale_edit_rejected(editor: FileEditor, tmp_path: Path):
    editor.read("01-all.md")
    # 外部修改
    (tmp_path / "course" / "01-all.md").write_text("EXTERNALLY MODIFIED", encoding="utf-8")
    with pytest.raises(StaleFileError, match="外部修改"):
        editor.edit("01-all.md", "<<<<<<< SEARCH\nline 1\n=======\nX\n>>>>>>> REPLACE")


def test_stale_append_rejected(editor: FileEditor, tmp_path: Path):
    editor.read("01-all.md")
    (tmp_path / "course" / "01-all.md").write_text("EXTERNALLY MODIFIED", encoding="utf-8")
    with pytest.raises(StaleFileError, match="外部修改"):
        editor.append("01-all.md", "\nX")


def test_edit_without_read_succeeds(editor: FileEditor):
    # 未 read → 乐观锁不拦
    editor.edit("01-all.md", "<<<<<<< SEARCH\nMARKER\n=======\nOK\n>>>>>>> REPLACE")
    assert "OK" in editor.read("01-all.md")


def test_append_without_read_succeeds(editor: FileEditor):
    editor.append("01-all.md", "\nOK")
    assert editor.read("01-all.md").endswith("OK")


def test_consecutive_edits_succeed(editor: FileEditor):
    editor.read("01-all.md")
    editor.edit("01-all.md", "<<<<<<< SEARCH\nMARKER\n=======\nFIRST\n>>>>>>> REPLACE")
    # 第二次 edit，无中间 read——mtime 已更新，不触发锁
    editor.edit("01-all.md", "<<<<<<< SEARCH\nFIRST\n=======\nSECOND\n>>>>>>> REPLACE")
    assert "SECOND" in editor.read("01-all.md")


def test_write_no_lock(editor: FileEditor, tmp_path: Path):
    editor.read("01-all.md")
    (tmp_path / "course" / "01-all.md").write_text("EXTERNALLY MODIFIED", encoding="utf-8")
    # write 不加锁，即使外部修改也不报错
    editor.write("01-all.md", "OK")


def test_write_then_edit_needs_reread(editor: FileEditor):
    """write 不参与乐观锁，write 后 edit 仍需先 read。"""
    editor.read("01-all.md")
    editor.write("01-all.md", "NEW")
    # write 不更新 mtime，旧 read 的 mtime 已过期
    with pytest.raises(StaleFileError, match="外部修改"):
        editor.edit("01-all.md", "<<<<<<< SEARCH\nNEW\n=======\nNEWER\n>>>>>>> REPLACE")
