"""通用文件编辑 channel + 文本编辑 helper 的真链路测试。

真组件走真磁盘：EditableFile 实现直接读写 tmp_path 下的真文件，无内部 mock。
helper 层（parse/match/section_titles）纯函数直测；channel 层走 test_channel 的
真 CTML 管线，端到端验证 write/edit/原文视图。
"""

from pathlib import Path

import pytest
from ghoshell_moss.core.blueprint.channel_builder import test_channel as run_channel

from framework.channels.file_edit import EditableFile, build_file_edit_channel
from framework.channels.text_edit import (
    FileEditError,
    match_sections,
    parse_search_replace_block,
    section_titles,
)


# ── 真磁盘 EditableFile ─────────────────────────────────────────────────────

class DiskFile(EditableFile):
    """走真文件系统的 EditableFile 实现（无 mock）。"""

    def __init__(self, path: Path, name: str) -> None:
        self._path = path
        self.name = name

    def read(self) -> str:
        return self._path.read_text(encoding="utf-8")

    def write(self, content: str) -> None:
        self._path.write_text(content, encoding="utf-8")


def _make_provider(tmp_path: Path, files: dict[str, str]):
    """在 tmp_path 落盘 files（name→内容），返回现取的 provider。"""
    disk_files = []
    for name, content in files.items():
        p = tmp_path / name
        p.write_text(content, encoding="utf-8")
        disk_files.append(DiskFile(p, name))
    return lambda: list(disk_files)


# ── helper: parse_search_replace_block ──────────────────────────────────────

def test_parse_normal():
    text = "<<<<<<< SEARCH\nold\n=======\nnew\n>>>>>>> REPLACE"
    assert parse_search_replace_block(text) == ("old", "new")


def test_parse_multiline_and_empty_replace():
    text = "<<<<<<< SEARCH\na\nb\n=======\n>>>>>>> REPLACE"
    old, new = parse_search_replace_block(text)
    assert old == "a\nb"
    assert new == ""


def test_parse_missing_search_marker():
    with pytest.raises(FileEditError, match="缺少开标记"):
        parse_search_replace_block("=======\nnew\n>>>>>>> REPLACE")


def test_parse_missing_divider():
    with pytest.raises(FileEditError, match="缺少分隔线"):
        parse_search_replace_block("<<<<<<< SEARCH\nold\n>>>>>>> REPLACE")


def test_parse_missing_replace_marker():
    with pytest.raises(FileEditError, match="缺少闭标记"):
        parse_search_replace_block("<<<<<<< SEARCH\nold\n=======\nnew")


def test_parse_empty_search():
    with pytest.raises(FileEditError, match="SEARCH 段为空"):
        parse_search_replace_block("<<<<<<< SEARCH\n=======\nnew\n>>>>>>> REPLACE")


def test_parse_wrong_order():
    text = "=======\n>>>>>>> REPLACE\n<<<<<<< SEARCH"
    with pytest.raises(FileEditError, match="顺序错误"):
        parse_search_replace_block(text)


def test_parse_duplicate_marker():
    text = "<<<<<<< SEARCH\na\n<<<<<<< SEARCH\n=======\nb\n>>>>>>> REPLACE"
    with pytest.raises(FileEditError, match="多个"):
        parse_search_replace_block(text)


# ── helper: match_sections ──────────────────────────────────────────────────

def test_match_zero_hits():
    assert match_sections("## A\nfoo", "bar") == []


def test_match_single_hit_in_section():
    text = "## 大纲\nfoo bar\n## 素材\nbaz"
    assert match_sections(text, "foo") == ["大纲"]


def test_match_multi_hits_across_sections():
    text = "## A\nX here\n## B\nX again"
    assert match_sections(text, "X") == ["A", "B"]


def test_match_before_first_heading_is_文首():
    text = "intro X\n## A\nbody"
    assert match_sections(text, "intro") == ["文首"]


def test_match_empty_needle():
    assert match_sections("## A\nfoo", "") == []


# ── helper: section_titles ──────────────────────────────────────────────────

def test_section_titles_normal():
    text = "---\ndescription: x\n---\n## 大纲\nfoo\n## 素材\nbar"
    assert section_titles(text) == ["大纲", "素材"]


def test_section_titles_empty_is_valid():
    assert section_titles("正文没有标题") == []


# ── channel: write_file ─────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_write_file_hit_lands_on_disk(tmp_path):
    provider = _make_provider(tmp_path, {"01.md": "old content"})
    chan = build_file_edit_channel(provider)
    tasks = await run_channel(
        chan,
        ctml='<file_edit:write_file name="01.md">## 新节\n全新内容</file_edit:write_file>',
    )
    result = str(await tasks[0])
    assert "已写入 01.md（覆盖）" in result
    assert "新节" in result  # 节结构报告
    assert (tmp_path / "01.md").read_text(encoding="utf-8") == "## 新节\n全新内容"


@pytest.mark.asyncio
async def test_write_file_not_in_manifest_errors(tmp_path):
    provider = _make_provider(tmp_path, {"01.md": "x"})
    chan = build_file_edit_channel(provider)
    tasks = await run_channel(
        chan,
        ctml='<file_edit:write_file name="99.md">whatever</file_edit:write_file>',
    )
    result = str(await tasks[0])
    assert "未写入" in result
    assert "不在可编辑清单" in result
    assert "01.md" in result  # 附可选清单


# ── channel: edit_file ──────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_edit_file_search_replace_hit(tmp_path):
    provider = _make_provider(tmp_path, {"01.md": "## A\nhello world\n## B\nbye"})
    chan = build_file_edit_channel(provider)
    body = "<<<<<<< SEARCH\nhello world\n=======\nhello moss\n>>>>>>> REPLACE"
    tasks = await run_channel(
        chan,
        ctml=f'<file_edit:edit_file name="01.md"><![CDATA[{body}]]></file_edit:edit_file>',
    )
    result = str(await tasks[0])
    assert "已改 1 处" in result
    assert "## A" in result  # 命中节坐标
    assert (tmp_path / "01.md").read_text(encoding="utf-8") == "## A\nhello moss\n## B\nbye"


@pytest.mark.asyncio
async def test_edit_file_zero_hits(tmp_path):
    provider = _make_provider(tmp_path, {"01.md": "## A\nfoo"})
    chan = build_file_edit_channel(provider)
    body = "<<<<<<< SEARCH\nnonexistent\n=======\nnew\n>>>>>>> REPLACE"
    tasks = await run_channel(
        chan,
        ctml=f'<file_edit:edit_file name="01.md"><![CDATA[{body}]]></file_edit:edit_file>',
    )
    result = str(await tasks[0])
    assert "找到 0 处" in result
    assert (tmp_path / "01.md").read_text(encoding="utf-8") == "## A\nfoo"  # 未动


@pytest.mark.asyncio
async def test_edit_file_multi_hits(tmp_path):
    provider = _make_provider(tmp_path, {"01.md": "## A\nX\n## B\nX"})
    chan = build_file_edit_channel(provider)
    body = "<<<<<<< SEARCH\nX\n=======\nY\n>>>>>>> REPLACE"
    tasks = await run_channel(
        chan,
        ctml=f'<file_edit:edit_file name="01.md"><![CDATA[{body}]]></file_edit:edit_file>',
    )
    result = str(await tasks[0])
    assert "出现 2 处" in result
    assert (tmp_path / "01.md").read_text(encoding="utf-8") == "## A\nX\n## B\nX"  # 未动


# ── channel: post_write 回调 ────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_post_write_callback_invoked(tmp_path):
    provider = _make_provider(tmp_path, {"01.md": "x"})
    seen: list[str] = []

    def post_write(name: str) -> str:
        seen.append(name)
        return f"[回调报告 {name}]"

    chan = build_file_edit_channel(provider, post_write=post_write)
    tasks = await run_channel(
        chan,
        ctml='<file_edit:write_file name="01.md">new</file_edit:write_file>',
    )
    result = str(await tasks[0])
    assert seen == ["01.md"]
    assert "[回调报告 01.md]" in result


@pytest.mark.asyncio
async def test_post_write_async_callback(tmp_path):
    provider = _make_provider(tmp_path, {"01.md": "x"})

    async def post_write(name: str) -> str:
        return f"[async {name}]"

    chan = build_file_edit_channel(provider, post_write=post_write)
    tasks = await run_channel(
        chan,
        ctml='<file_edit:write_file name="01.md">new</file_edit:write_file>',
    )
    assert "[async 01.md]" in str(await tasks[0])


# ── channel: context_messages 原文视图 ──────────────────────────────────────

@pytest.mark.asyncio
async def test_context_messages_injects_source(tmp_path):
    provider = _make_provider(tmp_path, {"01.md": "内容一", "02.md": "内容二"})
    chan = build_file_edit_channel(provider)
    msgs = await chan.build.get_context_messages()
    body = "\n".join(str(m) for m in msgs)
    assert "01.md" in body and "内容一" in body
    assert "02.md" in body and "内容二" in body


@pytest.mark.asyncio
async def test_context_messages_reflects_new_content_after_write(tmp_path):
    provider = _make_provider(tmp_path, {"01.md": "旧内容"})
    chan = build_file_edit_channel(provider)
    await run_channel(
        chan,
        ctml='<file_edit:write_file name="01.md">崭新内容</file_edit:write_file>',
    )
    msgs = await chan.build.get_context_messages()
    body = "\n".join(str(m) for m in msgs)
    assert "崭新内容" in body
    assert "旧内容" not in body


@pytest.mark.asyncio
async def test_inject_source_false_no_context(tmp_path):
    provider = _make_provider(tmp_path, {"01.md": "x"})
    chan = build_file_edit_channel(provider, inject_source=False)
    msgs = await chan.build.get_context_messages()
    body = "\n".join(str(m) for m in msgs)
    assert "原文视图" not in body


# ── FileEditError / CourseWriteError 别名等价 ───────────────────────────────

def test_course_write_error_is_alias():
    from framework.resources.course import CourseWriteError

    assert CourseWriteError is FileEditError
