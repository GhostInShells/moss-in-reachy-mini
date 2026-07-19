"""通用编辑器 channel + 文本编辑 helper 的真链路测试。

真组件走真磁盘：WorkspaceFileResolver 根锚 tmp_path，pin/pin_dir/read_file/
write_file/edit_file/create_file 全走真文件系统，无内部 mock。helper 层
（parse/match/section_titles）纯函数直测；channel 层走 test_channel 的真 CTML 管线。

pin 模型：只有 pin / pin_dir 声明进可编辑集的文件才能读写改；context 只注入
可编辑清单（文件名，不含正文），正文靠 read_file 按需拉取。

写路径回报协议：成功静默（awaited 结果为 None，不产生 Observe）；失败 / post_write
返回非空报告才有 Observe。断言口径：成功 → ``_run_silent`` + 磁盘状态；失败 → ``_run``
文案。
"""

from pathlib import Path

import pytest
from ghoshell_moss.core.blueprint.channel_builder import test_channel as run_channel

from framework.channels.editor import (
    WorkspaceFileResolver,
    build_editor_channel,
)
from framework.channels.text_edit import (
    FileEditError,
    match_sections,
    parse_search_replace_block,
    section_titles,
)


# ── seed + channel 构造 ──────────────────────────────────────────────────────

def _seed(tmp_path: Path, files: dict[str, str]) -> None:
    """在 tmp_path 落盘 files（相对逻辑名 → 内容），自动建父目录。"""
    for name, content in files.items():
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


def _channel(tmp_path: Path, **kwargs):
    return build_editor_channel(WorkspaceFileResolver(tmp_path), **kwargs)


async def _run(chan, ctml: str) -> str:
    tasks = await run_channel(chan, ctml=ctml)
    return str(await tasks[0])


async def _run_silent(chan, ctml: str) -> None:
    """跑一条写命令并断言成功静默：awaited 结果必须是 None（无 Observe）。"""
    tasks = await run_channel(chan, ctml=ctml)
    result = await tasks[0]
    assert result is None, f"写路径成功应静默，却拿到回报：{result}"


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


# ── resolver: WorkspaceFileResolver 解析 + 穿越防护 ─────────────────────────

def test_resolver_resolves_relative(tmp_path):
    _seed(tmp_path, {"a/01.md": "hi"})
    r = WorkspaceFileResolver(tmp_path)
    f = r.resolve("a/01.md")
    assert f.name == "a/01.md"
    assert f.read() == "hi"


def test_resolver_rejects_traversal(tmp_path):
    r = WorkspaceFileResolver(tmp_path)
    with pytest.raises(FileEditError, match="越界"):
        r.resolve("../escape.md")


def test_resolver_rejects_absolute(tmp_path):
    r = WorkspaceFileResolver(tmp_path)
    with pytest.raises(FileEditError, match="绝对路径"):
        r.resolve("/etc/passwd")


def test_resolver_missing_file_errors(tmp_path):
    r = WorkspaceFileResolver(tmp_path)
    with pytest.raises(FileEditError, match="不存在"):
        r.resolve("nope.md")


# ── channel: pin → write 放行 ───────────────────────────────────────────────

@pytest.mark.asyncio
async def test_write_before_pin_refused(tmp_path):
    _seed(tmp_path, {"01.md": "old"})
    chan = _channel(tmp_path)
    result = await _run(
        chan, '<editor:write_file name="01.md">新内容</editor:write_file>'
    )
    assert "未写入" in result and "不在可编辑集" in result
    assert (tmp_path / "01.md").read_text(encoding="utf-8") == "old"  # 未动


@pytest.mark.asyncio
async def test_pin_then_write_lands_on_disk(tmp_path):
    _seed(tmp_path, {"01.md": "old"})
    chan = _channel(tmp_path)
    await _run(chan, '<editor:pin name="01.md"/>')
    # 成功静默：无 Observe 回报，落盘为准
    await _run_silent(
        chan, '<editor:write_file name="01.md">## 新节\n全新内容</editor:write_file>'
    )
    assert (tmp_path / "01.md").read_text(encoding="utf-8") == "## 新节\n全新内容"


# ── channel: pin_dir + exclude ──────────────────────────────────────────────

@pytest.mark.asyncio
async def test_pin_dir_makes_members_editable(tmp_path):
    _seed(tmp_path, {"c/01.md": "a", "c/02.md": "b", "c/COURSE.md": "meta"})
    chan = _channel(tmp_path)
    result = await _run(chan, '<editor:pin_dir name="c" exclude="COURSE.md"/>')
    assert "已 pin 目录 c" in result
    assert "排除 1 个" in result
    # 成员可写（成功静默）
    await _run_silent(
        chan, '<editor:write_file name="c/01.md">改动</editor:write_file>'
    )
    assert (tmp_path / "c/01.md").read_text(encoding="utf-8") == "改动"
    # 被 exclude 的不可写
    excluded = await _run(
        chan, '<editor:write_file name="c/COURSE.md">篡改</editor:write_file>'
    )
    assert "未写入" in excluded
    assert (tmp_path / "c/COURSE.md").read_text(encoding="utf-8") == "meta"


@pytest.mark.asyncio
async def test_pin_dir_covers_new_file(tmp_path):
    # pin_dir 覆盖日后新建的文件：create_file 在目录内建的文件立即可写
    _seed(tmp_path, {"c/01.md": "a"})
    chan = _channel(tmp_path)
    await _run(chan, '<editor:pin_dir name="c"/>')
    await _run_silent(chan, '<editor:create_file name="c/02.md"/>')
    assert (tmp_path / "c/02.md").exists()


# ── channel: unpin（单文件 / 目录 / 空清全部）────────────────────────────────

@pytest.mark.asyncio
async def test_unpin_single_file(tmp_path):
    _seed(tmp_path, {"01.md": "x"})
    chan = _channel(tmp_path)
    await _run(chan, '<editor:pin name="01.md"/>')
    await _run(chan, '<editor:unpin name="01.md"/>')
    result = await _run(
        chan, '<editor:write_file name="01.md">y</editor:write_file>'
    )
    assert "未写入" in result  # unpin 后不再可写


@pytest.mark.asyncio
async def test_unpin_dir_by_name(tmp_path):
    _seed(tmp_path, {"c/01.md": "x"})
    chan = _channel(tmp_path)
    await _run(chan, '<editor:pin_dir name="c"/>')
    result = await _run(chan, '<editor:unpin name="c"/>')
    assert "已 unpin c" in result
    write = await _run(
        chan, '<editor:write_file name="c/01.md">y</editor:write_file>'
    )
    assert "未写入" in write


@pytest.mark.asyncio
async def test_unpin_empty_clears_all(tmp_path):
    _seed(tmp_path, {"01.md": "x", "c/02.md": "y"})
    chan = _channel(tmp_path)
    await _run(chan, '<editor:pin name="01.md"/>')
    await _run(chan, '<editor:pin_dir name="c"/>')
    result = await _run(chan, "<editor:unpin/>")
    assert "已清空可编辑集" in result
    assert "未写入" in await _run(
        chan, '<editor:write_file name="01.md">z</editor:write_file>'
    )
    assert "未写入" in await _run(
        chan, '<editor:write_file name="c/02.md">z</editor:write_file>'
    )


@pytest.mark.asyncio
async def test_unpin_miss_reports(tmp_path):
    chan = _channel(tmp_path)
    result = await _run(chan, '<editor:unpin name="ghost"/>')
    assert "未命中任何 pin 项" in result


# ── channel: read_file ──────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_read_file_returns_disk_content(tmp_path):
    _seed(tmp_path, {"01.md": "磁盘原文XYZ"})
    chan = _channel(tmp_path)
    await _run(chan, '<editor:pin name="01.md"/>')
    result = await _run(chan, '<editor:read_file name="01.md"/>')
    assert "磁盘原文XYZ" in result
    assert "01.md" in result


@pytest.mark.asyncio
async def test_read_file_before_pin_refused(tmp_path):
    _seed(tmp_path, {"01.md": "x"})
    chan = _channel(tmp_path)
    result = await _run(chan, '<editor:read_file name="01.md"/>')
    assert "未读取" in result and "不在可编辑集" in result


@pytest.mark.asyncio
async def test_read_file_reflects_latest_after_write(tmp_path):
    _seed(tmp_path, {"01.md": "旧内容"})
    chan = _channel(tmp_path)
    await _run(chan, '<editor:pin name="01.md"/>')
    await _run(chan, '<editor:write_file name="01.md">崭新内容</editor:write_file>')
    result = await _run(chan, '<editor:read_file name="01.md"/>')
    assert "崭新内容" in result
    assert "旧内容" not in result


# ── channel: create_file 自动 pin ───────────────────────────────────────────

@pytest.mark.asyncio
async def test_create_file_lands_and_auto_pins(tmp_path):
    chan = _channel(tmp_path)
    await _run_silent(
        chan, '<editor:create_file name="new/01.md">## 起始\n初稿</editor:create_file>'
    )
    assert (tmp_path / "new/01.md").read_text(encoding="utf-8") == "## 起始\n初稿"
    # 自动 pin：随后可写（同样成功静默），无需再 pin
    await _run_silent(
        chan, '<editor:write_file name="new/01.md">## 起始\n二稿</editor:write_file>'
    )
    assert (tmp_path / "new/01.md").read_text(encoding="utf-8") == "## 起始\n二稿"


# ── channel: edit_file（限 pinned）──────────────────────────────────────────

@pytest.mark.asyncio
async def test_edit_file_search_replace_hit(tmp_path):
    _seed(tmp_path, {"01.md": "## A\nhello world\n## B\nbye"})
    chan = _channel(tmp_path)
    await _run(chan, '<editor:pin name="01.md"/>')
    body = "<<<<<<< SEARCH\nhello world\n=======\nhello moss\n>>>>>>> REPLACE"
    # 命中即改，成功静默；落盘为准
    await _run_silent(
        chan, f'<editor:edit_file name="01.md"><![CDATA[{body}]]></editor:edit_file>'
    )
    assert (tmp_path / "01.md").read_text(encoding="utf-8") == "## A\nhello moss\n## B\nbye"


@pytest.mark.asyncio
async def test_edit_file_zero_hits(tmp_path):
    _seed(tmp_path, {"01.md": "## A\nfoo"})
    chan = _channel(tmp_path)
    await _run(chan, '<editor:pin name="01.md"/>')
    body = "<<<<<<< SEARCH\nnonexistent\n=======\nnew\n>>>>>>> REPLACE"
    result = await _run(
        chan, f'<editor:edit_file name="01.md"><![CDATA[{body}]]></editor:edit_file>'
    )
    assert "找到 0 处" in result
    assert (tmp_path / "01.md").read_text(encoding="utf-8") == "## A\nfoo"  # 未动


@pytest.mark.asyncio
async def test_edit_file_multi_hits(tmp_path):
    _seed(tmp_path, {"01.md": "## A\nX\n## B\nX"})
    chan = _channel(tmp_path)
    await _run(chan, '<editor:pin name="01.md"/>')
    body = "<<<<<<< SEARCH\nX\n=======\nY\n>>>>>>> REPLACE"
    result = await _run(
        chan, f'<editor:edit_file name="01.md"><![CDATA[{body}]]></editor:edit_file>'
    )
    assert "出现 2 处" in result
    assert (tmp_path / "01.md").read_text(encoding="utf-8") == "## A\nX\n## B\nX"  # 未动


@pytest.mark.asyncio
async def test_edit_file_before_pin_refused(tmp_path):
    _seed(tmp_path, {"01.md": "## A\nfoo"})
    chan = _channel(tmp_path)
    body = "<<<<<<< SEARCH\nfoo\n=======\nbar\n>>>>>>> REPLACE"
    result = await _run(
        chan, f'<editor:edit_file name="01.md"><![CDATA[{body}]]></editor:edit_file>'
    )
    assert "未修改" in result and "不在可编辑集" in result


# ── channel: post_write 回调 ────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_post_write_callback_invoked(tmp_path):
    # post_write 返回非空报告：app 主动要说话，成功也走 Observe 回灌
    _seed(tmp_path, {"01.md": "x"})
    seen: list[str] = []

    def post_write(name: str) -> str:
        seen.append(name)
        return f"[回调报告 {name}]"

    chan = _channel(tmp_path, post_write=post_write)
    await _run(chan, '<editor:pin name="01.md"/>')
    result = await _run(chan, '<editor:write_file name="01.md">new</editor:write_file>')
    assert seen == ["01.md"]
    assert "[回调报告 01.md]" in result


@pytest.mark.asyncio
async def test_post_write_empty_report_stays_silent(tmp_path):
    # post_write 返回空串：回调照常执行（side effect 生效），但不打破成功静默
    _seed(tmp_path, {"01.md": "x"})
    seen: list[str] = []

    def post_write(name: str) -> str:
        seen.append(name)
        return ""

    chan = _channel(tmp_path, post_write=post_write)
    await _run(chan, '<editor:pin name="01.md"/>')
    await _run_silent(chan, '<editor:write_file name="01.md">new</editor:write_file>')
    assert seen == ["01.md"]
    assert (tmp_path / "01.md").read_text(encoding="utf-8") == "new"


@pytest.mark.asyncio
async def test_post_write_async_callback(tmp_path):
    _seed(tmp_path, {"01.md": "x"})

    async def post_write(name: str) -> str:
        return f"[async {name}]"

    chan = _channel(tmp_path, post_write=post_write)
    await _run(chan, '<editor:pin name="01.md"/>')
    result = await _run(chan, '<editor:write_file name="01.md">new</editor:write_file>')
    assert "[async 01.md]" in result


# ── channel: context_messages 可编辑清单（仅文件名，不含正文）────────────────

@pytest.mark.asyncio
async def test_context_empty_when_nothing_pinned(tmp_path):
    _seed(tmp_path, {"01.md": "内容"})
    chan = _channel(tmp_path)
    msgs = await chan.build.get_context_messages()
    assert msgs == []


@pytest.mark.asyncio
async def test_context_lists_pinned_names_not_content(tmp_path):
    _seed(tmp_path, {"01.md": "机密正文内容", "c/02.md": "目录正文"})
    chan = _channel(tmp_path)
    await _run(chan, '<editor:pin name="01.md"/>')
    await _run(chan, '<editor:pin_dir name="c"/>')
    msgs = await chan.build.get_context_messages()
    body = "\n".join(str(m) for m in msgs)
    assert "可编辑文件" in body
    assert "01.md" in body and "c/02.md" in body  # 清单含文件名
    assert "机密正文内容" not in body  # 但不含正文
    assert "目录正文" not in body


@pytest.mark.asyncio
async def test_context_excludes_are_hidden(tmp_path):
    _seed(tmp_path, {"c/01.md": "a", "c/COURSE.md": "meta"})
    chan = _channel(tmp_path)
    await _run(chan, '<editor:pin_dir name="c" exclude="COURSE.md"/>')
    msgs = await chan.build.get_context_messages()
    body = "\n".join(str(m) for m in msgs)
    assert "c/01.md" in body
    assert "COURSE.md" not in body  # 被 exclude 的不进清单


@pytest.mark.asyncio
async def test_inject_source_false_no_context(tmp_path):
    _seed(tmp_path, {"01.md": "x"})
    chan = _channel(tmp_path, inject_source=False)
    await _run(chan, '<editor:pin name="01.md"/>')
    msgs = await chan.build.get_context_messages()
    assert msgs == []
