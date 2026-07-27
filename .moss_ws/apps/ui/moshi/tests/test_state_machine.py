"""moshi 五状态机真链路测试。

走真组件、真路径：build_moshi_channel 造出真 channel（storage/states 指
tmp 目录、window 用 fake），导入真 CTMLShell，经 CTML 驱动框架内建
switch_state，从 ChannelMeta 读回「当前状态 / 可见命令 / context 投影」。
不手搓框架内部状态——状态切换、命令合并、context 合并全由框架真实执行。
"""

from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from ghoshell_moss.contracts.workspace import LocalStorage
from ghoshell_moss.core.ctml.shell.ctml_shell import new_ctml_shell

from course import CourseMeta
from framework.resources.course import COURSE_META_FILENAME, CourseResourceStorage
from main import build_moshi_channel


# ── fakes / 播种 ────────────────────────────────────────────────────────────

class _FakePage:
    class _MainFrame:
        def children(self):
            return []

    def mainFrame(self):  # noqa: N802 (Qt style)
        return self._MainFrame()


class _FakeWebview:
    def page(self):
        return _FakePage()


class FakeWindow:
    """browse 子 channel 只在构建时握 window 句柄，状态机测试不触发其命令。

    状态铭文推送（set_state_glyph）在此记录供断言——真 Qt 组件不进测试。
    """

    def __init__(self):
        self.webview = _FakeWebview()
        self.glyphs: list[tuple[str, str]] = []

    def set_state_glyph(self, label: str, course_title: str = "") -> None:
        self.glyphs.append((label, course_title))


_META = """---
description: {desc}
---

## 大纲

一行大纲
"""

_SINGLE_CHAPTER = """# all

## 大纲行标题

单章正文MARK_DETAIL
"""

_STATE_MD = {
    "default": "DISCIPLINE_DEFAULT",
    "authoring": "DISCIPLINE_AUTHORING",
    "narrating": "DISCIPLINE_NARRATING",
    "following": "DISCIPLINE_FOLLOWING",
    "discussing": "DISCIPLINE_DISCUSSING",
}


def _seed_course(courses: Path, name: str, desc: str, chapters: dict[str, str]) -> None:
    cdir = courses / name
    cdir.mkdir(parents=True)
    (cdir / COURSE_META_FILENAME).write_text(_META.format(desc=desc), encoding="utf-8")
    for filename, body in chapters.items():
        (cdir / filename).write_text(body, encoding="utf-8")


async def _build_available(storage: CourseResourceStorage) -> dict[str, CourseMeta]:
    result: dict[str, CourseMeta] = {}
    for info in await storage.list_infos():
        if info.chapter_id:
            continue
        result[info.course_name] = CourseMeta(
            chapter_count=info.chapter_count,
            duration=info.total_duration,
            description=info.description,
        )
    return result


class _Harness:
    """一个 running 的 CTMLShell + moshi channel，暴露 run(ctml) 与 meta()。"""

    def __init__(self, shell, window: FakeWindow):
        self._shell = shell
        self.window = window

    async def run(self, ctml: str):
        interp = await self._shell.interpreter(clear_after_exit=True)
        async with interp:
            interp.feed(ctml)
            interp.commit()
            tasks = await interp.wait_tasks(throw=True)
        return list(tasks.values())

    async def result(self, ctml: str) -> str:
        tasks = await self.run(ctml)
        return str(await tasks[0])

    async def meta(self):
        await self._shell.refresh_metas()
        return self._shell.channel_metas()["moshi"]

    async def commands(self) -> set[str]:
        return {c.name for c in (await self.meta()).commands}

    async def context_text(self) -> str:
        return "\n".join(str(msg) for msg in (await self.meta()).context)

    async def state(self) -> str:
        return (await self.meta()).current_state


@asynccontextmanager
async def moshi_harness(tmp_path: Path, *, multi_chapter: bool = False):
    courses = tmp_path / "moshi_courses"
    if multi_chapter:
        _seed_course(
            courses, "show", "多章课程",
            {
                "01-a.md": "# a\n\n## s1\n\n第一章正文\n",
                "02-b.md": "# b\n\n## s2\n\n第二章正文\n",
            },
        )
    else:
        _seed_course(courses, "show", "单章课程", {"01-all.md": _SINGLE_CHAPTER})

    states_dir = tmp_path / "states"
    states_dir.mkdir()
    for name, body in _STATE_MD.items():
        (states_dir / f"{name}.md").write_text(body, encoding="utf-8")

    storage = CourseResourceStorage(LocalStorage(courses))
    storage.scan()
    available = await _build_available(storage)
    window = FakeWindow()
    channel = build_moshi_channel(
        storage, available, LocalStorage(states_dir), window,
    )

    shell = new_ctml_shell()
    shell.main_channel.import_channels(channel)
    async with shell:
        yield _Harness(shell, window)


# ── 启动即默认态 ────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_startup_is_default_state(tmp_path):
    async with moshi_harness(tmp_path) as h:
        assert await h.state() == "default"


@pytest.mark.asyncio
async def test_default_commands_only_plot_axis(tmp_path):
    async with moshi_harness(tmp_path) as h:
        cmds = await h.commands()
        assert {"load_course", "switch_state"} <= cmds
        # create_course 仅备课态可发起（"备一下 X → switch → create"唯一路径）
        assert "create_course" not in cmds
        # 章节命令不在 default 态并入
        assert "next_chapter" not in cmds
        # stop_current_state 在 default 态被框架自动隐藏（封印靠此 + 纪律双保）
        assert "stop_current_state" not in cmds


@pytest.mark.asyncio
async def test_default_context_has_course_list_no_discipline_line(tmp_path):
    async with moshi_harness(tmp_path) as h:
        ctx = await h.context_text()
        assert "【可加载剧本】" in ctx
        assert "DISCIPLINE_DEFAULT" in ctx  # default 态纪律注入
        # 【当前状态】行已删除——由框架 <states> 块承担
        assert "【当前状态】" not in ctx


# ── 切态：命令随状态并入/移出 ────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_authoring_state_has_edit_file(tmp_path):
    # authoring 态有 edit_file（内建在 moshi channel），pin/unpin 不再需要。
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        assert await h.state() == "authoring"
        cmds = await h.commands()
        assert "edit_file" in cmds
        assert "create_course" in cmds
        assert "load_course" in cmds
        assert "next_chapter" not in cmds


@pytest.mark.asyncio
async def test_narrating_chapter_commands_need_multi_chapter(tmp_path):
    # 单章课：next/jump 由 _chapters_available 隐藏
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:load_course name="show"/>')
        await h.run('<moshi:switch_state name="narrating"/>')
        assert "next_chapter" not in await h.commands()


@pytest.mark.asyncio
async def test_narrating_multi_chapter_shows_chapter_commands(tmp_path):
    async with moshi_harness(tmp_path, multi_chapter=True) as h:
        await h.run('<moshi:load_course name="show"/>')
        await h.run('<moshi:switch_state name="narrating"/>')
        cmds = await h.commands()
        assert {"next_chapter", "jump_chapter"} <= cmds


# ── context 按状态分形投影 ──────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_authoring_context_has_overview_detail_and_editable(tmp_path):
    # authoring context 注入行为纪律 + 课程概况 + 章节正文 + 可编辑文件清单。
    # context 即磁盘最新内容，SEARCH 段从中逐字复制。
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        await h.run('<moshi:load_course name="show"/>')
        ctx = await h.context_text()
        assert "DISCIPLINE_AUTHORING" in ctx
        # 概况包含 COURSE.md body（大纲）
        assert "一行大纲" in ctx
        # 当前章节正文
        assert "单章正文MARK_DETAIL" in ctx
        # 可编辑文件清单
        assert "可编辑文件" in ctx
        assert "01-all.md" in ctx


@pytest.mark.asyncio
async def test_narrating_context_has_overview_and_detail(tmp_path):
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:load_course name="show"/>')
        await h.run('<moshi:switch_state name="narrating"/>')
        ctx = await h.context_text()
        assert "DISCIPLINE_NARRATING" in ctx
        assert "【当前剧本】" in ctx  # 概况
        assert "单章正文MARK_DETAIL" in ctx  # 详文留槽
        # TODO(moss-main-rejoin) 临时 Project Ground 也进入同一真 CTML context。
        assert "Moshi course ground" in ctx
        assert "State: narrating" in ctx
        assert "Chapter ID: 01-all" in ctx


@pytest.mark.asyncio
async def test_discussing_context_drops_detail(tmp_path):
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:load_course name="show"/>')
        await h.run('<moshi:switch_state name="discussing"/>')
        ctx = await h.context_text()
        assert "DISCIPLINE_DISCUSSING" in ctx
        assert "【当前剧本】" in ctx  # 概况仍在
        assert "单章正文MARK_DETAIL" not in ctx  # 详文退场（防剧透）


# ── 框架内建 switch_state 契约 ──────────────────────────────────────────────

@pytest.mark.asyncio
async def test_switch_same_state_is_noop(tmp_path):
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        msg = await h.result('<moshi:switch_state name="authoring"/>')
        assert "already running" in msg


@pytest.mark.asyncio
async def test_switch_unknown_state_reports_not_found(tmp_path):
    async with moshi_harness(tmp_path) as h:
        msg = await h.result('<moshi:switch_state name="nope"/>')
        assert "not found" in msg


# ── 两轴正交：切态不丢剧情槽 ────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_plot_slot_survives_state_switch(tmp_path):
    async with moshi_harness(tmp_path) as h:
        # authoring 态加载 → 切 narrating，详文仍在（course/current_id 闭包共享）
        await h.run('<moshi:switch_state name="authoring"/>')
        await h.run('<moshi:load_course name="show"/>')
        await h.run('<moshi:switch_state name="narrating"/>')
        assert "单章正文MARK_DETAIL" in await h.context_text()


# ── 状态铭文（人面观测点）───────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_glyph_pushed_on_startup_default(tmp_path):
    # default 启动自动切入即触发 startup 钩子；default 无人面名 → 双空整枚隐藏
    async with moshi_harness(tmp_path) as h:
        assert h.window.glyphs[-1] == ("", "")


@pytest.mark.asyncio
async def test_glyph_follows_state_switch(tmp_path):
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        assert h.window.glyphs[-1] == ("创作", "")


@pytest.mark.asyncio
async def test_glyph_course_half_on_load_and_unload(tmp_path):
    # 剧情轴变动不切态，load 处刷新铭文内容半边；
    # 回 default 自动卸载（硬地面态不变量），卸载后双空隐藏
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:load_course name="show"/>')
        label, title = h.window.glyphs[-1]
        assert label == ""
        assert title  # 挂内容即缀标题
        await h.run('<moshi:switch_state name="authoring"/>')  # 先切出 default
        await h.run('<moshi:switch_state name="default"/>')    # 回 default → 自动卸载
        assert h.window.glyphs[-1] == ("", "")


@pytest.mark.asyncio
async def test_glyph_two_axes_compose(tmp_path):
    # 挂着课切态：新态 startup 钩子刷新时课程半边保持（两轴正交在铭文上的投影）
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:load_course name="show"/>')
        _, title = h.window.glyphs[-1]
        await h.run('<moshi:switch_state name="narrating"/>')
        assert h.window.glyphs[-1] == ("AI 讲", title)


# ── edit_file 命令 ──────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_edit_file_in_authoring_writes_to_disk(tmp_path):
    # edit_file 在 authoring 态可调用，写后刷新 storage + course 闭包。
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        await h.run('<moshi:load_course name="show"/>')
        await h.run(
            '<moshi:edit_file name="01-all.md">'
            "<![CDATA[\n<<<<<<< SEARCH\n单章正文MARK_DETAIL\n=======\n单章正文UPDATED\n>>>>>>> REPLACE\n]]>"
            "</moshi:edit_file>"
        )
        # context 写后已刷新
        ctx = await h.context_text()
        assert "单章正文UPDATED" in ctx
        assert "单章正文MARK_DETAIL" not in ctx


@pytest.mark.asyncio
async def test_edit_file_not_visible_outside_authoring(tmp_path):
    # edit_file 仅挂 authoring 态，其他态不可见。
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:load_course name="show"/>')
        await h.run('<moshi:switch_state name="narrating"/>')
        assert "edit_file" not in await h.commands()


@pytest.mark.asyncio
async def test_edit_file_no_course_rejected(tmp_path):
    # 未加载课程时 edit_file 被 _course_file 拦下。
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        result = await h.result(
            '<moshi:edit_file name="01-all.md">'
            "<![CDATA[\n<<<<<<< SEARCH\ntext\n=======\nnew\n>>>>>>> REPLACE\n]]>"
            "</moshi:edit_file>"
        )
        assert "未加载课程" in result


@pytest.mark.asyncio
async def test_edit_file_path_traversal_rejected(tmp_path):
    # 路径穿越被 _course_file relative_to 防护。
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        await h.run('<moshi:load_course name="show"/>')
        result = await h.result(
            '<moshi:edit_file name="../escape.md">'
            "<![CDATA[\n<<<<<<< SEARCH\ntext\n=======\nnew\n>>>>>>> REPLACE\n]]>"
            "</moshi:edit_file>"
        )
        assert "越界" in result


@pytest.mark.asyncio
async def test_edit_file_zero_match_reports_error(tmp_path):
    # SEARCH 段 0 匹配时返回指引信息，不修改文件。
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        await h.run('<moshi:load_course name="show"/>')
        result = await h.result(
            '<moshi:edit_file name="01-all.md">'
            "<![CDATA[\n<<<<<<< SEARCH\n不存在的文本\n=======\nnew\n>>>>>>> REPLACE\n]]>"
            "</moshi:edit_file>"
        )
        assert "0 处" in result
        assert "read_file" in result


# ── read_file 命令 ──────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_read_file_returns_file_content(tmp_path):
    """read_file 返回文件完整内容，可供 SEARCH 逐字复制。"""
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        await h.run('<moshi:load_course name="show"/>')
        result = await h.result('<moshi:read_file name="01-all.md"/>')
        assert "单章正文MARK_DETAIL" in result


@pytest.mark.asyncio
async def test_read_file_not_visible_outside_authoring(tmp_path):
    """read_file 仅在 authoring 态可见。"""
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:load_course name="show"/>')
        await h.run('<moshi:switch_state name="narrating"/>')
        assert "read_file" not in await h.commands()


@pytest.mark.asyncio
async def test_read_file_no_course_rejected(tmp_path):
    """未加载课程时 read_file 被 _course_file 拦下。"""
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        result = await h.result('<moshi:read_file name="01-all.md"/>')
        assert "未加载课程" in result


@pytest.mark.asyncio
async def test_read_file_path_traversal_rejected(tmp_path):
    """路径穿越被 _course_file relative_to 防护。"""
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        await h.run('<moshi:load_course name="show"/>')
        result = await h.result('<moshi:read_file name="../escape.md"/>')
        assert "越界" in result


# ── append 命令 ──────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_append_in_authoring_appends_to_disk(tmp_path):
    """append 在 authoring 态可调用，末尾追加后 context 刷新。"""
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        await h.run('<moshi:load_course name="show"/>')
        await h.run('<moshi:append name="01-all.md" text="APPENDED"/>')
        ctx = await h.context_text()
        assert "APPENDED" in ctx


@pytest.mark.asyncio
async def test_append_not_visible_outside_authoring(tmp_path):
    """append 仅在 authoring 态可见。"""
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:load_course name="show"/>')
        await h.run('<moshi:switch_state name="narrating"/>')
        assert "append" not in await h.commands()


@pytest.mark.asyncio
async def test_append_no_course_rejected(tmp_path):
    """未加载课程时 append 返回错误。"""
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        result = await h.result('<moshi:append name="01-all.md" text="X"/>')
        assert "未加载课程" in result


# ── write_file 命令 ──────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_write_file_overwrites_content(tmp_path):
    """write_file 整写覆盖文件，写后 context 刷新。"""
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        await h.run('<moshi:load_course name="show"/>')
        await h.run('<moshi:write_file name="01-all.md" content="FULL OVERWRITE"/>')
        ctx = await h.context_text()
        assert "FULL OVERWRITE" in ctx
        assert "单章正文MARK_DETAIL" not in ctx


@pytest.mark.asyncio
async def test_write_file_write_without_read_succeeds(tmp_path):
    """write_file 不加乐观锁，未 read 直接写放行。"""
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        await h.run('<moshi:load_course name="show"/>')
        await h.run('<moshi:write_file name="01-all.md" content="NO LOCK"/>')
        ctx = await h.context_text()
        assert "NO LOCK" in ctx


# ── 乐观锁 ───────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_edit_file_stale_rejected(tmp_path):
    """read 后外部修改 → edit 抛 StaleFileError。"""
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        await h.run('<moshi:load_course name="show"/>')
        await h.run('<moshi:read_file name="01-all.md"/>')
        # 外部直接修改磁盘
        f = tmp_path / "moshi_courses" / "show" / "01-all.md"
        f.write_text("EXTERNALLY MODIFIED", encoding="utf-8")
        result = await h.result(
            '<moshi:edit_file name="01-all.md">'
            "<![CDATA[\n<<<<<<< SEARCH\n单章正文MARK_DETAIL\n=======\nNEW\n>>>>>>> REPLACE\n]]>"
            "</moshi:edit_file>"
        )
        assert "外部修改" in result


@pytest.mark.asyncio
async def test_append_stale_rejected(tmp_path):
    """read 后外部修改 → append 抛 StaleFileError。"""
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        await h.run('<moshi:load_course name="show"/>')
        await h.run('<moshi:read_file name="01-all.md"/>')
        f = tmp_path / "moshi_courses" / "show" / "01-all.md"
        f.write_text("EXTERNALLY MODIFIED", encoding="utf-8")
        result = await h.result('<moshi:append name="01-all.md" text="X"/>')
        assert "外部修改" in result


@pytest.mark.asyncio
async def test_edit_without_read_succeeds(tmp_path):
    """未 read 直接 edit 放行（乐观锁不拦）。"""
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        await h.run('<moshi:load_course name="show"/>')
        await h.run(
            '<moshi:edit_file name="01-all.md">'
            "<![CDATA[\n<<<<<<< SEARCH\n单章正文MARK_DETAIL\n=======\nNEW\n>>>>>>> REPLACE\n]]>"
            "</moshi:edit_file>"
        )
        ctx = await h.context_text()
        assert "NEW" in ctx


@pytest.mark.asyncio
async def test_consecutive_edits_succeed(tmp_path):
    """read 后连续 edit 不触发乐观锁（写成功更新 mtime）。"""
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        await h.run('<moshi:load_course name="show"/>')
        await h.run('<moshi:read_file name="01-all.md"/>')
        # 第一次 edit
        await h.run(
            '<moshi:edit_file name="01-all.md">'
            "<![CDATA[\n<<<<<<< SEARCH\n单章正文MARK_DETAIL\n=======\nFIRST\n>>>>>>> REPLACE\n]]>"
            "</moshi:edit_file>"
        )
        # 第二次 edit（无中间 read）——应成功，context 含 SECOND
        await h.run(
            '<moshi:edit_file name="01-all.md">'
            "<![CDATA[\n<<<<<<< SEARCH\nFIRST\n=======\nSECOND\n>>>>>>> REPLACE\n]]>"
            "</moshi:edit_file>"
        )
        ctx = await h.context_text()
        assert "SECOND" in ctx
