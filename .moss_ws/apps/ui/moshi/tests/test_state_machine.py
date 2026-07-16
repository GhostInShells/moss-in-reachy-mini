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
from framework.resources.course import CourseResourceStorage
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
    """browse 子 channel 只在构建时握 window 句柄，状态机测试不触发其命令。"""

    def __init__(self):
        self.webview = _FakeWebview()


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
    (cdir / ".meta.md").write_text(_META.format(desc=desc), encoding="utf-8")
    for filename, body in chapters.items():
        (cdir / filename).write_text(body, encoding="utf-8")


async def _build_available(storage: CourseResourceStorage) -> dict[str, CourseMeta]:
    result: dict[str, CourseMeta] = {}
    for info in await storage.list_infos():
        if info.chapter_id:
            continue
        result[info.course_name] = CourseMeta(
            title=info.title,
            chapter_count=info.chapter_count,
            duration=info.total_duration,
        )
    return result


class _Harness:
    """一个 running 的 CTMLShell + moshi channel，暴露 run(ctml) 与 meta()。"""

    def __init__(self, shell):
        self._shell = shell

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
    courses = tmp_path / "courses"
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
    channel = build_moshi_channel(
        storage, available, LocalStorage(states_dir), FakeWindow()
    )

    shell = new_ctml_shell()
    shell.main_channel.import_channels(channel)
    async with shell:
        yield _Harness(shell)


# ── 启动即默认态 ────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_startup_is_default_state(tmp_path):
    async with moshi_harness(tmp_path) as h:
        assert await h.state() == "default"


@pytest.mark.asyncio
async def test_default_commands_only_plot_axis(tmp_path):
    async with moshi_harness(tmp_path) as h:
        cmds = await h.commands()
        assert {"load_course", "unload_course", "switch_state"} <= cmds
        # 备课/章节命令不在 default 态并入
        assert "create_course" not in cmds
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
async def test_authoring_state_exposes_write_channel(tmp_path):
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        assert await h.state() == "authoring"
        cmds = await h.commands()
        assert {"create_course", "write_course_file", "edit_course_file"} <= cmds
        assert "load_course" in cmds  # authoring 亦可 load（翻参照）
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
async def test_authoring_context_is_source_view(tmp_path):
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        await h.run('<moshi:load_course name="show"/>')
        ctx = await h.context_text()
        assert "DISCIPLINE_AUTHORING" in ctx
        assert "【原文视图】" in ctx  # 原文视图注入
        assert "单章正文MARK_DETAIL" in ctx


@pytest.mark.asyncio
async def test_narrating_context_has_overview_and_detail(tmp_path):
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:load_course name="show"/>')
        await h.run('<moshi:switch_state name="narrating"/>')
        ctx = await h.context_text()
        assert "DISCIPLINE_NARRATING" in ctx
        assert "【当前剧本】" in ctx  # 概况
        assert "单章正文MARK_DETAIL" in ctx  # 详文留槽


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
