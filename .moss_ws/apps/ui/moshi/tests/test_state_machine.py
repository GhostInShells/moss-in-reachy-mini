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

from framework.resources.course import COURSE_META_FILENAME, CourseResourceStorage
from moshi import Moshi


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

_META_WITH_MATERIALS = """---
description: {desc}
---

## 大纲

一行大纲

## 素材索引

| 语义名 | locator | 说明 |
|--------|---------|------|
| 叶子图 | pil-image://materials/leaf.jpg | 开场主视觉 |
"""

_STATE_MD = {
    "default": "DISCIPLINE_DEFAULT",
    "authoring": "DISCIPLINE_AUTHORING",
    "narrating": "DISCIPLINE_NARRATING",
    "following": "DISCIPLINE_FOLLOWING",
}


def _seed_course(
    courses: Path,
    name: str,
    desc: str,
    chapters: dict[str, str],
    meta: str | None = None,
) -> None:
    cdir = courses / name
    cdir.mkdir(parents=True)
    (cdir / COURSE_META_FILENAME).write_text(meta or _META.format(desc=desc), encoding="utf-8")
    for filename, body in chapters.items():
        (cdir / filename).write_text(body, encoding="utf-8")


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
async def moshi_harness(
    tmp_path: Path,
    *,
    multi_chapter: bool = False,
    meta_body: str | None = None,
):
    courses = tmp_path / "moshi_courses"
    if multi_chapter:
        _seed_course(
            courses, "show", "多章课程",
            {
                "01-a.md": "# a\n\n## s1\n\n第一章正文\n",
                "02-b.md": "# b\n\n## s2\n\n第二章正文\n",
            },
            meta=meta_body,
        )
    else:
        _seed_course(
            courses, "show", "单章课程", {"01-all.md": _SINGLE_CHAPTER}, meta=meta_body
        )

    states_dir = tmp_path / "states"
    states_dir.mkdir()
    for name, body in _STATE_MD.items():
        (states_dir / f"{name}.md").write_text(body, encoding="utf-8")

    configs_dir = tmp_path / "configs"
    configs_dir.mkdir()

    course_storage = CourseResourceStorage(LocalStorage(courses))
    window = FakeWindow()
    moshi = Moshi(
        course_storage, LocalStorage(states_dir), window, LocalStorage(configs_dir),
    )
    await moshi.start()
    channel = await moshi.as_channel()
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
        assert {"load_course", "switch_state", "create_course"} <= cmds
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
async def test_narrating_chapter_commands_visible_for_single_chapter(tmp_path):
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:load_course name="show"/>')
        await h.run('<moshi:switch_state name="narrating"/>')
        assert "next_chapter" in await h.commands()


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
    # context 即磁盘最新内容，编辑目标从清单（绝对路径）中逐字取。
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        await h.run('<moshi:load_course name="show"/>')
        ctx = await h.context_text()
        assert "DISCIPLINE_AUTHORING" in ctx
        # 概况包含 COURSE.md body（大纲）
        assert "一行大纲" in ctx
        # 当前章节正文
        assert "单章正文MARK_DETAIL" in ctx
        # channel 级共享的文件清单（所有状态可见）
        assert "【课程文件】" in ctx
        assert "01-all.md" in ctx


@pytest.mark.asyncio
@pytest.mark.parametrize("state_name", ["narrating", "following"])
async def test_lecture_context_has_file_map_no_chapter_body(tmp_path, state_name):
    # D4/T1：narrating/following 不再 pin 章节正文；
    # 课程数据不常驻 context——load_course 的 observe 已把 COURSE.md 放进 history；
    # channel 级文件清单（全量绝对路径）给出当前章路径供按需 file_editor:view。
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:load_course name="show"/>')
        await h.run(f'<moshi:switch_state name="{state_name}"/>')
        ctx = await h.context_text()
        assert f"DISCIPLINE_{state_name.upper()}" in ctx
        assert "【当前剧本】" not in ctx  # 概况不 pin——课程数据经 observe 进 history
        assert "【课程文件】" in ctx  # channel 级共享清单
        assert "01-all.md" in ctx  # 当前章路径在
        assert "单章正文MARK_DETAIL" not in ctx  # 正文不在 context


@pytest.mark.asyncio
async def test_load_course_observe_returns_course_meta(tmp_path):
    # 课程数据随 observe 进 history：COURSE.md 原文（frontmatter + 大纲 body）+ 当前章提示
    async with moshi_harness(tmp_path) as h:
        res = await h.result('<moshi:load_course name="show"/>')
        assert "已加载「show」" in res
        assert "当前章：第1章" in res
        assert "【COURSE.md 全文】" in res
        assert "一行大纲" in res  # COURSE.md body 在 observe 里



# ── 框架内建 switch_state 契约 ──────────────────────────────────────────────

@pytest.mark.asyncio
async def test_switch_same_state_is_noop(tmp_path):
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        msg = await h.result('<moshi:switch_state name="authoring"/>')
        assert "当前已是" in msg


@pytest.mark.asyncio
async def test_switch_unknown_state_reports_not_found(tmp_path):
    async with moshi_harness(tmp_path) as h:
        msg = await h.result('<moshi:switch_state name="nope"/>')
        assert "not found" in msg


# ── 两轴正交：切态不丢剧情槽 ────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_plot_slot_survives_state_switch(tmp_path):
    async with moshi_harness(tmp_path) as h:
        # authoring 态加载 → 切 narrating，剧情槽仍在（course/current_id 闭包共享）；
        # 通道级文件清单随之可见，但章节正文不再随切态注入。
        await h.run('<moshi:switch_state name="authoring"/>')
        await h.run('<moshi:load_course name="show"/>')
        await h.run('<moshi:switch_state name="narrating"/>')
        ctx = await h.context_text()
        assert "01-all.md" in ctx  # 剧情槽存活：文件清单随课程加载出现
        assert "单章正文MARK_DETAIL" not in ctx  # 正文不注入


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


# ── channel 级共享文件清单（绝对路径）──────────────────────────────────────


@pytest.mark.asyncio
async def test_editable_manifest_absolute_paths(tmp_path):
    # K3/K6：COURSE.md 与章节都以绝对路径列出，喂 file_editor 命令的 path 参数
    # （file_editor 拒相对路径）。COURSE.md 的 body 是备课主内容，纳入清单；
    # frontmatter 风险与章节对等，无 precheck 护栏。channel 级共享，所有状态可见。
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        await h.run('<moshi:load_course name="show"/>')
        ctx = await h.context_text()
        # 引导模型走 file_editor 命令
        assert "file_editor" in ctx
        # COURSE.md 与章节都以绝对路径出现
        assert str(tmp_path / "moshi_courses" / "show" / "COURSE.md") in ctx
        assert str(tmp_path / "moshi_courses" / "show" / "01-all.md") in ctx


# ── K8: context 每轮磁盘重读（外部 file_editor 编辑后最新投影）──────────────


@pytest.mark.asyncio
async def test_context_refreshes_after_external_chapter_edit(tmp_path):
    # K8：file_editor 在 host 进程编辑课程文件，moshi 没有写后钩子。
    # 每轮 context 从磁盘重读——下一轮注入的 detail 是磁盘最新投影。
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        await h.run('<moshi:load_course name="show"/>')
        assert "单章正文MARK_DETAIL" in await h.context_text()
        # 模拟外部 file_editor 改写章节文件
        chap = tmp_path / "moshi_courses" / "show" / "01-all.md"
        chap.write_text("# all\n\n## 大纲行标题\n\n外部改写的新章节正文\n", encoding="utf-8")
        ctx = await h.context_text()
        assert "外部改写的新章节正文" in ctx
        assert "单章正文MARK_DETAIL" not in ctx


@pytest.mark.asyncio
async def test_context_refreshes_after_external_course_edit(tmp_path):
    # K8：COURSE.md 的 body（大纲）同样每轮重读——外部改写后 overview 即时反映。
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        await h.run('<moshi:load_course name="show"/>')
        assert "一行大纲" in await h.context_text()
        meta_file = tmp_path / "moshi_courses" / "show" / "COURSE.md"
        meta_file.write_text(
            "---\ndescription: 外部改写\n---\n\n## 大纲\n\n外部改写的新大纲\n",
            encoding="utf-8",
        )
        ctx = await h.context_text()
        assert "外部改写的新大纲" in ctx
        assert "一行大纲" not in ctx


@pytest.mark.asyncio
async def test_next_chapter_sees_externally_added_chapter(tmp_path):
    # 切章前 _refresh_course 从磁盘重读：外部新增章节文件后，next_chapter 推进到新章，
    # 且下一轮 context 注入新章正文。
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        await h.run('<moshi:load_course name="show"/>')
        assert "next_chapter" in await h.commands()
        (tmp_path / "moshi_courses" / "show" / "02-b.md").write_text(
            "# b\n\n## s2\n\n外部新增的第二章正文\n", encoding="utf-8"
        )
        await h.run('<moshi:next_chapter />')
        assert "外部新增的第二章正文" in await h.context_text()
