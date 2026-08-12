"""moshi 四状态机真链路测试。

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

    async def observe(self, ctml: str) -> bool:
        """运行 ctml，返回该次运行是否产生「需要 AI 观察」的回调轮（observe==True 结果）。"""
        interp = await self._shell.interpreter(clear_after_exit=True)
        async with interp:
            interp.feed(ctml)
            interp.commit()
            tasks = await interp.wait_tasks(throw=True)
            for task in tasks.values():
                await task
            return interp.interpretation().observe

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
    resource_registry=None,
    chapters: dict[str, str] | None = None,
):
    courses = tmp_path / "moshi_courses"
    if chapters is not None:
        _seed_course(courses, "show", "多章课程", chapters, meta=meta_body)
    elif multi_chapter:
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

    templates_dir = Path(__file__).resolve().parent.parent / "templates"
    course_storage = CourseResourceStorage(
        LocalStorage(courses), template_storage=LocalStorage(templates_dir)
    )
    window = FakeWindow()
    moshi = Moshi(
        course_storage, LocalStorage(states_dir), window, LocalStorage(configs_dir),
        resource_registry=resource_registry,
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
        # next_chapter/jump_chapter 只活在三态（authoring/narrating/following），default 不并入
        assert "next_chapter" not in cmds
        assert "jump_chapter" not in cmds
        # stop_current_state 在 default 态被框架自动隐藏（封印靠此 + 纪律双保）
        assert "stop_current_state" not in cmds


@pytest.mark.asyncio
async def test_default_context_has_course_list_no_discipline_line(tmp_path):
    async with moshi_harness(tmp_path) as h:
        ctx = await h.context_text()
        assert "【可加载 course】" in ctx
        assert "DISCIPLINE_DEFAULT" in ctx  # default 态纪律注入
        # 【当前状态】行已删除——由框架 <states> 块承担
        assert "【当前状态】" not in ctx


@pytest.mark.asyncio
async def test_course_list_omits_dangling_duration_comma(tmp_path):
    # 开放式 course 不写 total_duration（frontmatter 空）→ 列表渲染不带悬挂逗号「（1章, ）」。
    async with moshi_harness(tmp_path) as h:
        ctx = await h.context_text()
        assert "（1章）" in ctx
        assert ", ）" not in ctx


@pytest.mark.asyncio
async def test_course_list_renders_duration_when_present(tmp_path):
    # 有 total_duration 的 course → 列表照常渲染「（1章, 45min）」。
    meta = """---
description: 有时长
total_duration: 45min
---

## 大纲

一行大纲
"""
    async with moshi_harness(tmp_path, meta_body=meta) as h:
        ctx = await h.context_text()
        assert "（1章, 45min）" in ctx


# ── context 按状态分形投影 ──────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_authoring_context_has_course_overview_no_body(tmp_path):
    # authoring context 注入行为纪律 + channel 级 course 索引（概况→各章大纲+路径）。
    # D7：正文一律不进上下文——编辑前先 view。
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        await h.run('<moshi:load_course name="show"/>')
        ctx = await h.context_text()
        assert "DISCIPLINE_AUTHORING" in ctx
        # course 索引：当前 course + 章节大纲（title+description）+ 绝对路径
        assert "【当前 course】" in ctx
        assert "【章节大纲】" in ctx
        assert "01-all.md" in ctx
        # COURSE.md body 不再 dump——按需 view
        assert "一行大纲" not in ctx
        # 章节正文不在 context——内容按需 view
        assert "单章正文MARK_DETAIL" not in ctx


@pytest.mark.asyncio
@pytest.mark.parametrize("state_name", ["narrating", "following"])
async def test_lecture_context_has_course_overview_no_chapter_body(tmp_path, state_name):
    # D4/T1/D7：narrating/following 不 pin 章节正文；channel 级 course 索引
    # （当前 course + 章节大纲 + 全量绝对路径）所有状态共享，正文按需 file_editor:view。
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:load_course name="show"/>')
        await h.run(f'<moshi:switch_state name="{state_name}"/>')
        ctx = await h.context_text()
        assert f"DISCIPLINE_{state_name.upper()}" in ctx
        assert "【当前 course】" in ctx  # course 索引 channel 级共享（所有状态可见）
        assert "【章节大纲】" in ctx  # 每章 title+description+路径
        assert "01-all.md" in ctx  # 章节路径在（全量清单）
        assert "单章正文MARK_DETAIL" not in ctx  # 正文不在 context


@pytest.mark.asyncio
async def test_load_course_observe_returns_meta_body(tmp_path):
    # D7/D8 修订：observe 返回 COURSE.md 正文全文；不点名 file_editor；
    # 章节正文仍不进 observe（由【章节大纲】+ 讲前 view 纪律管）。
    async with moshi_harness(tmp_path) as h:
        res = await h.result('<moshi:load_course name="show"/>')
        assert "已打开 course「show」" in res
        assert "file_editor" not in res  # D8：不点名工具
        assert "【COURSE.md 正文】" in res  # 正文全文随 observe 返回
        assert "一行大纲" in res  # 大纲（正文内容）随 observe 进 history
        assert "01-all.md" not in res  # 章节文件不进 observe


@pytest.mark.asyncio
async def test_load_course_observe_strips_frontmatter(tmp_path):
    # frontmatter 剥离：【COURSE.md 正文】只含 markdown 正文，YAML frontmatter
    # （description/total_duration）不进正文——description/total_duration 由列表/定位节承载。
    # resources 已下放到章节 frontmatter，load（course 身份披露）不定位章，故 observe 不含
    # 【当前章资源】——资源随 next_chapter/jump_chapter 进章后才注入。
    meta = """---
description: frontmatter泄漏检查
total_duration: 45min
---

## 大纲

一行大纲
"""
    async with moshi_harness(tmp_path, meta_body=meta) as h:
        res = await h.result('<moshi:load_course name="show"/>')
        assert "一行大纲" in res  # 正文仍在
        assert "frontmatter泄漏检查" not in res  # description 值不进正文
        assert "description:" not in res
        assert "total_duration:" not in res
        assert "【当前章资源】" not in res  # load 不注入章节资源


@pytest.mark.asyncio
async def test_create_chapter_observe_points_to_new_file(tmp_path):
    # D7/D8：命令只给位置——create_chapter 的 observe 指向新建章节文件（绝对路径），
    # 模型直接 view 即可编辑，与 load_course/create_course 拓扑对齐。
    # name 带 ".md" 后缀时剥掉：传 "detail.md" → 建出 02-detail.md（非 .md.md）。
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        await h.run('<moshi:load_course name="show"/>')
        res = await h.result('<moshi:create_chapter name="detail.md" description="详文"/>')
        assert "已创建章节" in res
        assert "file_editor" not in res  # D8：只暴露路径，不写读取指引
        assert str(tmp_path / "moshi_courses" / "show" / "02-detail.md") in res
        assert (tmp_path / "moshi_courses" / "show" / "02-detail.md").exists()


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


# ── 切态回调轮：无课程不 observe（防自选装载）──────────────────────────────

@pytest.mark.asyncio
async def test_switch_state_no_course_does_not_observe(tmp_path):
    # 课程未加载时切态 → observe=False：不产生回调轮，从根上关掉
    # 「切态回调后自选装载课程」的机会（此时无课可续，切完静默等人点名）。
    async with moshi_harness(tmp_path) as h:
        assert await h.observe('<moshi:switch_state name="narrating"/>') is False


@pytest.mark.asyncio
async def test_switch_state_with_course_keeps_observe(tmp_path):
    # 课程已加载时切态 → observe=True 保留：续讲流程靠回调轮续命，不破。
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:load_course name="show"/>')
        assert await h.observe('<moshi:switch_state name="narrating"/>') is True


@pytest.mark.asyncio
async def test_switch_same_state_noop_never_observe(tmp_path):
    # 切同态是无操作（补丁首个分支）：无论课程是否加载都不 observe。
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="narrating"/>')
        await h.run('<moshi:load_course name="show"/>')
        assert await h.observe('<moshi:switch_state name="narrating"/>') is False


# ── 两轴正交：切态不丢 course 槽 ─────────────────────────────────────────────

@pytest.mark.asyncio
async def test_course_stays_loaded_across_state_switch(tmp_path):
    async with moshi_harness(tmp_path) as h:
        # authoring 态加载 → 切 narrating，course（current_course）仍在——channel 级文件清单随之可见；
        # 章节正文一律按需 view，不随切态注入；当前章仅以【当前章】定位标记呈现，不进正文。
        await h.run('<moshi:switch_state name="authoring"/>')
        await h.run('<moshi:load_course name="show"/>')
        await h.run('<moshi:switch_state name="narrating"/>')
        ctx = await h.context_text()
        assert "01-all.md" in ctx  # course 存活：文件清单随 course 加载出现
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
    # course 轴变动不切态，load 处刷新铭文内容半边；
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
    # 挂着课切态：新态 startup 钩子刷新时 course 半边保持（两轴正交在铭文上的投影）
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:load_course name="show"/>')
        _, title = h.window.glyphs[-1]
        await h.run('<moshi:switch_state name="narrating"/>')
        assert h.window.glyphs[-1] == ("AI 讲", title)


# ── channel 级共享文件清单（course 目录绝对一次 + 相对文件名）──────────────


@pytest.mark.asyncio
async def test_course_overview_relative_paths(tmp_path):
    # K3/K6：上下文索引省 token——course 目录绝对路径只列一次（喂 file_editor 的绝对前缀），
    # COURSE.md 与各章文件名相对本 course 目录，模型调用时拼「course 目录 + 相对路径」成绝对路径。
    # channel 级共享，所有状态可见。
    # D8：无 file_editor 读取指引——只暴露路径，模型自会 view。
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        await h.run('<moshi:load_course name="show"/>')
        ctx = await h.context_text()
        assert "file_editor" not in ctx  # D8：不写读取指引
        # course 目录绝对路径只出现一次，COURSE.md 与章节文件名皆相对
        assert f"course 目录 → {tmp_path / 'moshi_courses' / 'show'}" in ctx
        assert "COURSE.md（元数据）" in ctx
        assert "01-all.md" in ctx
        assert str(tmp_path / "moshi_courses" / "show" / "01-all.md") not in ctx


# ── K8: context 每轮磁盘重读（外部 file_editor 编辑后最新投影）──────────────


@pytest.mark.asyncio
async def test_context_refreshes_after_external_course_edit(tmp_path):
    # K8：章节 title/description 每轮磁盘重读——外部改写章节 md 后，
    # 【章节大纲】即时反映新标题/描述。
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        await h.run('<moshi:load_course name="show"/>')
        assert "第1章「01-all」" in await h.context_text()
        ch_file = tmp_path / "moshi_courses" / "show" / "01-all.md"
        ch_file.write_text(
            "---\ntitle: 外部改写章\ndescription: 外部改写的新描述\n---\n\n"
            "## 大纲行标题\n\n正文\n",
            encoding="utf-8",
        )
        ctx = await h.context_text()
        assert "第1章「外部改写章」 — 外部改写的新描述" in ctx
        assert "第1章「all」" not in ctx


@pytest.mark.asyncio
async def test_course_overview_sees_externally_added_chapter(tmp_path):
    # K8/D7：channel 级 course 索引每轮从磁盘重读——外部新增章节文件后，下一轮 context
    # 的【章节大纲】里出现新章路径（无 next_chapter，模型直接 view 新章即可）。
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        await h.run('<moshi:load_course name="show"/>')
        assert "02-b.md" not in await h.context_text()
        (tmp_path / "moshi_courses" / "show" / "02-b.md").write_text(
            "# b\n\n## s2\n\n外部新增的第二章正文\n", encoding="utf-8"
        )
        ctx = await h.context_text()
        assert "02-b.md" in ctx
        assert "外部新增的第二章正文" not in ctx  # 正文仍不在 context，按需 view


# ── 章节资源注入 + next_chapter/jump_chapter ─────────────────────────────
#
# resources 声明挂在章节 frontmatter（ChapterMeta.resources）。next_chapter/jump_chapter
# 把 current_chapter 指向该章，_current_chapter() 每轮从磁盘重读，moshi 校验（registry.get）
# 后注入【当前章资源】块到命令 observe 与 channel 级 context——随章切换动态变化。
# 两个命令只注册在 authoring/narrating/following 三态（default 无），
# 并受 available 门控：未 load_course 时不露面。

_CHAPTER_WITH_RESOURCES = """---
title: {title}
description: {desc}
resources:
{pres}
---

# {title}

{body}
"""

# 建章模板形态：`- ` 空项（解析为 None）——须滤掉，不得产出 "None" locator
_CHAPTER_WITH_EMPTY_RESOURCE_ITEM = """---
title: {title}
description: {desc}
resources:
  -  # 本章资源依赖声明：暂无则留空
---

# {title}

{body}
"""


class _FakeItem:
    def __init__(self, description: str = ""):
        self.info = _SimpleInfo(description)


class _SimpleInfo:
    def __init__(self, description: str = ""):
        self.description = description


class _FakeRegistry:
    """moshi 只调 registry.get(locator) → ResourceItem | None，够用的最小桩。"""

    def __init__(self, known: dict[str, str]):
        self._known = known  # locator → description

    async def get(self, locator: str):
        if locator in self._known:
            return _FakeItem(self._known[locator])
        return None


def _ch_res(resources: list[str], body: str = "正文", title: str = "a") -> str:
    """单章脚手架：resources 逐行 `  - locator`，title 可指定（默认 a）。"""
    pres = "\n".join(f"  - {r}" for r in resources)
    return _CHAPTER_WITH_RESOURCES.format(title=title, desc="章一", pres=pres, body=body)


# ── next_chapter / jump_chapter 命令可见性 ─────────────────────────────────


@pytest.mark.asyncio
async def test_chapter_commands_visible_in_three_states(tmp_path):
    # load_course 后：authoring/narrating/following 的可见命令含 next_chapter/jump_chapter；
    # 回 default（硬地面态，自动卸课）不含——三态专属命令，default 不并入。
    async with moshi_harness(tmp_path, multi_chapter=True) as h:
        await h.run('<moshi:load_course name="show"/>')
        for state in ("authoring", "narrating", "following"):
            await h.run(f'<moshi:switch_state name="{state}"/>')
            cmds = await h.commands()
            assert "next_chapter" in cmds, state
            assert "jump_chapter" in cmds, state
        await h.run('<moshi:switch_state name="default"/>')
        cmds = await h.commands()
        assert "next_chapter" not in cmds
        assert "jump_chapter" not in cmds


@pytest.mark.asyncio
async def test_chapter_commands_hidden_without_course(tmp_path):
    # 未 load_course：current_course 为空 → available 门控拦截，三态命令列表都不含 next/jump
    async with moshi_harness(tmp_path, multi_chapter=True) as h:
        for state in ("authoring", "narrating", "following"):
            await h.run(f'<moshi:switch_state name="{state}"/>')
            cmds = await h.commands()
            assert "next_chapter" not in cmds, state
            assert "jump_chapter" not in cmds, state


# ── next_chapter / jump_chapter 返回章节正文 ───────────────────────────────


@pytest.mark.asyncio
async def test_next_chapter_returns_body_and_advances(tmp_path):
    # next_chapter 把章节正文全文放进 observe 返回，并把 current_chapter 推进；再 next 进第2章
    async with moshi_harness(tmp_path, multi_chapter=True) as h:
        await h.run('<moshi:switch_state name="narrating"/>')
        await h.run('<moshi:load_course name="show"/>')
        res1 = await h.result('<moshi:next_chapter/>')
        assert "第1章「01-a」" in res1
        assert "第一章正文" in res1  # 正文全文随 observe 返回
        res2 = await h.result('<moshi:next_chapter/>')
        assert "第2章「02-b」" in res2
        assert "第二章正文" in res2


@pytest.mark.asyncio
async def test_next_chapter_last_does_not_advance(tmp_path):
    # 末章 next_chapter → 提示不再推进；连续 next 仍是末章提示，不推进到不存在的第3章
    async with moshi_harness(tmp_path, multi_chapter=True) as h:
        await h.run('<moshi:switch_state name="narrating"/>')
        await h.run('<moshi:load_course name="show"/>')
        await h.run('<moshi:next_chapter/>')
        await h.run('<moshi:next_chapter/>')  # 到第2章（末章）
        res = await h.result('<moshi:next_chapter/>')
        assert "已是最后一章，不再推进。" in res
        assert "已是最后一章，不再推进。" in await h.result('<moshi:next_chapter/>')


@pytest.mark.asyncio
async def test_jump_chapter_returns_body(tmp_path):
    async with moshi_harness(tmp_path, multi_chapter=True) as h:
        await h.run('<moshi:switch_state name="narrating"/>')
        await h.run('<moshi:load_course name="show"/>')
        res = await h.result('<moshi:jump_chapter id="02-b"/>')
        assert "第2章「02-b」" in res
        assert "第二章正文" in res


@pytest.mark.asyncio
async def test_jump_chapter_unknown_lists_ids(tmp_path):
    async with moshi_harness(tmp_path, multi_chapter=True) as h:
        await h.run('<moshi:switch_state name="narrating"/>')
        await h.run('<moshi:load_course name="show"/>')
        res = await h.result('<moshi:jump_chapter id="nope"/>')
        assert "未知章节" in res
        assert "01-a" in res
        assert "02-b" in res


# ── 章节级资源注入：随章切换动态变化 ───────────────────────────────────────


@pytest.mark.asyncio
async def test_next_chapter_injects_chapter_resource_block(tmp_path):
    # 章节级 resources：load 不定位章 → 无资源块；next_chapter 进第1章 → observe 与 context
    # 注入【当前章资源】；再 next 进第2章 → 资源随章切换（换成第2章清单）。
    chapters = {
        "01-a.md": _ch_res(["pil-image://workspace-assets/无眼的我.png"]),
        "02-b.md": _ch_res(["pil-image://workspace-assets/ghost.png"], title="b"),
    }
    async with moshi_harness(tmp_path, chapters=chapters) as h:
        await h.run('<moshi:switch_state name="narrating"/>')
        await h.run('<moshi:load_course name="show"/>')
        assert "【当前章资源】" not in await h.context_text()
        res1 = await h.result('<moshi:next_chapter/>')
        assert "第1章「a」" in res1
        assert "【当前章资源】" in res1
        assert "无眼的我.png" in res1
        assert "ghost.png" not in res1  # 只注入第1章资源
        ctx1 = await h.context_text()
        assert "【当前章资源】" in ctx1
        assert "无眼的我.png" in ctx1
        assert "ghost.png" not in ctx1
        res2 = await h.result('<moshi:next_chapter/>')
        assert "第2章「b」" in res2
        assert "【当前章资源】" in res2
        assert "ghost.png" in res2  # 随章切换 → 资源换成第2章
        assert "无眼的我.png" not in res2


@pytest.mark.asyncio
async def test_current_chapter_marker_in_context(tmp_path):
    # 【当前章】定位标记：load 不定位章 → 显示「未定位」；next_chapter 进第1章 →
    # 定位到「第1章」且大纲行带 ◀ 当前章；再 next 进第2章 → 标记随章移动。
    chapters = {
        "01-a.md": _ch_res([]),
        "02-b.md": _ch_res([], title="b"),
    }
    async with moshi_harness(tmp_path, chapters=chapters) as h:
        await h.run('<moshi:switch_state name="narrating"/>')
        await h.run('<moshi:load_course name="show"/>')
        ctx0 = await h.context_text()
        assert "【当前章】未定位" in ctx0
        assert " ◀ 当前章" not in ctx0
        await h.run('<moshi:next_chapter/>')
        ctx1 = await h.context_text()
        assert "【当前章】第1章「a」——已装入：正文已返回上下文" in ctx1
        assert "01-a.md ◀ 当前章" in ctx1
        assert "02-b.md ◀ 当前章" not in ctx1
        await h.run('<moshi:next_chapter/>')
        ctx2 = await h.context_text()
        assert "【当前章】第2章「b」——已装入：正文已返回上下文" in ctx2
        assert "02-b.md ◀ 当前章" in ctx2
        assert "01-a.md ◀ 当前章" not in ctx2


@pytest.mark.asyncio
async def test_no_resources_chapter_injects_nothing(tmp_path):
    # 无 resources 声明的章节 → next_chapter 返回正文但不注入【当前章资源】块
    async with moshi_harness(tmp_path, multi_chapter=True) as h:
        await h.run('<moshi:switch_state name="narrating"/>')
        await h.run('<moshi:load_course name="show"/>')
        res = await h.result('<moshi:next_chapter/>')
        assert "第1章「01-a」" in res
        assert "第一章正文" in res
        assert "【当前章资源】" not in res
        assert "【当前章资源】" not in await h.context_text()


@pytest.mark.asyncio
async def test_resource_block_marks_unregistered(tmp_path):
    # 伪注册表缺 locator → ⚠️ 未注册 标注且 next_chapter 成功（警告不阻断）
    registry = _FakeRegistry({"pil-image://workspace-assets/无眼的我.png": "无眼的我"})
    chapters = {
        "01-a.md": _ch_res(
            ["pil-image://workspace-assets/无眼的我.png", "pil-image://workspace-assets/ghost.png"]
        ),
    }
    async with moshi_harness(
        tmp_path, chapters=chapters, resource_registry=registry
    ) as h:
        await h.run('<moshi:switch_state name="narrating"/>')
        await h.run('<moshi:load_course name="show"/>')
        res = await h.result('<moshi:next_chapter/>')
        assert "第1章「a」" in res
        assert "⚠️ 未注册 pil-image://workspace-assets/ghost.png" in res
        assert "pil-image://workspace-assets/无眼的我.png — 无眼的我" in res


@pytest.mark.asyncio
async def test_no_registry_does_not_crash(tmp_path):
    # 不传 registry（默认 harness）→ 带 resources 章节照常注入 locator 列表，不崩、不校验
    async with moshi_harness(
        tmp_path, chapters={"01-a.md": _ch_res(["pil-image://workspace-assets/无眼的我.png"])}
    ) as h:
        await h.run('<moshi:switch_state name="narrating"/>')
        await h.run('<moshi:load_course name="show"/>')
        res = await h.result('<moshi:next_chapter/>')
        assert "第1章「a」" in res
        assert "【当前章资源】" in res
        assert "未注册" not in res


@pytest.mark.asyncio
async def test_empty_resource_item_does_not_inject_none(tmp_path):
    # 建章模板的 `- ` 空项解析为 None → 被滤掉：不注入【当前章资源】，更不产出 "None" locator
    ch1 = _CHAPTER_WITH_EMPTY_RESOURCE_ITEM.format(
        title="a", desc="章一", body="第一章正文"
    )
    async with moshi_harness(tmp_path, chapters={"01-a.md": ch1}) as h:
        await h.run('<moshi:switch_state name="narrating"/>')
        await h.run('<moshi:load_course name="show"/>')
        res = await h.result('<moshi:next_chapter/>')
        assert "第1章「a」" in res
        assert "【当前章资源】" not in res  # 空项被滤掉 → 无资源块（也就无 "None" locator 行）
        assert "【当前章资源】" not in await h.context_text()


# ── 知识层文本指针：相对路径 → 外部知识文件 ────────────────────────────────
#
# 知识层两种接入之一：文本指针（另一是直接维护在章节 md 里）。章节正文只放
# 相对本 course 目录的相对路径（`knowledges/xxx.md`），内容在外部知识文件——
# AI 进章后按该路径用 file_editor 读取（绝对路径 = course 目录 + 相对路径）。

_POINTER_CHAPTER = """---
title: 无眼到有眼
description: 开场共在
---
# 无眼到有眼

## 知识

知识正文在 `knowledges/无眼到有眼.md`（相对本 course 目录）。进章时读取该文件，以文件内容为本章知识实质。

## 呈现

## 节点1 · 开场

第一章正文
"""

_KNOWLEDGE = "进化三形态：无眼 → 窗中之眼 → 新眼睛。我们在做的事：造一双活的眼睛。"


@pytest.mark.asyncio
async def test_knowledge_pointer_resolves_external_file(tmp_path):
    # 知识层文本指针链路：next_chapter 返回的正文只带相对路径指针——知识内容不内联在章节里；
    # 指针相对本章所在目录（= course 目录）解析到外部文件，文件存在且内容可取（AI file_editor 可读到）。
    async with moshi_harness(tmp_path, chapters={"01-无眼到有眼.md": _POINTER_CHAPTER}) as h:
        cdir = tmp_path / "moshi_courses" / "show"
        (cdir / "knowledges").mkdir(parents=True)
        (cdir / "knowledges" / "无眼到有眼.md").write_text(_KNOWLEDGE, encoding="utf-8")
        await h.run('<moshi:switch_state name="narrating"/>')
        await h.run('<moshi:load_course name="show"/>')
        res = await h.result('<moshi:next_chapter/>')
        # 1) 正文随 observe 返回，且只带相对路径指针——知识内容不进章节、不内联
        assert "第1章「无眼到有眼」" in res
        assert "knowledges/无眼到有眼.md" in res
        assert "进化三形态" not in res
        # 2) 指针解析：相对本章所在目录（course 目录）→ 外部文件存在、可读、内容即知识
        target = cdir / "knowledges" / "无眼到有眼.md"
        assert target.exists()
        assert "进化三形态" in target.read_text(encoding="utf-8")
        assert "造一双活的眼睛" in target.read_text(encoding="utf-8")
