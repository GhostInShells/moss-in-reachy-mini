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
        # D7：next_chapter/jump_chapter 已删除，任何状态都不并入
        assert "next_chapter" not in cmds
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


# ── 两轴正交：切态不丢 course 槽 ─────────────────────────────────────────────

@pytest.mark.asyncio
async def test_course_stays_loaded_across_state_switch(tmp_path):
    async with moshi_harness(tmp_path) as h:
        # authoring 态加载 → 切 narrating，course（current_course）仍在——channel 级文件清单随之可见；
        # 无「当前章」影状态，章节正文一律按需 view，不随切态注入。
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


# ── channel 级共享文件清单（绝对路径）──────────────────────────────────────


@pytest.mark.asyncio
async def test_course_overview_absolute_paths(tmp_path):
    # K3/K6：COURSE.md 与章节都以绝对路径列入 course 索引，喂 file_editor 命令的 path 参数
    # （file_editor 拒相对路径）。channel 级共享，所有状态可见。
    # D8：无 file_editor 读取指引——只暴露路径，模型自会 view。
    async with moshi_harness(tmp_path) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        await h.run('<moshi:load_course name="show"/>')
        ctx = await h.context_text()
        assert "file_editor" not in ctx  # D8：不写读取指引
        # COURSE.md 与章节都以绝对路径出现
        assert str(tmp_path / "moshi_courses" / "show" / "COURSE.md") in ctx
        assert str(tmp_path / "moshi_courses" / "show" / "01-all.md") in ctx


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


# ── course 资源注入（course-resources-injection）────────────────────────────
#
# resources 声明挂在 COURSE.md frontmatter，随 _fresh_course()/read_course() 每轮
# 磁盘重读自动流转（CourseMeta.resources）。moshi 校验（registry.get）后注入
# 【当前 course 资源】块到 load_course observe 与 channel 级 context。

_META_WITH_RESOURCES = """---
description: {desc}
resources:
  - pil-image://workspace-assets/无眼的我.png
  - pil-image://workspace-assets/ghost.png
---

## 大纲

一行大纲
"""

# 建课模板形态：`- ` 空项（解析为 None）——须滤掉，不得产出 "None" locator
_META_WITH_EMPTY_RESOURCE_ITEM = """---
description: {desc}
resources:
  -  # course 资源依赖声明：暂无则留空
---

## 大纲

一行大纲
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


@pytest.mark.asyncio
async def test_load_course_observe_includes_resource_block(tmp_path):
    # 带 resources 声明的 course → load_course observe 在 COURSE.md 正文后追加【当前 course 资源】
    async with moshi_harness(
        tmp_path, meta_body=_META_WITH_RESOURCES.format(desc="资源课")
    ) as h:
        res = await h.result('<moshi:load_course name="show"/>')
        assert "已打开 course「show」" in res
        assert "【当前 course 资源】" in res
        assert "pil-image://workspace-assets/无眼的我.png" in res
        assert "pil-image://workspace-assets/ghost.png" in res


@pytest.mark.asyncio
async def test_context_includes_resource_block_all_states(tmp_path):
    # channel 级 context：load_course 后任何状态都可见资源块；卸载（回 default）自然消失
    async with moshi_harness(
        tmp_path, meta_body=_META_WITH_RESOURCES.format(desc="资源课")
    ) as h:
        await h.run('<moshi:switch_state name="authoring"/>')
        await h.run('<moshi:load_course name="show"/>')
        ctx = await h.context_text()
        assert "【当前 course 资源】" in ctx
        assert "pil-image://workspace-assets/无眼的我.png" in ctx
        # 卸载：回 default 自动卸课 → 资源块随之消失
        await h.run('<moshi:switch_state name="default"/>')
        assert "【当前 course 资源】" not in await h.context_text()


@pytest.mark.asyncio
async def test_no_resources_course_injects_nothing(tmp_path):
    # 未迁移 course（无 resources 声明）→ observe 与 context 均静默不注入
    async with moshi_harness(tmp_path) as h:
        res = await h.result('<moshi:load_course name="show"/>')
        assert "【当前 course 资源】" not in res
        assert "【COURSE.md 正文】" in res  # load_course 照常
        assert "【当前 course 资源】" not in await h.context_text()


@pytest.mark.asyncio
async def test_resource_block_marks_unregistered(tmp_path):
    # 伪注册表缺 locator → ⚠️ 未注册 标注且 load_course 成功（警告不阻断）
    registry = _FakeRegistry({"pil-image://workspace-assets/无眼的我.png": "无眼的我"})
    async with moshi_harness(
        tmp_path,
        meta_body=_META_WITH_RESOURCES.format(desc="资源课"),
        resource_registry=registry,
    ) as h:
        res = await h.result('<moshi:load_course name="show"/>')
        assert "已打开 course「show」" in res  # load_course 不阻断
        assert "⚠️ 未注册 pil-image://workspace-assets/ghost.png" in res
        assert "pil-image://workspace-assets/无眼的我.png — 无眼的我" in res


@pytest.mark.asyncio
async def test_no_registry_does_not_crash(tmp_path):
    # 不传 registry（默认 harness）→ 带 resources course 照常注入 locator 列表，不崩、不校验
    async with moshi_harness(
        tmp_path, meta_body=_META_WITH_RESOURCES.format(desc="资源课")
    ) as h:
        res = await h.result('<moshi:load_course name="show"/>')
        assert "已打开 course「show」" in res
        assert "【当前 course 资源】" in res
        assert "未注册" not in res


@pytest.mark.asyncio
async def test_empty_resource_item_does_not_inject_none(tmp_path):
    # 建课模板的 `- ` 空项解析为 None → 被滤掉：不注入【当前 course 资源】，更不产出 "None" locator
    async with moshi_harness(
        tmp_path, meta_body=_META_WITH_EMPTY_RESOURCE_ITEM.format(desc="空资源课")
    ) as h:
        res = await h.result('<moshi:load_course name="show"/>')
        assert "已打开 course「show」" in res  # load_course 照常
        assert "【当前 course 资源】" not in res  # 空项被滤掉 → 无资源块（也就无 "None" locator）
        assert "【当前 course 资源】" not in await h.context_text()
