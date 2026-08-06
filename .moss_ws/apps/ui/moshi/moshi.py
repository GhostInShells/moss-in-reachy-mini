"""moshi 导演 channel：五状态机 + 课程剧情两轴。"""

import logging

from ghoshell_moss.core.py_channel import PyChannel
from ghoshell_moss.core.blueprint.states_channel import new_channel_state
from ghoshell_moss.core.concepts.channel import Channel
from ghoshell_moss.core.concepts.command import CommandTaskResult, Observe, PyCommand
from ghoshell_moss.contracts import Storage
from ghoshell_moss.message import Message

from framework.resources.course import (
    COURSE_META_FILENAME,
    ChapterMeta,
    CourseResourceInfo,
    CourseResourceStorage,
)
from src.browse_channel import build_browse_channel

STATE_GLYPHS = {
    "authoring": "创作",
    "narrating": "AI 讲",
    "following": "跟随讲",
}


class Moshi:
    """moshi 导演 channel 构建器。

    与 matrix 生命周期解耦：course_storage/state_storage/window 由外部注入，
    as_channel() 返回 channel——便于真链路测试（storage 指 tmp 目录、
    window 用 fake），无需拉起整个 GUI + Matrix。
    """

    def __init__(
        self,
        course_storage: CourseResourceStorage,
        state_storage: Storage,
        window,
        config_storage: Storage,
        logger: logging.Logger | None = None,
    ):
        self._course_storage = course_storage
        self._state_storage = state_storage
        self._window = window
        self._config_storage = config_storage
        self._log = logger or logging.getLogger("moshi")

        self.current_course: CourseResourceInfo | None = None
        self.current_chapter: ChapterMeta | None = None
        self.available_courses: list[CourseResourceInfo] = []
        self.active_glyph: str = ""

    # ── 生命周期 ────────────────────────────────────────────────────────────

    async def start(self) -> None:
        self._course_storage.scan()
        self.available_courses = list(await self._course_storage.list_infos())

    # ── 构建入口 ────────────────────────────────────────────────────────────

    async def as_channel(self) -> Channel:
        channel = PyChannel(
            name="moshi",
            description=(
                "moshi 导演 app——「魔师」（会魔法的老师）是它的中文别名，人类称「魔师」即指它。"
                "课堂状态机 + 课程剧情两轴。"
                "行为纪律由当前状态注入（moshi_state），口令与出口见其中的出口表。"
            ),
        )

        channel.build.instruction(self._load_instruction)

        default_state = new_channel_state("default", "硬地面态：绝不挂课，正常对话、共在，等口令")
        authoring_state = new_channel_state("authoring", "备课状态，全量原文视图，ai和人类共创（大纲+详文），边改边讲/切态试讲")
        narrating_state = new_channel_state("narrating", "AI按照剧本讲课，按大纲逐行讲＋渲染；含气闸条款")
        following_state = new_channel_state("following", "跟随状态，AI跟随人类，零发声只渲染；含委托应答条款")

        for _state in (default_state, authoring_state, narrating_state, following_state):
            _state.startup(self._glyph_hook(_state.name()))

        # ── context ────────────────────────────────────────────────────────
        channel.build.context_messages(self._context_messages)
        channel.build.context_messages(self._file_map)

        default_state.context_messages(self._default_ctx)
        authoring_state.context_messages(self._authoring_ctx)
        narrating_state.context_messages(self._narrating_ctx)
        following_state.context_messages(self._following_ctx)

        # ── 命令 ───────────────────────────────────────────────────────────
        channel.build.command()(self.load_course)

        authoring_state.command()(self.create_course)
        authoring_state.command()(self.create_chapter)
        authoring_state.command()(self.next_chapter)
        authoring_state.command()(self.jump_chapter)

        default_state.startup(self._default_startup)
        default_state.command()(self.create_course)

        narrating_state.command()(self.next_chapter)
        narrating_state.command()(self.jump_chapter)

        following_state.command()(self.next_chapter)
        following_state.command()(self.jump_chapter)

        # ── 注册状态 ───────────────────────────────────────────────────────
        channel.with_state(default_state, is_default=True)
        channel.with_state(authoring_state)
        channel.with_state(narrating_state)
        channel.with_state(following_state)

        channel.import_channels(build_browse_channel(self._window))

        # ── switch_state 补丁 ──────────────────────────────────────────────
        self._patch_switch_state(channel)

        return channel

    # ── helpers ────────────────────────────────────────────────────────────

    def _load_instruction(self) -> str:
        try:
            if self._config_storage.exists("instruction.md"):
                return self._config_storage.get("instruction.md").decode("utf-8")
        except Exception:
            self._log.exception("读取 instruction.md 失败")
        return ""

    def _read_state(self, name: str) -> str:
        try:
            if not self._state_storage.exists(f"{name}.md"):
                return ""
            return self._state_storage.get(f"{name}.md").decode("utf-8")
        except Exception:
            self._log.exception("读取状态纪律 %s.md 失败", name)
            return ""

    def _course_name(self) -> str:
        return self.current_course.course.name if self.current_course else ""

    def _chapter_pos(self, chap: ChapterMeta) -> int:
        chapters = self.current_course.chapters if self.current_course else []
        for idx, ch in enumerate(chapters, start=1):
            if ch.id == chap.id:
                return idx
        return 0

    def _refresh_glyph(self) -> None:
        self._window.set_state_glyph(
            STATE_GLYPHS.get(self.active_glyph, ""),
            self.current_course.course.name if self.current_course else "",
        )

    def _glyph_hook(self, state_name: str):
        async def _on_enter() -> None:
            self.active_glyph = state_name
            self._refresh_glyph()
        return _on_enter

    async def _refresh_course(self) -> None:
        self._course_storage.scan()
        infos = await self._course_storage.list_infos()
        self.current_course = next(
            (i for i in infos if i.course.name == self.current_course.course.name), None
        )
        if self.current_chapter and self.current_course:
            self.current_chapter = self.current_course.get_chapter(self.current_chapter.id)
        self._refresh_glyph()

    def _state_discipline(self, name: str) -> Message:
        return Message.new("moshi_state", name=name).with_content(
            self._read_state(name)
        )

    def _fresh_course(self) -> CourseResourceInfo | None:
        """K8：每轮从磁盘重读当前课程，保证 file_editor 外部编辑后 context 是最新投影。

        课程目录不存在/解析失败时回退缓存（保持连续性，不让 context 凭空消失）。
        """
        if not self.current_course:
            return None
        return self._course_storage.read_course(self.current_course.course.name) or self.current_course

    async def _overview(self) -> Message:
        course = self._fresh_course()
        if not course:
            return Message.new("moshi_overview").with_content("（未加载课程）")
        overview = f"【当前剧本】{course.course.name}\n"
        if len(course.chapters) > 1:
            chapters_summary = "\n".join(
                f"  {pos}. {ch.title}" for pos, ch in enumerate(course.chapters, start=1)
            )
            overview += f"【章节索引】\n{chapters_summary}\n"
        overview += f"\n{course.course.body}"
        return Message.new("moshi_overview").with_content(overview)

    async def _detail(self) -> Message | None:
        if not self.current_chapter:
            return None
        course = self._fresh_course()
        if not course:
            return None
        chap = course.get_chapter(self.current_chapter.id) or self.current_chapter
        body = chap.body
        if len(course.chapters) == 1:
            detail = body.strip()
        else:
            pos = next((i for i, c in enumerate(course.chapters, start=1) if c.id == chap.id), 0)
            detail = f"第{pos}章「{chap.title}」\n\n{body.strip()}"
        return Message.new("moshi_chapter").with_content(detail)

    async def _chapters_index(self) -> Message | None:
        course = self._fresh_course()
        if not course or len(course.chapters) <= 1:
            return None
        lines = []
        for pos, ch in enumerate(course.chapters, start=1):
            glyph = self._status_glyph(ch.status)
            desc = ch.description or ""
            if desc:
                lines.append(f"  {glyph} 第{pos}章「{ch.title}」 — {desc}")
            else:
                lines.append(f"  {glyph} 第{pos}章「{ch.title}」")
        return Message.new("moshi_chapters_index").with_content(
            "【全部章节】\n" + "\n".join(lines)
        )

    @staticmethod
    def _status_glyph(status: str) -> str:
        if status == "completed":
            return "✓"
        if status == "draft":
            return "◇"
        return "✎"

    def _read_course_meta(self, name: str) -> str:
        # COURSE.md 原文（frontmatter + body）——随 load_course/create_course 的 observe 进 history。
        # 物理路径与文件清单给 file_editor:view 的一致（不走 storage 的 _meta 虚拟编码）。
        path = self._course_storage.course_dir(name) / COURSE_META_FILENAME
        try:
            return path.read_text(encoding="utf-8")
        except OSError:
            return ""

    async def _file_map(self) -> list[Message]:
        # channel 级共享：所有状态都能看到当前课程的路径清单（正文按需 view，不 pin）。
        # 绝对路径喂 file_editor 的 path 参数（相对路径直接报错）；K8 每轮磁盘重读。
        course = self._fresh_course()
        if not course:
            return []
        course_dir = self._course_storage.course_dir(course.course.name)
        lines = [f"  {course_dir / COURSE_META_FILENAME}  ← 课程元数据（大纲/素材索引/角色音色/表演提示）"]
        for pos, ch in enumerate(course.chapters, start=1):
            path = course_dir / f"{ch.id}.md"
            lines.append(f"  {path}  ← 第{pos}章「{ch.title}」")
        header = "【课程文件】(正文可按需用 file_editor:view 读取，path 参数用绝对路径)\n"
        return [Message.new("moshi_file_map").with_content(header + "\n".join(lines))]

    async def _lecture_ctx(self, state_name: str) -> list[Message]:
        # 课程数据不常驻 context：load_course 的 observe 已把 COURSE.md 放进 history，
        # 丢失后可用 file_editor:view 重拉；章节正文按需 view。这里只留纪律。
        return [self._state_discipline(state_name)]

    # ── context ────────────────────────────────────────────────────────────

    async def _context_messages(self) -> list[Message]:
        # 每次实时从 storage 拉（纯内存，零 I/O），确保 UI 导入后模型也能发现新课
        self.available_courses = list(await self._course_storage.list_infos())
        if self.current_course:
            course_line = f"【当前课程】{self._course_name()}（{len(self.current_course.chapters)}章）"
        else:
            course_line = "【当前课程】无"
        if self.available_courses:
            lines = []
            for info in self.available_courses:
                name = info.course.name
                marker = " ◀ 当前" if (self.current_course and name == self._course_name()) else ""
                desc = f" — {info.course.description}" if info.course.description else ""
                lines.append(f"  {name}（{len(info.chapters)}章, {info.course.total_duration}）{marker}{desc}")
            courses_str = "\n".join(lines)
        else:
            courses_str = "（无可用剧本）"
        return [
            Message.new("moshi_courses").with_content(
                f"{course_line}\n\n【可加载剧本】\n{courses_str}"
            )
        ]

    async def _default_ctx(self) -> list[Message]:
        return [self._state_discipline("default")]

    async def _authoring_ctx(self) -> list[Message]:
        msgs = [self._state_discipline("authoring")]
        if self.current_course:
            msgs.append(await self._overview())
            if (idx := await self._chapters_index()) is not None:
                msgs.append(idx)
            if (d := await self._detail()) is not None:
                msgs.append(d)
        else:
            msgs.append(Message.new("moshi_warning").with_content(
                "⚠️ 当前未加载课程。你对这门课一无所知——不要根据课程名凭训练数据"
                "编造大纲、详文、素材。人指明了课程就 load_course(name)，"
                "人没指明就先问要备哪门课。"
            ))
        return msgs

    async def _narrating_ctx(self) -> list[Message]:
        return await self._lecture_ctx("narrating")

    async def _following_ctx(self) -> list[Message]:
        return await self._lecture_ctx("following")

    # ── 命令 ───────────────────────────────────────────────────────────────

    async def load_course(self, name: str) -> Observe:
        """
        加载指定课程到剧情槽。只在用户明确说出课程名时调用。
        不推断、不自动选——即使课程列表只有一门课，用户没指名就不调。

        课程数据（COURSE.md 全文）随 observe 进 history，不常驻 context：
        被压缩丢失后用 file_editor:view 重拉；章节正文按需 view。

        :param name: 可用课程列表中的课程名。
        """
        match = next((i for i in self.available_courses if i.course.name == name), None)
        if match is None:
            opts = ", ".join(i.course.name for i in self.available_courses)
            return Observe.new(f"未知课程 '{name}'。可用：{opts}")
        self.current_course = match
        self.current_chapter = self.current_course.chapters[0] if self.current_course.chapters else None
        await self._refresh_course()  # 切课：从磁盘重读，反映外部章节变更
        if self.current_course is None:
            return Observe.new(f"课程「{name}」已不存在（可能已被删除）。")
        if self.current_chapter:
            chap_hint = (
                f"当前章：第{self._chapter_pos(self.current_chapter)}章「{self.current_chapter.title}」。"
                "章节正文按需用 file_editor:view 读取（path 见【课程文件】）。"
            )
        else:
            chap_hint = "课程无章节。"
        meta_content = self._read_course_meta(name)
        return Observe.new(
            f"已加载「{self.current_course.course.name}」。{chap_hint}\n\n"
            f"【COURSE.md 全文】\n{meta_content}"
        )

    async def create_course(self, name: str, description: str = "") -> Observe:
        """
        新建课程（脚手架建课：目录 + COURSE.md），落盘即自动加载。
        建课不自动创建章节——进备课态后用 create_chapter 新建章节，再经 file_editor 命令编辑正文。

        :param name: 课程名（磁盘目录名）。
        :param description: 可选的课程简介。
        """
        self._course_storage.create_course(name, description)
        self.available_courses = list(await self._course_storage.list_infos())
        self.current_course = next((i for i in self.available_courses if i.course.name == name), None)
        if not self.current_course:
            return Observe.new(f"课程「{name}」建课落盘成功，但扫描索引失败，请检查 COURSE.md。")
        self.current_chapter = self.current_course.chapters[0] if self.current_course.chapters else None
        self._refresh_glyph()
        meta_content = self._read_course_meta(name)
        return Observe.new(
            f"已建课「{name}」并加载（{len(self.current_course.chapters)}章）。"
            f"\n\n【COURSE.md 全文】\n{meta_content}"
        )

    async def create_chapter(self, name: str, description: str) -> Observe:
        """在当前课程下新建章节文件（order 自增，文件名自动编号）。

        :param name: 章节语义名（如 "detail"），不用带序号或 .md 扩展名。
        """
        if not self.current_course:
            return Observe.new("尚未加载课程。请先 load_course。")
        self._course_storage.create_chapter(self.current_course.course.name, name, description)
        self.available_courses = list(await self._course_storage.list_infos())
        self.current_course = next(
            (i for i in self.available_courses if i.course.name == self.current_course.course.name), None
        )
        if not self.current_course:
            return Observe.new("课程扫描失败：创建章节后未能在索引中找到课程。")
        if self.current_chapter:
            self.current_chapter = self.current_course.get_chapter(self.current_chapter.id)
        self._refresh_glyph()
        return Observe.new(f"已创建章节 '{name}'。")

    async def _default_startup(self) -> None:
        if self.current_course:
            self.current_course = None
            self.current_chapter = None
            self._refresh_glyph()

    async def next_chapter(self) -> Observe:
        """推进到下一章。"""
        if not self.current_course:
            return Observe.new("尚未加载课程。请先 load_course。")
        await self._refresh_course()  # 切章：从磁盘重读，反映外部章节变更
        if not self.current_course:
            return Observe.new("课程已不存在（可能已被删除）。")
        chapters = self.current_course.chapters
        if not chapters:
            return Observe.new("课程无章节。")
        if not self.current_chapter:
            self.current_chapter = chapters[0]
        else:
            idx = next((i for i, ch in enumerate(chapters) if ch.id == self.current_chapter.id), -1)
            if idx == -1 or idx + 1 >= len(chapters):
                return Observe.new("已是最后一章。自然结束，不要再推进。")
            self.current_chapter = chapters[idx + 1]
        return Observe.new(f"已进入第{self._chapter_pos(self.current_chapter)}章「{self.current_chapter.title}」。")

    async def jump_chapter(self, id: str) -> Observe:
        """跳转到指定章节。

        :param id: 章节标识符。
        """
        if not self.current_course:
            return Observe.new("尚未加载课程。请先 load_course。")
        await self._refresh_course()  # 切章：从磁盘重读，反映外部章节变更
        if not self.current_course:
            return Observe.new("课程已不存在（可能已被删除）。")
        chap = self.current_course.get_chapter(id)
        if chap is None:
            opts = ", ".join(ch.id for ch in self.current_course.chapters)
            return Observe.new(f"未知章节 '{id}'。可用：{opts}")
        self.current_chapter = chap
        return Observe.new(f"已跳转到第{self._chapter_pos(chap)}章「{chap.title}」。")

    # ── switch_state 补丁 ──────────────────────────────────────────────────

    @staticmethod
    def _patch_switch_state(channel: Channel) -> None:
        _orig_materialize = channel.materialize

        def _patched_materialize(container):
            runtime = _orig_materialize(container)
            _orig_switch = runtime.switch_state

            async def switch_state(name: str) -> str | CommandTaskResult:
                if name == runtime._current_state_name:
                    return CommandTaskResult(
                        result=f"当前已是「{name}」状态，无需切换。",
                        observe=False,
                    )
                result = await _orig_switch(name)
                if not isinstance(result, str):
                    return result
                return CommandTaskResult(
                    result=result
                    + "\n\n[切态回调——状态已切换。]",
                    observe=True,
                )

            runtime._switch_state_command = PyCommand(
                switch_state,
                available=lambda: len(runtime._dynamic_states) > 0,
                always_observe=False,
            )
            return runtime

        channel.materialize = _patched_materialize
