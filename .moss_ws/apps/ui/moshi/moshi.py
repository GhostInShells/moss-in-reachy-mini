"""moshi 导演 channel：四状态机 + course 两轴。"""

import logging

from ghoshell_moss.core.py_channel import PyChannel
from ghoshell_moss.core.blueprint.states_channel import new_channel_state
from ghoshell_moss.core.concepts.channel import Channel
from ghoshell_moss.core.concepts.command import CommandTaskResult, Observe, PyCommand
from ghoshell_moss.contracts import Storage
from ghoshell_moss.contracts.resource import ResourceRegistry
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
        resource_registry: ResourceRegistry | None = None,
    ):
        self._course_storage = course_storage
        self._state_storage = state_storage
        self._window = window
        self._config_storage = config_storage
        self._resource_registry = resource_registry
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
                "course 状态机 + course 两轴。"
                "行为纪律由当前状态注入（moshi_state），口令与出口见其中的出口表。"
            ),
        )

        channel.build.instruction(self._load_instruction)

        default_state = new_channel_state("default", "硬地面态：绝不挂 course，正常对话、共在，等口令")
        authoring_state = new_channel_state("authoring", "创作状态，全量原文视图，ai和人类共创（大纲+详文），边改边讲/切态试讲")
        narrating_state = new_channel_state("narrating", "AI 按 course 大纲逐行讲＋渲染；含气闸条款")
        following_state = new_channel_state("following", "跟随状态，AI跟随人类，零发声只渲染；含委托应答条款")

        for _state in (default_state, authoring_state, narrating_state, following_state):
            _state.startup(self._glyph_hook(_state.name()))

        # ── context ────────────────────────────────────────────────────────
        # channel 级共享：可加载 course 清单 + 当前 course 索引（_course_overview）同一 provider。
        channel.build.context_messages(self._context_messages)

        default_state.context_messages(self._default_ctx)
        authoring_state.context_messages(self._authoring_ctx)
        narrating_state.context_messages(self._narrating_ctx)
        following_state.context_messages(self._following_ctx)

        # ── 命令 ───────────────────────────────────────────────────────────
        channel.build.command()(self.load_course)

        # 设置lambda可以让命令进dynamic区块
        authoring_state.command(available=lambda :True)(self.create_course)
        authoring_state.command(available=lambda :True)(self.create_chapter)

        # next_chapter/jump_chapter 只活在三态（default 无）：显式进入某章并返回该章正文全文，
        # 同时把 current_chapter 指向该章，驱动【当前章资源】随章注入。
        for _state in (authoring_state, narrating_state, following_state):
            _state.command(available=lambda: self.current_course is not None)(self.next_chapter)
            _state.command(available=lambda: self.current_course is not None)(self.jump_chapter)

        default_state.startup(self._default_startup)
        default_state.command(available=lambda :True)(self.create_course)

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

    def _chapter_pos(self, chap: ChapterMeta) -> int:
        chapters = self.current_course.chapters if self.current_course else []
        for idx, ch in enumerate(chapters, start=1):
            if ch.id == chap.id:
                return idx
        return 0

    async def _refresh_course(self) -> None:
        self._course_storage.scan()
        infos = await self._course_storage.list_infos()
        self.current_course = next(
            (i for i in infos if i.course.name == self.current_course.course.name), None
        )
        if self.current_chapter and self.current_course:
            self.current_chapter = self.current_course.get_chapter(self.current_chapter.id)
        self._refresh_glyph()

    def _current_chapter(self) -> ChapterMeta | None:
        """按 id 从磁盘最新投影解析当前章，失败回退缓存（保持连续性）。

        配合 _fresh_course 的语义：外部 file_editor 编辑后，当前章对象取到的是磁盘最新 body/resources。
        """
        if not self.current_chapter:
            return None
        fresh = self._fresh_course()
        if fresh is None:
            return self.current_chapter
        return fresh.get_chapter(self.current_chapter.id) or self.current_chapter

    def _state_discipline(self, name: str) -> Message:
        return Message.new("moshi_state", name=name).with_content(
            self._read_state(name)
        )

    def _fresh_course(self) -> CourseResourceInfo | None:
        """K8：每轮从磁盘重读当前 course，保证 file_editor 外部编辑后 context 是最新投影。

        course 目录不存在/解析失败时回退缓存（保持连续性，不让 context 凭空消失）。
        """
        if not self.current_course:
            return None
        return self._course_storage.read_course(self.current_course.course.name) or self.current_course

    @staticmethod
    def _status_glyph(status: str) -> str:
        if status == "completed":
            return "✓"
        if status == "draft":
            return "◇"
        return "✎"

    async def _course_overview(self, course: CourseResourceInfo) -> str:
        """当前 course 的轻量索引：course 目录绝对路径（只列一次）+ 当前章定位 + 各章大纲（相对本 course 目录）。

        channel 级共享（所有状态可见）。正文不进上下文——元数据/章节全文按需 view。
        K8：course 由 _fresh_course() 每轮磁盘重读，外部编辑后此处即时反映。
        file_editor 只收绝对路径——模型调用时拼「course 目录绝对路径 + 相对路径」，
        故这里只列 course 目录一次，COURSE.md 与各章文件名用相对路径省 token。
        """
        course_dir = self._course_storage.course_dir(course.course.name)
        cur = None
        if self.current_chapter:
            cur = next((ch for ch in course.chapters if ch.id == self.current_chapter.id), None)
        lines = [f"【当前 course】{course.course.name}"]
        lines.append(f"  course 目录 → {course_dir}")
        lines.append(f"  {COURSE_META_FILENAME}（元数据）· 各章文件名相对本 course 目录")
        if cur:
            pos = next((i for i, ch in enumerate(course.chapters, start=1) if ch.id == cur.id), 0)
            lines.append(
                f"【当前章】第{pos}章「{cur.title}」——已装入：正文已返回上下文"
            )
        else:
            lines.append(
                "【当前章】未定位——课程已装载但尚未进章，讲某一章前先 next_chapter 进入该章"
            )
        if course.chapters:
            lines.append("【章节大纲】")
            for pos, ch in enumerate(course.chapters, start=1):
                glyph = self._status_glyph(ch.status)
                marker = " ◀ 当前章" if (cur and ch.id == cur.id) else ""
                desc = f" — {ch.description}" if ch.description else ""
                lines.append(f"  {glyph} 第{pos}章「{ch.title}」{desc} → {ch.id}.md{marker}")
        else:
            lines.append("  （course 暂无章节）")
        return "\n".join(lines)

    async def _chapter_resource_block(self, resources: list[str]) -> str:
        """构造【当前章资源】块（resources 取自章节 frontmatter，纯 locator 声明）。

        registry 注入时逐条 get 校验，未注册 → ` ⚠️ 未注册`（警告不阻断）。
        resources 为空 → 返回 ""（调用方静默跳过，不注入——无资源章节不受影响）。
        """
        if not resources:
            return ""
        lines = ["【当前章资源】"]
        for loc in resources:
            if self._resource_registry is None:
                lines.append(f"  {loc}")
                continue
            item = await self._resource_registry.get(loc)
            if item is None:
                lines.append(f"  ⚠️ 未注册 {loc}")
            else:
                desc = getattr(item.info, "description", "") or ""
                lines.append(f"  {loc} — {desc}" if desc else f"  {loc}")
        return "\n".join(lines)

    async def _lecture_ctx(self, state_name: str) -> list[Message]:
        return [self._state_discipline(state_name)]

    # ── context ────────────────────────────────────────────────────────────

    async def _context_messages(self) -> list[Message]:
        # 每次实时从 storage 拉（纯内存，零 I/O），确保 UI 导入后模型也能发现新课
        self.available_courses = list(await self._course_storage.list_infos())
        if self.available_courses:
            lines = []
            for info in self.available_courses:
                name = info.course.name
                marker = " ◀ 当前" if (self.current_course and name == self._course_name()) else ""
                desc = f" — {info.course.description}" if info.course.description else ""
                dur = info.course.total_duration
                duration_part = f", {dur}" if dur else ""
                lines.append(f"  {name}（{len(info.chapters)}章{duration_part}）{marker}{desc}")
            courses_str = "\n".join(lines)
        else:
            courses_str = "（无可用 course）"
        content = f"【可加载 course】\n{courses_str}"
        if course := self._fresh_course():
            content += "\n\n" + await self._course_overview(course)
            if chap := self._current_chapter():
                resource_block = await self._chapter_resource_block(chap.resources)
                if resource_block:
                    content += "\n\n" + resource_block
        return [Message.new("moshi_courses").with_content(content)]

    async def _default_ctx(self) -> list[Message]:
        return [self._state_discipline("default")]

    async def _authoring_ctx(self) -> list[Message]:
        msgs = [self._state_discipline("authoring")]
        if not self.current_course:
            msgs.append(Message.new("moshi_warning").with_content(
                "⚠️ 当前未加载 course。你对这个 course 一无所知——不要根据 course 名凭训练数据"
                "编造大纲、详文、素材。人指明了 course 就 load_course(name)，"
                "人没指明就先问要创作哪个 course。"
            ))
        return msgs

    async def _narrating_ctx(self) -> list[Message]:
        return await self._lecture_ctx("narrating")

    async def _following_ctx(self) -> list[Message]:
        return await self._lecture_ctx("following")

    # ── 命令 ───────────────────────────────────────────────────────────────

    async def load_course(self, name: str) -> Observe:
        """
        把 name 设为当前工作 course，返回 course 元数据文件（COURSE.md）的正文全文。

        :param name: course 名。
        """
        match = next((i for i in self.available_courses if i.course.name == name), None)
        if match is None:
            opts = ", ".join(i.course.name for i in self.available_courses)
            return Observe.new(f"未知 course '{name}'。可用：{opts}")
        self.current_course = match
        self.current_chapter = None  # load 是 course 身份披露，不定位章；进章靠 next_chapter/jump_chapter
        await self._refresh_course()  # 切 course：从磁盘重读，反映外部章节变更
        if self.current_course is None:
            return Observe.new(f"course「{name}」已不存在（可能已被删除）。")
        course = self.current_course
        # 正文用解析后的 body：剥离 frontmatter——frontmatter 字段由 moshi 显式披露
        # （description 走可加载列表/定位节；resources 已下放到章节 frontmatter，随 next_chapter 注入）。
        body = course.course.body
        observe = (
            f"已打开 course「{course.course.name}」\n"
            f"共{len(course.chapters)}章，通过读取章节地址对应的文件获取章节内容\n"
            f"【COURSE.md 正文】\n{body}"
        )
        return Observe.new(observe)

    async def create_course(self, name: str, description: str = "") -> Observe:
        """
        新建 course

        :param name: course 名。
        :param description: 可选的 course 简介。
        """
        self._course_storage.create_course(name, description)
        self.available_courses = list(await self._course_storage.list_infos())
        self.current_course = next((i for i in self.available_courses if i.course.name == name), None)
        self.current_chapter = None
        if not self.current_course:
            return Observe.new(f"course「{name}」建 course 落盘成功，但扫描索引失败，请检查 COURSE.md。")
        self._refresh_glyph()
        course_dir = self._course_storage.course_dir(name)
        return Observe.new(
            f"已建 course「{name}」并加载（{len(self.current_course.chapters)}章）。"
            f"course 元数据：{course_dir / COURSE_META_FILENAME}"
        )

    async def create_chapter(self, name: str, description: str) -> Observe:
        """
        新建章节

        :param name: 章节语义名。
        :param description: 章节简介。
        """
        if not self.current_course:
            return Observe.new("尚未打开 course。请先 load_course。")
        self._course_storage.create_chapter(self.current_course.course.name, name, description)
        self.available_courses = list(await self._course_storage.list_infos())
        self.current_course = next(
            (i for i in self.available_courses if i.course.name == self.current_course.course.name), None
        )
        if not self.current_course:
            return Observe.new("course 扫描失败：创建章节后未能在索引中找到 course。")
        self._refresh_glyph()
        chap = self.current_course.chapters[-1]
        path = self._course_storage.course_dir(self.current_course.course.name) / f"{chap.id}.md"
        return Observe.new(
            f"已创建章节「{chap.title}」。章节文件：{path}"
        )

    async def _chapter_observe(self, chap: ChapterMeta) -> Observe:
        """第N章「title」+ 章节正文全文，再附本章资源块（非空时）。"""
        observe = f"第{self._chapter_pos(chap)}章「{chap.title}」\n\n{chap.body}"
        resource_block = await self._chapter_resource_block(chap.resources)
        if resource_block:
            observe += "\n\n" + resource_block
        return Observe.new(observe)

    async def next_chapter(self) -> Observe:
        """
        把当前章推进到下一章（无当前章时进第 1 章），返回新章的正文全文；已在最后一章则不再推进。
        当前章指向随之更新，【当前章资源】随章切换。
        """
        if not self.current_course:
            return Observe.new("尚未加载 course。请先 load_course。")
        await self._refresh_course()  # 切章：从磁盘重读，反映外部章节变更
        if not self.current_course:
            return Observe.new("course 已不存在（可能已被删除）。")
        chapters = self.current_course.chapters
        if not chapters:
            return Observe.new("course 无章节。")
        if not self.current_chapter:
            self.current_chapter = chapters[0]
        else:
            idx = next((i for i, ch in enumerate(chapters) if ch.id == self.current_chapter.id), -1)
            if idx == -1 or idx + 1 >= len(chapters):
                return Observe.new("已是最后一章，不再推进。")
            self.current_chapter = chapters[idx + 1]
        return await self._chapter_observe(self.current_chapter)

    async def jump_chapter(self, id: str) -> Observe:
        """
        跳转到指定章节并返回该章正文全文。

        :param id: 章节标识符（文件名 stem，如 01-无眼到有眼）。
        正文全文直接作为返回值返回，同时把当前章指向该章，驱动【当前章资源】随章切换。
        """
        if not self.current_course:
            return Observe.new("尚未加载 course。请先 load_course。")
        await self._refresh_course()  # 切章：从磁盘重读，反映外部章节变更
        if not self.current_course:
            return Observe.new("course 已不存在（可能已被删除）。")
        chap = self.current_course.get_chapter(id)
        if chap is None:
            opts = ", ".join(ch.id for ch in self.current_course.chapters)
            return Observe.new(f"未知章节 '{id}'。可用：{opts}")
        self.current_chapter = chap
        return await self._chapter_observe(chap)

    async def _default_startup(self) -> None:
        if self.current_course:
            self.current_course = None
            self.current_chapter = None
            self._refresh_glyph()

    # ── switch_state 补丁 ──────────────────────────────────────────────────

    def _patch_switch_state(self, channel: Channel) -> None:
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
                # 无课程时切态没有可续的事——observe=False 不产生回调轮，从根上关掉
                # 「切态回调后自选装载」的机会（回调文本不写课程有无的断言，避免
                # switch+load_course 同回合时交付时过期矛盾）；装了课才 observe=True 供续讲。
                if self.current_course is None:
                    return CommandTaskResult(
                        result=result + "\n\n[切态回调——状态已切换。]",
                        observe=False,
                    )
                return CommandTaskResult(
                    result=result + "\n\n[切态回调——状态已切换。]",
                    observe=True,
                )

            runtime._switch_state_command = PyCommand(
                switch_state,
                available=lambda: len(runtime._dynamic_states) > 0,
                always_observe=False,
            )
            return runtime

        channel.materialize = _patched_materialize
