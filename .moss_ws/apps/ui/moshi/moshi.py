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

    async def _refresh_course(self) -> None:
        self._course_storage.scan()
        infos = await self._course_storage.list_infos()
        self.current_course = next(
            (i for i in infos if i.course.name == self.current_course.course.name), None
        )
        self._refresh_glyph()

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
        """当前 course 的轻量索引：course 名 + 各章大纲（title+description）+ 各章绝对路径。

        channel 级共享（所有状态可见）。正文不进上下文——元数据/章节全文按需 view。
        K8：course 由 _fresh_course() 每轮磁盘重读，外部编辑后此处即时反映。
        绝对路径直接喂 file_editor 的 path 参数（相对路径会报错）。
        """
        course_dir = self._course_storage.course_dir(course.course.name)
        lines = [f"【当前 course】{course.course.name}"]
        lines.append(
            f"  元数据 → {course_dir / COURSE_META_FILENAME}（大纲/素材索引/角色音色/表演提示）"
        )
        if course.chapters:
            lines.append("【章节大纲】")
            for pos, ch in enumerate(course.chapters, start=1):
                path = course_dir / f"{ch.id}.md"
                glyph = self._status_glyph(ch.status)
                desc = f" — {ch.description}" if ch.description else ""
                lines.append(f"  {glyph} 第{pos}章「{ch.title}」{desc} → {path}")
        else:
            lines.append("  （course 暂无章节）")
        return "\n".join(lines)

    async def _course_resource_block(self, resources: list[str]) -> str:
        """构造【当前 course 资源】块（resources 取自 COURSE.md frontmatter，纯 locator 声明）。

        registry 注入时逐条 get 校验，未注册 → ` ⚠️ 未注册`（警告不阻断）。
        resources 为空 → 返回 ""（调用方静默跳过，不注入——未迁移 course 不受影响）。
        """
        if not resources:
            return ""
        lines = ["【当前 course 资源】"]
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
                lines.append(f"  {name}（{len(info.chapters)}章, {info.course.total_duration}）{marker}{desc}")
            courses_str = "\n".join(lines)
        else:
            courses_str = "（无可用 course）"
        content = f"【可加载 course】\n{courses_str}"
        if course := self._fresh_course():
            content += "\n\n" + await self._course_overview(course)
            resource_block = await self._course_resource_block(course.course.resources)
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
        await self._refresh_course()  # 切 course：从磁盘重读，反映外部章节变更
        if self.current_course is None:
            return Observe.new(f"course「{name}」已不存在（可能已被删除）。")
        course = self.current_course
        meta_path = self._course_storage.course_dir(course.course.name) / COURSE_META_FILENAME
        body = meta_path.read_text(encoding="utf-8")
        observe = (
            f"已打开 course「{course.course.name}」\n"
            f"共{len(course.chapters)}章，通过读取章节地址对应的文件获取章节内容\n"
            f"【COURSE.md 正文】\n{body}"
        )
        resource_block = await self._course_resource_block(course.course.resources)
        if resource_block:
            observe += "\n\n" + resource_block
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

    async def _default_startup(self) -> None:
        if self.current_course:
            self.current_course = None
            self._refresh_glyph()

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
