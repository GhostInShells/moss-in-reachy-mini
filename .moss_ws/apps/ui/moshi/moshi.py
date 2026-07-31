"""moshi 导演 channel：五状态机 + 课程剧情两轴。"""

import logging

from ghoshell_moss.core.py_channel import PyChannel
from ghoshell_moss.core.blueprint.states_channel import new_channel_state
from ghoshell_moss.core.concepts.channel import Channel
from ghoshell_moss.core.concepts.command import CommandTaskResult, Observe, PyCommand
from ghoshell_moss.contracts import Storage
from ghoshell_moss.message import Message

from framework.channels.text_edit import FileEditError, parse_search_replace_block
from framework.file_editor import FileEditor, StaleFileError
from framework.resources.course import (
    COURSE_META_FILENAME,
    ChapterMeta,
    CourseResourceInfo,
    CourseResourceStorage,
    precheck_content,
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
        self._editor_cache: FileEditor | None = None
        self._editor_course_name: str | None = None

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

        default_state.context_messages(self._default_ctx)
        authoring_state.context_messages(self._authoring_ctx)
        narrating_state.context_messages(self._narrating_ctx)
        following_state.context_messages(self._following_ctx)

        # ── 命令 ───────────────────────────────────────────────────────────
        channel.build.command()(self.load_course)

        authoring_state.command()(self.create_course)
        authoring_state.command()(self.create_chapter)
        authoring_state.command()(self.edit_file)
        authoring_state.command()(self.read_file)
        authoring_state.command()(self.extend_file)
        authoring_state.command()(self.write_file)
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

    @property
    def _editor(self) -> FileEditor | None:
        if not self.current_course:
            self._editor_cache = None
            self._editor_course_name = None
            return None
        name = self.current_course.course.name
        if self._editor_course_name != name:
            self._editor_cache = FileEditor(self._course_storage.course_dir(name))
            self._editor_course_name = name
        return self._editor_cache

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

    async def _overview(self) -> Message:
        if not self.current_course:
            return Message.new("moshi_overview").with_content("（未加载课程）")
        overview = f"【当前剧本】{self.current_course.course.name}\n"
        if len(self.current_course.chapters) > 1:
            chapters_summary = "\n".join(
                f"  {self._chapter_pos(ch)}. {ch.title}" for ch in self.current_course.chapters
            )
            overview += f"【章节索引】\n{chapters_summary}\n"
        overview += f"\n{self.current_course.course.body}"
        return Message.new("moshi_overview").with_content(overview)

    async def _detail(self) -> Message | None:
        if not self.current_chapter:
            return None
        chap = self.current_chapter
        body = chap.body
        if len(self.current_course.chapters) == 1:
            detail = body.strip()
        else:
            detail = f"第{self._chapter_pos(chap)}章「{chap.title}」\n\n{body.strip()}"
        return Message.new("moshi_chapter").with_content(detail)

    async def _chapters_index(self) -> Message | None:
        if not self.current_course or len(self.current_course.chapters) <= 1:
            return None
        lines = []
        for ch in self.current_course.chapters:
            pos = self._chapter_pos(ch)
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

    def _editable_manifest(self) -> Message:
        lines = [f"  {COURSE_META_FILENAME}  ← 课程元数据（大纲/素材索引/角色音色/表演提示）"]
        for ch in self.current_course.chapters:
            fname = f"{ch.id}.md"
            lines.append(f"  {fname}  ← 第{self._chapter_pos(ch)}章「{ch.title}」")
        return Message.new("moshi_editable").with_content(
            "【可编辑文件】edit_file 时 name 参数填写文件名：\n" + "\n".join(lines)
        )

    def _precheck_meta_write(self, name: str, text__: str, mode: str) -> None:
        """COURSE.md 写前预检：frontmatter 损坏或 description 为空时拒写。

        仅课程元数据承重文件做领域校验——正文章节由 <moshi_chapter> 纪律保证。
        FileEditor 是通用编辑器、不承载 course 领域规则，预检收敛在命令层，
        复用 framework.resources.course.precheck_content（资源 put 层同一套规则）。

        三种写法的"写后内容"在内存里算出（不落盘；不经 FileEditor._last_read，
        不污染现有乐观锁语义）：
          edit:   当前磁盘内容.replace(SEARCH, REPLACE, 1)
          extend: 当前磁盘内容 + 追加文本
          write:  text__ 全文
        """
        if name != COURSE_META_FILENAME:
            return
        try:
            current = (
                self._course_storage.course_dir(self._course_name())
                / COURSE_META_FILENAME
            ).read_text(encoding="utf-8")
        except OSError:
            return  # 读盘失败放行，由 edit/append/write 本体报错
        if mode == "edit":
            try:
                old_text, new_text = parse_search_replace_block(text__)
            except FileEditError:
                return  # 块解析失败由 edit 本体报错，预检放行
            prospective = current.replace(old_text, new_text, 1)
        elif mode == "extend":
            prospective = current + text__
        else:  # "write"
            prospective = text__
        precheck_content(name, prospective)

    async def _lecture_ctx(self, state_name: str, with_detail: bool) -> list[Message]:
        msgs = [self._state_discipline(state_name)]
        if self.current_course:
            msgs.append(await self._overview())
            if with_detail and (d := await self._detail()) is not None:
                msgs.append(d)
        return msgs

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
            msgs.append(self._editable_manifest())
        else:
            msgs.append(Message.new("moshi_warning").with_content(
                "⚠️ 当前未加载课程。你对这门课一无所知——不要根据课程名凭训练数据"
                "编造大纲、详文、素材。人指明了课程就 load_course(name)，"
                "人没指明就先问要备哪门课。"
            ))
        return msgs

    async def _narrating_ctx(self) -> list[Message]:
        return await self._lecture_ctx("narrating", True)

    async def _following_ctx(self) -> list[Message]:
        return await self._lecture_ctx("following", True)

    # ── 命令 ───────────────────────────────────────────────────────────────

    async def load_course(self, name: str) -> Observe:
        """
        加载指定课程到剧情槽。只在用户明确说出课程名时调用。
        不推断、不自动选——即使课程列表只有一门课，用户没指名就不调。

        :param name: 可用课程列表中的课程名。
        """
        match = next((i for i in self.available_courses if i.course.name == name), None)
        if match is None:
            opts = ", ".join(i.course.name for i in self.available_courses)
            return Observe.new(f"未知课程 '{name}'。可用：{opts}")
        self.current_course = match
        self.current_chapter = self.current_course.chapters[0] if self.current_course.chapters else None
        self._refresh_glyph()
        chaps = " → ".join(ch.id for ch in self.current_course.chapters)
        return Observe.new(
            f"已加载「{self.current_course.course.name}」（{len(self.current_course.chapters)}章：{chaps}）。"
        )

    async def create_course(self, name: str, description: str = "") -> Observe:
        """
        新建课程（脚手架建课：目录 + COURSE.md），落盘即自动加载。
        建课不自动创建章节——进备课态后用 create_chapter 新建章节，再用 edit_file 编辑。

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
        return Observe.new(
            f"已建课「{name}」并加载（{len(self.current_course.chapters)}章）。"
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

    async def edit_file(self, name: str, *, text__) -> Observe:
        """将屏上已确认的内容写入课程文件。

        - 课程已加载（【当前课程】不是"无"），否则返回"未加载课程，无法定位文件"。
        - name 在【可编辑文件】清单中（含 COURSE.md 课程元数据），否则返回"文件不存在"。
        - 用户说了"好/就这样/落盘/记下来"等确认词之后再调用。没确认不调。
        - **默认直接调用，不需要先 read_file。** SEARCH 段从上下文正文逐字复制，
          写后自动刷新——它是磁盘最新内容的投影：
          - 章节正文（01-all.md 等）→ 从 <moshi_chapter> 正文复制；
          - COURSE.md → 从 <moshi_overview> 正文部分复制（跳过开头的
            【当前剧本】/【章节索引】合成头——它们不在文件里，进了 SEARCH 必 0 命中）。
        - **改 COURSE.md 前先 read_file("COURSE.md", for_edit=True)** 拿干净全文再逐字复制
          （frontmatter 与合成头都不在屏上正文里）。COURSE.md 写盘受预检保护：
          frontmatter 损坏或 description 为空会被拒写，报错会说明原因。
        - 仅两种情况先 read_file(name, for_edit=True)：改 frontmatter
          （<moshi_chapter> 不含文件头部 `---` 元数据）、改非当前章节的文件。
        - **写入结果（成功回执或报错）下一轮才到达。** 本轮发出命令后不要宣称
          "写完了/改好了"——等下一轮看到 ✅ 回执再播报改动点。
        - 返回"0 处/多处/在 read 后被外部修改"报错 → read_file(name, for_edit=True)
          刷新 → 下一轮重试。
        - text__ 只写屏上确认过的内容——不润色、不扩写、不补全。
        - locator 只用屏上出现过的，不编造。

        :param name: 文件名，取自【可编辑文件】清单中的文件名。
        :param text__: SEARCH/REPLACE 块，一次一处，不做批量。
            插入/删除/替换均走 SEARCH/REPLACE 范式。
            含 < > & 的文本必须用 <![CDATA[ ... ]]> 包裹。
            格式：
              <![CDATA[
              <<<<<<< SEARCH
              原文（从 <moshi_chapter>/<moshi_overview> 或 read_file 返回内容逐字复制，含空行与标点）
              =======
              新文（逐字）
              >>>>>>> REPLACE
              ]]>
        """
        if not text__:
            return Observe.new("未修改：text__ 不能为空。")
        if not self._editor:
            return Observe.new("尚未加载课程。请先 load_course。")
        try:
            self._precheck_meta_write(name, text__, "edit")
            loc = self._editor.edit(name, text__)
        except StaleFileError as e:
            return Observe.new(f"未修改：{e}")
        except FileEditError as e:
            return Observe.new(f"未修改：{e}")
        await self._refresh_course()
        loc_label = loc if loc == "文首" else f"## {loc}"
        return Observe.new(f"✅ 已写入 {name}：替换 1 处（位于 {loc_label}）。")

    async def read_file(self, name: str, for_edit: bool = False) -> Observe:
        """读取课程文件的当前磁盘内容。

        当前章正文已在上下文 <moshi_chapter> 中，日常编辑不需要先读。
        本命令只用于四种情况：edit/extend 报错后刷新、读 frontmatter、
        读非当前章节的文件、改 COURSE.md 课程元数据前取干净全文。

        **返回内容下一轮才到达。** 发出本命令的这一轮你还没有读到任何内容——
        不要在同一轮说"读到了/文件里写着…"，更不要编造文件内容。

        :param name: 文件名，取自【可编辑文件】清单中的文件名。
        :param for_edit: 为 True 时表示本次读取是为了下一轮写入（edit_file/extend_file/write_file），
            返回内容前会附加写入提醒。用户表达了写入意图时设为 True。
        """
        if not self._editor:
            return Observe.new("尚未加载课程。请先 load_course。")
        try:
            text = self._editor.read(name)
        except FileEditError as e:
            return Observe.new(f"读取失败：{e}")
        if for_edit:
            text = (
                "## ⚠️ 这是写入前的读取，下一轮直接调用 edit_file/extend_file/write_file，"
                "SEARCH 段从下方内容逐字复制。\n"
                '不要分析、不要提建议、不要反问——用户让你改，你就改。\n'
                "写入回执（✅）到达后，再在屏上给改动点摘要（每处一行，不贴原文），嘴上一句收束。\n\n"
                + text
            )
        return Observe.new(text)

    async def extend_file(self, name: str, *, text__) -> Observe:
        """在文件末尾追加内容。

        - 用户说了"好/就这样/落盘/记下来"等确认词之后再调用。没确认不调。
        - 默认直接调用，不需要先 read_file。返回"在 read 后被外部修改"报错 →
          read_file(name, for_edit=True) 刷新 → 下一轮重试。
        - **写入结果（成功回执或报错）下一轮才到达。** 本轮不要宣称"写完了"，
          等下一轮看到 ✅ 回执再播报。
        - COURSE.md 也适用（追加到正文末尾）；写盘受预检保护，frontmatter 损坏
          或 description 为空会被拒写，报错会说明原因。

        :param name: 文件名，取自【可编辑文件】清单中的文件名。
        :param text__: 要追加的文本内容（纯文本，将在文件末尾新增一行）。
        """
        if not text__:
            return Observe.new("未修改：text__ 不能为空。")
        if not self._editor:
            return Observe.new("尚未加载课程。请先 load_course。")
        try:
            self._precheck_meta_write(name, text__, "extend")
            self._editor.append(name, text__)
        except StaleFileError as e:
            return Observe.new(f"未修改：{e}")
        except FileEditError as e:
            return Observe.new(f"未修改：{e}")
        await self._refresh_course()
        return Observe.new(f"✅ 已追加到 {name} 末尾（{len(text__)} 字符）。")

    async def write_file(self, name: str, *, text__) -> Observe:
        """整写覆盖课程文件。

        - 仅用于整文件重写场景（如新课脚手架生成完整正文）。日常局部修改请用 edit_file。
        - 用户确认后再调用。
        - **写入结果（成功回执或报错）下一轮才到达。** 本轮不要宣称"写完了"，
          等下一轮看到 ✅ 回执再播报。
        - 整写 COURSE.md 时 frontmatter 必须保留非空 description（写盘受预检保护，
          缺失或损坏会被拒写，报错会说明原因）。

        :param name: 文件名，取自【可编辑文件】清单中的文件名。
        :param text__: 新的文件全文（覆盖写入，非局部替换）。
        """
        if not self._editor:
            return Observe.new("尚未加载课程。请先 load_course。")
        try:
            self._precheck_meta_write(name, text__, "write")
            self._editor.write(name, text__)
        except FileEditError as e:
            return Observe.new(f"未修改：{e}")
        await self._refresh_course()
        return Observe.new(f"✅ 已整写 {name}（全文 {len(text__)} 字符）。")

    async def next_chapter(self) -> Observe:
        """推进到下一章。"""
        if not self.current_course:
            return Observe.new("尚未加载课程。请先 load_course。")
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
