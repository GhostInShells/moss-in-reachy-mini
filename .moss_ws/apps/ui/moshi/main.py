"""Moshi — show_moshi 导演 App。

五状态课堂模型：状态槽由框架 StatefulChannel 承载（with_state 五态 +
内建 switch_state），激活状态的 context 注入行为纪律（状态 md）并按状态
分形投影课程内容，专属命令随状态并入/移出；剧情槽（load/unload_course，
课程内容）挂 main context，两轴正交。

课程数据通过标准 MOSS 资源体系（moshi-course scheme）管理：
优先从 ResourceRegistry/IoC 获取已注册的 CourseResourceStorage，
回退到直接构建（仅开发/测试环境）。

启动时附带原生桌面壳窗口（PySide6 + QWebEngineView），内嵌 reflex 前端，
替代浏览器。Qt 和 MOSS Matrix 通过 qasync 共享主线程的单一 asyncio 事件循环。

底部字幕条流式消费 matrix.session.get_logos()，在窗口中实时渲染 Ghost 输出。
"""

import asyncio
import logging
import os
import sys
from pathlib import Path

import aiohttp
import qasync
from PySide6.QtWidgets import QApplication
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.channel_builder import new_channel
from ghoshell_moss.core.blueprint.states_channel import new_channel_state
from ghoshell_moss.core.blueprint.mindflow import Priority
from framework.mindflow.lifecycle_nucleus import LifecycleSignal, KIND_APP_READY
from ghoshell_moss.core.concepts.channel import Channel
from ghoshell_moss.core.concepts.command import Observe, PyCommand
from ghoshell_moss.contracts import Storage
from ghoshell_moss.message import Message
from framework.identity import PersonRegistry, ProfileStore
from framework.topics.hearing import HearingTopic

from course import Course, CourseMeta, _split_frontmatter, load_course as _load_course
from src.browse_channel import build_browse_channel
from src.dock_model import derive_dock_items
from framework.resources.course import CourseResourceStorage
from framework.channels.text_edit import (
    FileEditError,
    match_sections,
    parse_search_replace_block,
)
from framework.apps.memory.course_ground import MoshiCourseGround
from framework.file_editor import FileEditor, StaleFileError
from src.window import MoshiWindow


async def _get_course_storage(matrix: Matrix) -> CourseResourceStorage:
    """构造 CourseResourceStorage 实例（备课写通道的直接后端）。

    走 audio_importer 范式：直接构造。ResourceRegistry 只路由 locator→ResourceItem
    （读路径），不交回具体 storage 实例；且 storage 只进 registry、不进 IoC 容器
    （见 ResourceStorageFactoryBootstrapper），force_fetch 拿不到。加上 app 是独立
    进程独立容器，host 侧注册也不在本进程。故 app 直接构造——与 host 注册的 storage
    指向同一批磁盘课程文件（workspace.assets() host/app 共享），只是各持一个句柄。
    """
    course_storage = matrix.workspace.assets().sub_storage("moshi_courses")
    template_storage = matrix.cell_workspace.root().sub_storage("templates")
    storage = CourseResourceStorage(course_storage, template_storage=template_storage)
    storage.scan()
    return storage


async def _stream_logos(matrix: Matrix, window: MoshiWindow) -> None:
    """后台消费 Ghost logos 流，喂入 logos 席位。"""
    _log = logging.getLogger("moshi.logos")
    try:
        async for delta in matrix.session.get_logos():
            window.feed_slot("logos", delta)
    except asyncio.CancelledError:
        pass
    except Exception:
        _log.exception("logos stream error")


async def _stream_hearing(matrix: Matrix, window: MoshiWindow) -> None:
    """订阅 HearingTopic，按 deliberate 标志区分路由：

    - deliberate=True（PTT 按下，对 Ghost 说话）：字幕 + talk 时间线槽
    - deliberate=False（环境音/背景人声）：ambient 时间线槽

    只处理 kind="final" 的完整 utterance，避免 partial 累积文本去重。
    """
    _log = logging.getLogger("moshi.hearing")
    try:
        subscriber = matrix.session.topics.subscribe_model(HearingTopic)
        async with subscriber:
            while True:
                topic = await subscriber.poll_model()
                if topic is None:
                    continue
                if topic.kind != "final" or not topic.text:
                    continue
                if topic.deliberate:
                    window.feed_slot("talk", f"[{topic.source}] {topic.text}")
                else:
                    window.feed_slot("ambient", f"[{topic.source}] {topic.text}")
    except asyncio.CancelledError:
        pass
    except Exception:
        _log.exception("hearing topic stream error")


async def _poll_apps(matrix: Matrix, window: MoshiWindow) -> None:
    """周期推导 app 状态铭文:静态名册 × Zenoh 在线集 × mode 白名单。

    只喂运行中的 app —— 铭文呈现「活着的器官」,启停即现隐(2026-07-14 拍板)。
    """
    _log = logging.getLogger("moshi.dock")
    self_name = matrix.this.name
    while True:
        try:
            cells = matrix.list_cells()
            # get_alive_cells 才是真在线集(Zenoh queryable 实际应答者);
            # alist_cells 只触发查询、返回的仍是静态名册,拿它判存活恒为真。
            live = await matrix.get_alive_cells()
            items = derive_dock_items(
                cells.values(),
                live.keys(),
                matrix.mode.apps,
                exclude=(self_name,),
            )
            window.stage.rail.set_items([it for it in items if it.running])
        except asyncio.CancelledError:
            raise
        except Exception:
            _log.exception("dock poll error")
        await asyncio.sleep(4)


async def _scan_from_storage(storage: CourseResourceStorage) -> dict[str, CourseMeta]:
    """从 CourseResourceStorage 扫描课程列表，返回 {name: CourseMeta}。"""
    infos = await storage.list_infos()
    result: dict[str, CourseMeta] = {}
    for info in infos:
        if info.chapter_id:
            continue  # 跳过章节级 meta，只看课程级
        result[info.course_name] = CourseMeta(
            chapter_count=info.chapter_count,
            duration=info.total_duration,
            description=info.description,
        )
    return result


async def main(matrix: Matrix, window: MoshiWindow):
    storage = await _get_course_storage(matrix)
    available = await _scan_from_storage(storage)
    # states 走 Storage 句柄（app 自身目录下的 states/），读取经 storage.get()，
    # 不落 pathlib。状态集合是固定领域常量（见状态定义），不扫盘枚举。
    root = matrix.cell_workspace.root()
    states = root.sub_storage("states")
    config = matrix.cell_workspace.configs()
    discipline = config.get("discipline.md").decode("utf-8") if config.exists("discipline.md") else ""

    channel = build_moshi_channel(storage, available, states, window, discipline)
    await matrix.provide_channel(channel)

    # 保持 channel 存活，直到 Matrix 关闭
    await matrix.wait_closed()


# 五态人面显示名（设计固有中文名）。英文名归 switch_state 调用与状态 md，
# AI 面描述归 <states> 块——同一状态两个受众两份文案，此处是人面那份。
# default 无人面名：默认态铭文整枚隐藏（出现即有信息量），挂内容时只显内容标题。
STATE_GLYPHS = {
    "authoring": "创作",
    "narrating": "AI 讲",
    "following": "跟随讲",
    "discussing": "自由对话",
}


def build_moshi_channel(
    storage: CourseResourceStorage,
    available: dict[str, CourseMeta],
    states: Storage,
    window: MoshiWindow,
    discipline: str = "",
) -> Channel:
    """构建 moshi 导演 channel（五状态机 + 剧情槽 + browse 子 channel）。

    与 matrix 生命周期解耦：storage/states/window 由 main 注入，纯构建返回 channel——
    便于 test_channel 真链路测试（storage/states 指 tmp 目录、window 用 fake），
    无需拉起整个 GUI + Matrix。

    edit_file 的安全边界闭合在 storage._root/{course.name}/ 内，
    路径穿越防护与 WorkspaceFileResolver 同款（relative_to 检测）。
    """
    # 运行时状态：剧情槽（course + current_id）由闭包共享；状态槽由框架 with_state 承载
    course: Course | None = None
    current_id: str = ""  # 当前章节 id；加载即入章，无"已加载未进入"中间态
    active_glyph: str = ""
    # TODO(moss-main-rejoin): Reachy Mini 暂时自行管理 Project Ground。
    # 升级到 MOSShell main 后，改由正式 Ground channel/ghost_home 生命周期装配；
    # 课程目录中已有 GROUND.md 必须兼容保留，不能当临时文件删除。
    course_ground = MoshiCourseGround(storage._root)
    file_editor: FileEditor | None = None

    _log = logging.getLogger("moshi")

    def _read_state(name: str) -> str:
        try:
            if not states.exists(f"{name}.md"):
                return ""
            return states.get(f"{name}.md").decode("utf-8")
        except Exception:
            _log.exception("读取状态纪律 %s.md 失败", name)
            return ""

    channel = new_channel(
        name="moshi",
        description=(
            "moshi 导演 app——课堂状态机 + 课程剧情两轴。"
            "行为纪律由当前状态注入（moshi_state），口令与出口见其中的出口表。"
        ),
    )

    # ── 状态定义（状态轴）───────────────────────────────────────────────────
    #
    # 五态经 with_state 承载：激活态的 context_messages 注入纪律（状态 md）+
    # 剧情分形投影，专属命令随激活并入 channel 命令表。default 为框架 default
    # state（启动自动切入）。状态清单与当前态由框架 <states> 块常驻显示。
    default_state = new_channel_state(
        "default", "硬地面态：绝不挂课，正常对话、共在，等口令"
    )

    authoring_state = new_channel_state(
        "authoring", "备课状态，全量原文视图，ai和人类共创（大纲+详文），边改边讲/切态试讲"
    )
    narrating_state = new_channel_state(
        "narrating", "AI按照剧本讲课，按大纲逐行讲＋渲染；含气闸条款"
    )
    following_state = new_channel_state(
        "following", "跟随状态，AI跟随人类，零发声只渲染；含委托应答条款"
    )
    discussing_state = new_channel_state(
        "discussing", "讨论状态，课程暂停，答问展开，拓展内容唯此可见，防剧透"
    )

    def _course_name() -> str:
        return course.name if course else ""

    # ── 文件编辑安全边界 ──────────────────────────────────────────────────
    #
    # edit_file 限定在当前课程目录下，路径穿越防护与 WorkspaceFileResolver 同款
    # （relative_to 检测）。root 走 storage._root / course.name，
    # 与 CourseResourceStorage 内部 self._root / course_name 同模式。

    def _course_file(name: str) -> Path:
        """将文件名解析为当前课程目录下的绝对路径，含越界防护。"""
        if not course:
            raise FileEditError("未加载课程，无法定位文件。")
        root = (storage._root / course.name).resolve()
        target = (root / name).resolve()
        try:
            target.relative_to(root)
        except ValueError:
            raise FileEditError(f"文件名越界（超出当前课程目录）：'{name}'。")
        return target

    async def _refresh_course() -> None:
        """写后刷新：重扫存储索引 + 重载 course 闭包，下一轮 context 即最新。"""
        nonlocal course
        storage.scan()
        course = await _load_course(storage, course.name)
        _refresh_glyph()

    def _current_chapter_title() -> str:
        if course is None or not current_id or current_id not in course.chapters:
            return ""
        return course.chapters[current_id].title

    async def _activate_course_ground() -> None:
        if course is None:
            return
        await course_ground.activate(
            course.name,
            state=active_glyph or "default",
            chapter_id=current_id,
            chapter_title=_current_chapter_title(),
        )

    async def _update_course_focus() -> None:
        await course_ground.update_focus(
            state=active_glyph or "default",
            chapter_id=current_id,
            chapter_title=_current_chapter_title(),
        )

    # ── 状态铭文（人面观测点，与 AI 侧 <states> 块/【当前课程】行同源）──────
    #
    # 状态轴：五态各挂一个 startup 钩子（框架 switch_state 入场即触发，
    # default 启动自动切入也触发——初始铭文免特判；同名切换框架 no-op 天然幂等）。
    # 剧情轴：课程名变化不切态，load/unload 处另行刷新。

    def _refresh_glyph() -> None:
        # default 不在 STATE_GLYPHS 中 → 空态名：无内容时整枚隐藏，挂内容时只显标题
        window.set_state_glyph(
            STATE_GLYPHS.get(active_glyph, ""),
            course.name if course else "",
        )

    def _glyph_hook(state_name: str):
        async def _on_enter() -> None:
            nonlocal active_glyph
            active_glyph = state_name
            _refresh_glyph()
            await _update_course_focus()
        return _on_enter

    for _state in (
        default_state, authoring_state, narrating_state,
        following_state, discussing_state,
    ):
        _state.startup(_glyph_hook(_state.name()))

    # ── context ────────────────────────────────────────────────────────────
    #
    #   main context（剧情轴公共层，全状态可见）：【当前课程】观测行 + 课程列表。
    #   【当前状态】行不再手写 —— 由框架 <states> 块承担。
    #   各状态 context：纪律 md（现读不缓存，热生效）+ 剧情分形投影
    #     default    无投影（硬地面态：剧情槽本应为空）
    #     authoring  全量原文视图（磁盘字节原样，所见即所改）
    #     narrating  概况 + 详文（单章课=body 全文；遗留分章课=当前章）
    #     following  同 narrating（详文留槽，不抢戏靠纪律）
    #     discussing 概况；详文退场
    #
    @channel.build.context_messages
    async def context_messages() -> list[Message]:
        if course:
            course_line = f"【当前课程】{_course_name()}（{len(course.ordered_ids)}章）"
        else:
            course_line = "【当前课程】无"
        if available:
            lines = []
            for name, meta in available.items():
                marker = " ◀ 当前" if (course and name == _course_name()) else ""
                desc = f" — {meta.description}" if meta.description else ""
                lines.append(
                    f"  {name}（{meta.chapter_count}章, {meta.duration}）{marker}{desc}"
                )
            courses_str = "\n".join(lines)
        else:
            courses_str = "（无可用剧本）"
        messages = [
            Message.new("moshi_courses").with_content(
                f"{course_line}\n\n【可加载剧本】\n{courses_str}"
            )
        ]
        if course:
            chain = await course_ground.chain_text()
            frame = await course_ground.frame()
            if chain:
                messages.append(
                    Message.new("moshi_ground_law").with_content(chain)
                )
            if frame:
                messages.append(
                    Message.new("moshi_ground").with_content(frame)
                )
        return messages

    # ── 剧情投影助手（状态 context 复用）──
    def _discipline(name: str) -> Message:
        return Message.new("moshi_state", name=name).with_content(
            discipline + "\n" + _read_state(name)
        )

    async def _overview() -> Message:
        # 概况（渲染视图）：name 即展示名，knowledge 从 _load_course 加载。
        # 单章课不渲染章节索引（唯一章无索引价值）。
        if not course:
            return Message.new("moshi_overview").with_content("（未加载课程）")
        overview = f"【当前剧本】{course.name}\n"
        if len(course.ordered_ids) > 1:
            chapters_summary = "\n".join(
                f"  {course.chapters[i].order}. {course.chapters[i].title}"
                for i in course.ordered_ids
            )
            overview += f"【章节索引】\n{chapters_summary}\n"
        overview += f"\n{course.knowledge}"
        return Message.new("moshi_overview").with_content(overview)

    async def _detail() -> Message | None:
        if not current_id:
            return None
        chap = course.chapters[current_id]
        if chap.path:
            try:
                item = await storage.get(chap.path)
                if item is not None:
                    raw = await item.get()
                    _, body = _split_frontmatter(raw)
                else:
                    body = chap.content
            except Exception:
                _log.exception("_detail 读盘失败")
                return Message.new("moshi_chapter").with_content(
                    f"第{chap.order}章「{chap.title}」\n\n（磁盘读取失败，请检查 storage 状态）"
                )
        else:
            body = chap.content
        if len(course.ordered_ids) == 1:
            detail = body.strip()
        else:
            detail = f"第{chap.order}章「{chap.title}」\n\n{body.strip()}"
        return Message.new("moshi_chapter").with_content(detail)

    def _editable_manifest() -> Message:
        """可编辑文件清单（仅 authoring 态可见）。列出当前课程所有章节的磁盘文件名，
        供 AI 填写 edit_file 的 name 参数。"""
        lines = []
        for cid in course.ordered_ids:
            chap = course.chapters[cid]
            fname = Path(chap.path).name
            lines.append(f"  {fname}  ← 第{chap.order}章「{chap.title}」")
        return Message.new("moshi_editable").with_content(
            "【可编辑文件】edit_file 时 name 参数填写文件名：\n" + "\n".join(lines)
        )

    async def _lecture_ctx(state_name: str, with_detail: bool) -> list[Message]:
        msgs = [_discipline(state_name)]
        if course:
            msgs.append(await _overview())
            if with_detail and (d := await _detail()) is not None:
                msgs.append(d)
        return msgs

    @default_state.context_messages
    async def _default_ctx() -> list[Message]:
        return [_discipline("default")]

    @authoring_state.context_messages
    async def _authoring_ctx() -> list[Message]:
        # 注入行为纪律 + 课程概况（大纲/素材/知识）+ 当前章节正文。
        # context 每轮从磁盘重建，内容即 CourseResourceStorage 最新字节。
        msgs = [_discipline("authoring")]
        if course:
            msgs.append(await _overview())
            if (d := await _detail()) is not None:
                msgs.append(d)
            msgs.append(_editable_manifest())
        else:
            msgs.append(Message.new("moshi_warning").with_content(
                "⚠️ 当前未加载课程。你对这门课一无所知——不要根据课程名凭训练数据"
                "编造大纲、详文、素材。人指明了课程就 load_course(name)，"
                "人没指明就先问要备哪门课。"
            ))
        return msgs

    @narrating_state.context_messages
    async def _narrating_ctx() -> list[Message]:
        return await _lecture_ctx("narrating", True)

    @following_state.context_messages
    async def _following_ctx() -> list[Message]:
        return await _lecture_ctx("following", True)

    @discussing_state.context_messages
    async def _discussing_ctx() -> list[Message]:
        return await _lecture_ctx("discussing", False)

    # ── 命令（状态轴：随状态并入/移出，无 available= 手写显隐）──────────────
    #
    # switch_state 由框架内建（with_state 提供）：返回固定文案、同名切换 no-op。
    # 命令归属下放各状态——状态激活时其命令并入 channel 命令表，退场即移出。
    # 用途约束（如 authoring 态 load 仅翻参照）归状态 md 纪律管。

    @channel.build.command()
    async def load_course(name: str) -> Observe:
        """加载指定课程到剧情槽。

        Args:
            name: 可用课程列表中的课程名。

        调用纪律：
        - 只在用户明确说出课程名时调用。不推断、不自动选——即使课程列表只有一门课，
          用户没指名就不调。
        """
        nonlocal course, current_id, file_editor
        if name not in available:
            opts = ", ".join(available.keys())
            return Observe.new(f"未知课程 '{name}'。可用：{opts}")

        # 标准路径：通过 ResourceStorage 加载（非直接文件读取）
        course = await _load_course(storage, name)
        file_editor = FileEditor(storage._root / course.name)
        # 加载一步到位：直接入首章，无"已加载未进入"中间态（概述台阶已取消）
        current_id = course.ordered_ids[0] if course.ordered_ids else ""
        await _activate_course_ground()
        _refresh_glyph()  # 剧情轴变动不切态，铭文课程半边在此刷新
        chaps = " → ".join(course.ordered_ids)
        return Observe.new(
            f"已加载「{course.name}」（{len(course.ordered_ids)}章：{chaps}）。"
        )

    async def create_course(name: str, description: str = "") -> Observe:
        """新建课程（脚手架建课：目录 + COURSE.md + 01-all.md），落盘即自动加载。

        name 为课程名（磁盘目录名），description 为可选的课程简介（建课时不必硬造，
        备完再补）。建课是 course 领域脚手架，与逐字编辑分离；
        进备课态后即可用 edit_file 编辑章节文件。
        """
        nonlocal course, current_id, available, file_editor
        storage.create_course(name, description)
        available = await _scan_from_storage(storage)
        # 新课自动进剧情槽（建后 load_course 编排消失）
        course = await _load_course(storage, name)
        file_editor = FileEditor(storage._root / name)
        current_id = course.ordered_ids[0] if course.ordered_ids else ""
        await _activate_course_ground()
        _refresh_glyph()
        return Observe.new(
            f"已建课「{name}」并加载（{len(course.ordered_ids)}章）。"
            f"进备课态后可用 edit_file 编辑章节文件。"
        )

    # 建课仅备课态可发起（"备一下 X → switch → create"唯一路径）
    authoring_state.command()(create_course)

    @default_state.startup
    async def _default_startup() -> None:
        """进入默认态自动卸载课程（"硬地面态"不变量：default 不挂课）。"""
        nonlocal course, current_id, file_editor
        if course:
            await course_ground.close()
            course = None
            current_id = ""
            file_editor = None
            _refresh_glyph()

    # ── 文件编辑（authoring 态专属）────────────────────────────────────────
    #
    # 安全边界由 FileEditor 内部 _resolve 闭合在当前课程目录内。
    # SEARCH/REPLACE 解析、多匹配节坐标定位、乐观锁均在 FileEditor 内完成。
    # 写后自动 refresh_course（重扫存储 + 重载 course），下一轮 context 即最新。

    @authoring_state.command()
    async def edit_file(name: str, *, text__: str = "") -> Observe | None:
        """将屏上已确认的内容写入课程文件。

        Args:
            name: 文件名，取自【可编辑文件】清单中的文件名。
            text__: SEARCH/REPLACE 块，一次一处，不做批量。
                插入/删除/替换均走 SEARCH/REPLACE 范式。
                含 < > & 的文本必须用 <![CDATA[ ... ]]> 包裹。
                格式：
                  <![CDATA[
                  <<<<<<< SEARCH
                  原文（从 read_file 返回的磁盘内容逐字复制，含空行与标点）
                  =======
                  新文（逐字）
                  >>>>>>> REPLACE
                  ]]>

        Returns:
            None: 写入成功，没有回报即已改好，勿等确认。
            Observe: 失败时报错（0 处命中、多处命中、格式错、越界、乐观锁冲突）。

        前置条件：
        - 课程已加载（【当前课程】不是"无"），否则返回"未加载课程，无法定位文件"。
        - name 在【可编辑文件】清单中，否则返回"文件不存在"。

        调用纪律：
        - 用户说了"好/就这样/落盘/记下来"等确认词之后再调用。没确认不调。
        - **首次操作该文件或不确定磁盘内容时，先调用 read_file(name, for_edit=True)
          读取磁盘原文。** SEARCH 段从 read_file 返回的内容中逐字复制——不从 context、
          不从记忆。上轮刚读过该文件且内容未变的，可直接写入。
        - text__ 只写屏上确认过的内容——不润色、不扩写、不补全。
        - locator 只用屏上出现过的，不编造。
        """
        if not text__:
            return Observe.new("未修改：text__ 不能为空。")
        if not file_editor:
            return Observe.new("尚未加载课程。请先 load_course。")
        try:
            file_editor.edit(name, text__)
        except StaleFileError as e:
            return Observe.new(f"未修改：{e}")
        except FileEditError as e:
            return Observe.new(f"未修改：{e}")
        await _refresh_course()
        return None  # 成功静默

    @authoring_state.command()
    async def read_file(name: str, for_edit: bool = False) -> Observe:
        """读取课程文件的当前磁盘内容。

        Args:
            name: 文件名，取自【可编辑文件】清单中的文件名。
            for_edit: 为 True 时表示本次读取是为了下一轮写入（edit_file/append/write_file），
                返回内容前会附加写入提醒。用户表达了写入意图时设为 True。

        Returns:
            Observe: 文件完整内容（UTF-8 文本）。
        """
        if not file_editor:
            return Observe.new("尚未加载课程。请先 load_course。")
        try:
            text = file_editor.read(name)
        except FileEditError as e:
            return Observe.new(f"读取失败：{e}")
        if for_edit:
            text = (
                "## ⚠️ 这是写入前的读取，下一轮请直接调用 edit_file/append/write_file。\n"
                '不要分析文件内容、不要提建议、不要问"从哪开始"——用户让你改，你就改。\n\n'
                + text
            )
        return Observe.new(text)

    @authoring_state.command()
    async def append(name: str, text: str) -> Observe | None:
        """在文件末尾追加内容。

        Args:
            name: 文件名，取自【可编辑文件】清单中的文件名。
            text: 要追加的文本内容（纯文本，将在文件末尾新增一行）。

        Returns:
            None: 追加成功，没有回报即已改好，勿等确认。
            Observe: 失败时报错（乐观锁冲突、文件不存在、越界）。

        调用纪律：
        - 用户说了"好/就这样/落盘/记下来"等确认词之后再调用。没确认不调。
        - **首次操作该文件或不确定磁盘内容时，先调用 read_file(name, for_edit=True)
          读取磁盘原文。** 上轮刚读过该文件且内容未变的，可直接追加。
        """
        if not text:
            return Observe.new("未修改：text 不能为空。")
        if not file_editor:
            return Observe.new("尚未加载课程。请先 load_course。")
        try:
            file_editor.append(name, text)
        except StaleFileError as e:
            return Observe.new(f"未修改：{e}")
        except FileEditError as e:
            return Observe.new(f"未修改：{e}")
        await _refresh_course()
        return None  # 成功静默

    @authoring_state.command()
    async def write_file(name: str, content: str) -> Observe | None:
        """整写覆盖课程文件。

        Args:
            name: 文件名，取自【可编辑文件】清单中的文件名。
            content: 新的文件全文（覆盖写入，非局部替换）。

        Returns:
            None: 写入成功，没有回报即已改好，勿等确认。
            Observe: 失败时报错（文件不存在、越界）。

        调用纪律：
        - 仅用于整文件重写场景（如新课脚手架生成完整正文）。
          日常局部修改请用 edit_file。
        - 用户确认后再调用。
        """
        if not file_editor:
            return Observe.new("尚未加载课程。请先 load_course。")
        try:
            file_editor.write(name, content)
        except FileEditError as e:
            return Observe.new(f"未修改：{e}")
        await _refresh_course()
        return None  # 成功静默

    def _chapters_available() -> bool:
        # 章节指令只伺候分章课（单章课对模型直接不可见）；narrating 归属由命令挂载保证
        return course is not None and len(course.ordered_ids) > 1

    @narrating_state.command(available=_chapters_available)
    async def next_chapter() -> Observe:
        """推进到下一章。"""
        nonlocal current_id
        if not course:
            return Observe.new("尚未加载课程。请先 load_course。")
        if not course.ordered_ids:
            return Observe.new("课程无章节。")
        if not current_id:
            current_id = course.ordered_ids[0]
        else:
            idx = course.ordered_ids.index(current_id)
            if idx + 1 >= len(course.ordered_ids):
                return Observe.new("已是最后一章。自然结束，不要再推进。")
            current_id = course.ordered_ids[idx + 1]
        await _update_course_focus()
        chap = course.chapters[current_id]
        return Observe.new(f"已进入第{chap.order}章「{chap.title}」。")

    @narrating_state.command(available=_chapters_available)
    async def jump_chapter(id: str) -> Observe:
        """跳转到指定章节。id 为章节标识符。"""
        nonlocal current_id
        if not course:
            return Observe.new("尚未加载课程。请先 load_course。")
        if id not in course.chapters:
            opts = ", ".join(course.ordered_ids)
            return Observe.new(f"未知章节 '{id}'。可用：{opts}")
        current_id = id
        await _update_course_focus()
        chap = course.chapters[id]
        return Observe.new(f"已跳转到第{chap.order}章「{chap.title}」。")

    # ── 注册状态（default 为框架 default state，启动自动切入）──
    channel.with_state(default_state, is_default=True)
    channel.with_state(authoring_state)
    channel.with_state(narrating_state)
    channel.with_state(following_state)
    channel.with_state(discussing_state)

    # browse 子 channel：网页窗遥控器（frame 树的根在 window 手里）
    channel.import_channels(build_browse_channel(window))

    # M1: 用自定义 switch_state 覆盖框架内置版本，替换整个 Command。
    # always_observe=True 确保切态后触发回调 turn；
    # 回调结果中注入提示，防止模型在无用户输入的回调轮中重复上一轮的入场操作。
    _orig_materialize = channel.materialize

    def _patched_materialize(container):
        runtime = _orig_materialize(container)
        _orig_switch = runtime.switch_state

        async def switch_state(name: str) -> str:
            result = await _orig_switch(name)
            if not isinstance(result, str):
                return result
            return result + (
                "\n\n[切态回调——屏上内容已生效。直接执行待办事项，不需要说话。]"
            )

        runtime._switch_state_command = PyCommand(
            switch_state,
            available=lambda: len(runtime._dynamic_states) > 0,
            always_observe=True,
        )
        return runtime

    channel.materialize = _patched_materialize

    return channel



_IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
_VOICE_EMB = "voice_ecapa.json"


def _list_identity_people(identity: Storage) -> list[dict]:
    """从 identity 名册读取在场身份列表（与 identity app 同逻辑，不依赖其进程）。"""
    registry = PersonRegistry(identity)
    profiles = ProfileStore(identity)
    people: list[dict] = []
    for ref in registry.list(enabled_only=True):
        pid = ref.person_id
        profile = profiles.load(pid)
        name = profile.meta.name if profile and profile.meta.name else pid
        has_voice = _has_voice_embedding(identity, pid) or bool(
            profile and profile.meta.voice
        )
        faces = _list_media(identity, pid, "faces", _IMG_EXT)
        people.append({
            "person_id": pid,
            "name": name,
            "has_voice": has_voice,
            "faces": faces,
        })
    people.sort(key=lambda p: (not p["has_voice"], p["name"]))
    return people


def _has_voice_embedding(identity: Storage, pid: str) -> bool:
    d = identity.sub_storage(pid).sub_storage("embeddings")
    try:
        return d.exists(_VOICE_EMB)
    except Exception:
        return False


def _list_media(identity: Storage, pid: str, sub: str, exts: set[str]) -> list[str]:
    d = Path(identity.sub_storage(pid).sub_storage(sub).abspath())
    if not d.is_dir():
        return []
    return sorted(
        str(d / p.name) for p in d.iterdir()
        if p.is_file() and p.suffix.lower() in exts
    )


async def _poll_roster(matrix: Matrix, window: MoshiWindow) -> None:
    """周期刷新身份名册 + 视觉在场态。"""
    _log = logging.getLogger("moshi.roster")
    identity = matrix.workspace.runtime().sub_storage("identity")
    _VISION_URL = "http://127.0.0.1:8088/present"
    while True:
        try:
            people = _list_identity_people(identity)
            # 视觉在场态探测
            present_keys: set = set()
            strangers = 0
            vision_ready = False
            try:
                timeout = aiohttp.ClientTimeout(total=1.5)
                async with aiohttp.ClientSession(timeout=timeout) as sess:
                    async with sess.get(_VISION_URL) as resp:
                        if resp.status == 200:
                            data = await resp.json()
                            vision_ready = True
                            for p in data.get("present", []):
                                present_keys.add(p.get("person_id") or p.get("name", ""))
                            strangers = data.get("strangers", 0)
            except Exception:
                pass
            window.stage.roster.refresh(people)
            window.stage.roster.update_presence(present_keys, strangers, vision_ready)
        except asyncio.CancelledError:
            raise
        except Exception:
            _log.exception("roster poll error")
        await asyncio.sleep(5)


async def _run():
    app = QApplication.instance()
    window = MoshiWindow()
    window.show()

    matrix = Matrix.discover()
    app.aboutToQuit.connect(matrix.close)
    window.stage.toolbox.set_assets_root(matrix.workspace.assets().abspath())

    # 课程打包依赖：CourseResourceStorage + ResourceRegistry + assets_dir
    course_storage = await _get_course_storage(matrix)
    registry = matrix.resources()
    window.stage.toolbox.set_bundle_deps(
        course_storage, registry, matrix.workspace.assets().abspath()
    )

    def _on_stage_entered() -> None:
        signal = LifecycleSignal(kind=KIND_APP_READY).to_signal(
            "MOSHI app 已就绪。",
            hint=(
                "MOSHI 五态课堂导演系统已就绪，向用户介绍它的能力和使用方法。\n\n"
                "舞台主窗：在屏幕上展示五态（默认态/创作/AI讲/跟随讲/讨论）和各态用途，"
                "以及操作方式——对 Ghost 说话即可切换（\"备课\"/\"开始讲\"/\"讨论一下\"/\"继续讲\"）。\n"
                "周边辅点卡：铺当前可加载的剧本（见 context 中的【可加载剧本】列表），"
                "引导用户说\"加载 XX 课\"或\"开始上课\"。"
            ),
            description="moshi:ready",
            priority=Priority.NOTICE,
        )
        matrix.session.add_signal(signal)

    window.stage_entered.connect(_on_stage_entered)

    def _on_text_input(text: str) -> None:
        matrix.session.add_input_signal(
            text,
            description="moshi:text_input",
            priority=Priority.WARNING,
        )
        window.feed_slot("talk", f"你(输入): {text} ")

    window.input_bar.submitted.connect(_on_text_input)

    async def _combined(m: Matrix) -> None:
        await asyncio.gather(
            main(m, window),
            _stream_logos(m, window),
            _stream_hearing(m, window),
            _poll_apps(m, window),
            _poll_roster(m, window),
        )

    await matrix.arun(_combined)


if __name__ == "__main__":
    os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = (
        "--enable-gpu-rasterization "
        "--enable-accelerated-2d-canvas "
        "--enable-zero-copy "
        "--use-angle=metal"
    )
    _ = QApplication(sys.argv)  # qasync 通过 QApplication.instance() 复用
    qasync.run(_run())
