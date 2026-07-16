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
import sys

import qasync
from PySide6.QtWidgets import QApplication
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.channel_builder import new_channel
from ghoshell_moss.core.blueprint.states_channel import new_channel_state
from ghoshell_moss.core.blueprint.mindflow import Priority
from ghoshell_moss.core.concepts.channel import Channel
from ghoshell_moss.core.concepts.command import Observe
from ghoshell_moss.contracts import Storage
from ghoshell_moss.message import Message
from ghoshell_moss.topics.audio import SpeechTopic

from course import Course, CourseMeta, load_course as _load_course
from src.browse_channel import build_browse_channel
from src.dock_model import derive_dock_items
from framework.resources.course import (
    CourseResourceStorage,
    CourseWriteError,
    match_sections,
    parse_search_replace_block,
    section_titles,
)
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
    storage = CourseResourceStorage(course_storage)
    storage.scan()
    return storage


async def _stream_logos(matrix: Matrix, window: MoshiWindow) -> None:
    """后台消费 Ghost logos 流，喂入字幕条与 logos 席位。"""
    _log = logging.getLogger("moshi.logos")
    try:
        session = matrix.session
        sid = session.session_id
        key = session.stream_key_expr(f"logos/{sid}")
        window.subtitle.set_status(f"session: {sid[:12]}... | key: ...{key[-40:]}")
        async for delta in session.get_logos():
            window.subtitle.append_text(delta)
            window.feed_slot("logos", delta)
            window.subtitle.set_status("")  # 收到数据后清掉状态
    except asyncio.CancelledError:
        pass
    except Exception:
        _log.exception("logos stream error")
        window.subtitle.set_status("logos stream error")


async def _stream_speech(matrix: Matrix, window: MoshiWindow) -> None:
    """后台订阅 SpeechTopic，把人声转写喂入 voice 席位。

    ghost role 忽略——Ghost 输出已由 logos 流承载，避免双显。
    """
    _log = logging.getLogger("moshi.speech")
    try:
        subscriber = matrix.session.topics.subscribe_model(SpeechTopic)
        async with subscriber:
            while True:
                topic = await subscriber.poll_model()
                if topic is None or not topic.text:
                    continue
                if topic.role and topic.role != "human":
                    continue
                prefix = f"{topic.speaker_name}: " if topic.speaker_name else ""
                window.feed_slot("voice", f"{prefix}{topic.text} ")
    except asyncio.CancelledError:
        pass
    except Exception:
        _log.exception("speech topic stream error")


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
            title=info.title,
            chapter_count=info.chapter_count,
            duration=info.total_duration,
        )
    return result


async def _source_view(storage: CourseResourceStorage, name: str) -> str:
    """备课态全量原文视图：课程全部文件的磁盘原文（所见即所改）。

    edit 的 old_text 必须与磁盘字节逐字一致，故注入原文而非渲染视图。
    """
    infos = await storage.list_infos()
    mine = [i for i in infos if i.course_name == name]
    metas = [i for i in mine if not i.chapter_id]
    chaps = sorted((i for i in mine if i.chapter_id), key=lambda i: i.order)
    blocks = []
    for info in metas + chaps:
        filename = ".meta.md" if not info.chapter_id else info.path.split("/", 1)[1]
        item = await storage.get(info.path)
        raw = await item.get() if item else ""
        blocks.append(f"───── {filename} ─────\n{raw}")
    return (
        f"【原文视图】课程「{name}」全部文件的磁盘原文（所见即所改）：\n\n"
        + "\n\n".join(blocks)
    )


async def main(matrix: Matrix, window: MoshiWindow):
    storage = await _get_course_storage(matrix)
    available = await _scan_from_storage(storage)
    # states 走 Storage 句柄（app 自身目录下的 states/），读取经 storage.get()，
    # 不落 pathlib。状态集合是固定领域常量（见状态定义），不扫盘枚举。
    states = matrix.cell_workspace.root().sub_storage("states")

    channel = build_moshi_channel(storage, available, states, window)
    await matrix.provide_channel(channel)

    # 保持 channel 存活，直到 Matrix 关闭
    await matrix.wait_closed()


def build_moshi_channel(
    storage: CourseResourceStorage,
    available: dict[str, CourseMeta],
    states: Storage,
    window: MoshiWindow,
) -> Channel:
    """构建 moshi 导演 channel（五状态机 + 剧情槽 + browse 子 channel）。

    与 matrix 生命周期解耦：storage/states/window 由 main 注入，纯构建返回
    channel——便于 test_channel 真链路测试（storage/states 指 tmp 目录、
    window 用 fake），无需拉起整个 GUI + Matrix。
    """
    # 运行时状态：剧情槽（course + current_id）由闭包共享；状态槽由框架 with_state 承载
    course: Course | None = None
    current_id: str = ""  # 当前章节 id；加载即入章，无"已加载未进入"中间态

    def _read_state(name: str) -> str:
        if not states.exists(f"{name}.md"):
            return ""
        return states.get(f"{name}.md").decode("utf-8")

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
        "authoring", "全量原文视图，共创（大纲+详文），边改边讲/切态试讲"
    )
    narrating_state = new_channel_state(
        "narrating", "AI 是节拍器，按大纲逐行讲＋渲染；含气闸条款"
    )
    following_state = new_channel_state(
        "following", "人是节拍器，AI 零发声只渲染；含委托应答条款"
    )
    discussing_state = new_channel_state(
        "discussing", "课程暂停，答问展开，拓展内容唯此可见，防剧透"
    )

    def _course_name() -> str:
        return _current_course_name(course, available) if course else ""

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
                lines.append(
                    f"  {name}: {meta.title}（{meta.chapter_count}章, {meta.duration}）{marker}"
                )
            courses_str = "\n".join(lines)
        else:
            courses_str = "（无可用剧本）"
        return [
            Message.new("moshi_courses").with_content(
                f"{course_line}\n\n【可加载剧本】\n{courses_str}"
            )
        ]

    # ── 剧情投影助手（状态 context 复用）──
    def _discipline(name: str) -> Message:
        return Message.new("moshi_state", name=name).with_content(_read_state(name))

    def _overview() -> Message:
        # 概况（渲染视图）；单章课不渲染章节索引（唯一章无索引价值）
        overview = f"【当前剧本】{course.title}\n"
        if len(course.ordered_ids) > 1:
            chapters_summary = "\n".join(
                f"  {course.chapters[i].order}. {course.chapters[i].title}"
                for i in course.ordered_ids
            )
            overview += f"【章节索引】\n{chapters_summary}\n"
        overview += f"\n{course.knowledge}"
        return Message.new("moshi_overview").with_content(overview)

    def _detail() -> Message | None:
        if not current_id:
            return None
        chap = course.chapters[current_id]
        if len(course.ordered_ids) == 1:
            detail = chap.content  # 单章课：body 原文，无章头装饰
        else:
            detail = f"第{chap.order}章「{chap.title}」\n\n{chap.content}"
        return Message.new("moshi_chapter").with_content(detail)

    async def _lecture_ctx(state_name: str, with_detail: bool) -> list[Message]:
        msgs = [_discipline(state_name)]
        if course:
            msgs.append(_overview())
            if with_detail and (d := _detail()) is not None:
                msgs.append(d)
        return msgs

    @default_state.context_messages
    async def _default_ctx() -> list[Message]:
        return [_discipline("default")]

    @authoring_state.context_messages
    async def _authoring_ctx() -> list[Message]:
        msgs = [_discipline("authoring")]
        if course:
            msgs.append(
                Message.new("moshi_source").with_content(
                    await _source_view(storage, _course_name())
                )
            )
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

    @default_state.command()
    async def load_course(name: str) -> Observe:
        """加载指定课程到剧情槽。name 为可用课程列表中的课程名。"""
        nonlocal course, current_id
        if name not in available:
            opts = ", ".join(available.keys())
            return Observe.new(f"未知课程 '{name}'。可用：{opts}")

        # 标准路径：通过 ResourceStorage 加载（非直接文件读取）
        course = await _load_course(storage, name)
        # 加载一步到位：直接入首章，无"已加载未进入"中间态（概述台阶已取消）
        current_id = course.ordered_ids[0] if course.ordered_ids else ""
        chaps = " → ".join(course.ordered_ids)
        return Observe.new(
            f"已加载「{course.title}」（{len(course.ordered_ids)}章：{chaps}）。"
        )

    # authoring 态同样可 load（翻参照）——二次注册同一函数
    authoring_state.command()(load_course)

    @default_state.command()
    async def unload_course() -> Observe:
        """卸载当前课程（课程文件在磁盘，不会丢失）。"""
        nonlocal course, current_id
        if course is None:
            return Observe.new("剧情槽已空。")
        title = course.title
        course = None
        current_id = ""
        return Observe.new(f"已卸载「{title}」，剧情槽空。")

    # ── 写通道（authoring 态专属）──────────────────────────────────────────
    #
    # 五步一体自校环：写前预检（storage 抛 CourseWriteError）→ 写 → refresh
    # → 条件 reload（被写课程 == 槽内课程才同步派生视图，翻参照不隐式动剧情槽）
    # → Observe 报告扫描结果 + 节结构（纯显示，零 ## 标题合法）。

    async def _post_write(name: str, filename: str, head: str) -> str:
        """写后自校环的 channel 半段：重扫列表 → 条件 reload → 节结构报告。"""
        nonlocal available, course, current_id
        loaded_name = _current_course_name(course, available) if course else ""
        available = await _scan_from_storage(storage)
        # 索引消失显式警告（预检拦不住人手改坏磁盘的兜底场景），不许静默
        path_key = f"{name}/_meta" if filename == ".meta.md" else f"{name}/{filename}"
        if await storage.get(path_key) is None:
            return (
                f"{head} 警告：{filename} 已从索引消失，"
                "请检查 `---` 分隔与 frontmatter。"
            )
        if loaded_name == name:
            course = await _load_course(storage, name)
            if current_id not in course.chapters:
                current_id = course.ordered_ids[0] if course.ordered_ids else ""
        struct = ""
        if filename != ".meta.md":
            titles = section_titles(storage.read_file(name, filename))
            if titles:
                struct = "，节结构：" + " → ".join(titles)
        return f"{head}重扫：课程有效{struct}。"

    @authoring_state.command()
    async def create_course(name: str, description: str) -> Observe:
        """脚手架新建课程（.meta.md + 01-all.md 格式示范占位）。建后 load_course 进原文视图再写。"""
        nonlocal available
        try:
            storage.create_course(name, description)
        except CourseWriteError as e:
            return Observe.new(f"未建课：{e}")
        available = await _scan_from_storage(storage)
        return Observe.new(
            f"已建课「{name}」（.meta.md + 01-all.md 脚手架，description 带草稿标记"
            f"【备课中】，备完 edit 去掉）。请 load_course 进入原文视图。"
        )

    @authoring_state.command()
    async def write_course_file(course_name: str, filename: str, *, text__: str = "") -> Observe:
        """整写课程文件，text__ 为磁盘全文（一个字节不差）。文件不存在或大半推翻用 write；改一处用 edit。"""
        target_exists = True
        try:
            storage.read_file(course_name, filename)
        except CourseWriteError:
            target_exists = False
        try:
            storage.write_file(course_name, filename, text__)
        except CourseWriteError as e:
            return Observe.new(f"未写入：{e}")
        head = f"已写入 {course_name}/{filename}（{'覆盖' if target_exists else '新建'}）。"
        return Observe.new(await _post_write(course_name, filename, head))

    @authoring_state.command()
    async def edit_course_file(course_name: str, filename: str, *, text__: str = "") -> Observe:
        """局部修改课程文件。text__ 内为 SEARCH/REPLACE 块（一次一处，不做批量）。
        SEARCH/REPLACE 标记含 <，必须用 CDATA 包裹：:

          <![CDATA[
          <<<<<<< SEARCH
          原文（从原文视图逐字复制，含空行与标点）
          =======
          新文（逐字）
          >>>>>>> REPLACE
          ]]>

        插入 = SEARCH 段为锚点、REPLACE 段 = 锚点 + 新内容；删除 = REPLACE 段为空。
        标记不成对 / SEARCH 空 / 正文含标记均显式报错并附修复指引，不会静默损坏。
        若 SEARCH 段在多节出现（如（待填）占位），多带前后各一行使其唯一。
        """
        if not text__:
            return Observe.new("未修改：text__ 不能为空。")
        try:
            old_text, new_text = parse_search_replace_block(text__)
        except CourseWriteError as e:
            return Observe.new(f"SEARCH/REPLACE 格式错误：{e}")
        try:
            text = storage.read_file(course_name, filename)
        except CourseWriteError as e:
            return Observe.new(f"未修改：{e}")
        hits = match_sections(text, old_text)
        if not hits:
            return Observe.new(
                f"old_text 在 {filename} 中找到 0 处。请对照 context 中的原文视图"
                "逐字复制（注意空行、全角/半角标点），勿凭记忆转述。"
            )
        if len(hits) > 1:
            loc = "、".join(f"## {t}" if t != "文首" else t for t in hits)
            return Observe.new(
                f"old_text 出现 {len(hits)} 处（位于：{loc}）。"
                "请扩大引用范围（多带前后各一行）使其唯一。"
            )
        try:
            storage.write_file(course_name, filename, text.replace(old_text, new_text, 1))
        except CourseWriteError as e:
            return Observe.new(f"未修改：{e}")
        where = f"（## {hits[0]}）" if hits[0] != "文首" else ""
        return Observe.new(await _post_write(course_name, filename, f"已改 1 处{where}。"))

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

    return channel


def _current_course_name(course: Course, available: dict[str, CourseMeta]) -> str:
    """反向查找当前加载的课程名（从 available 中匹配 title）。"""
    for name, meta in available.items():
        if meta.title == course.title:
            return name
    return ""


async def _run():
    app = QApplication.instance()
    window = MoshiWindow()
    window.show()
    window.subtitle.hide()

    matrix = Matrix.discover()
    app.aboutToQuit.connect(matrix.close)
    window.stage.toolbox.set_assets_root(matrix.workspace.assets().abspath())

    def _on_text_input(text: str) -> None:
        matrix.session.add_input_signal(
            text,
            description="moshi:text_input",
            priority=Priority.WARNING,
        )
        window.feed_slot("voice", f"你(输入): {text} ")

    window.input_bar.submitted.connect(_on_text_input)

    async def _combined(m: Matrix) -> None:
        await asyncio.gather(
            main(m, window),
            _stream_logos(m, window),
            _stream_speech(m, window),
            _poll_apps(m, window),
        )

    await matrix.arun(_combined)


if __name__ == "__main__":
    _ = QApplication(sys.argv)  # qasync 通过 QApplication.instance() 复用
    qasync.run(_run())
