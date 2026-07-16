"""Moshi — show_moshi 导演 App。

五状态课堂模型：状态槽（default/authoring/narrating/following/discussing，
switch_state 切换，状态 md 注入行为纪律）与剧情槽（load_course/create_course
装载，回 default 自动卸载）两轴正交。context_messages 按状态分形投影课程内容；
指令可用性由 available 显隐矩阵按状态门控。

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
from ghoshell_moss.core.blueprint.mindflow import Priority
from ghoshell_moss.core.concepts.command import Observe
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

# 五状态课堂模型的固定状态集合（领域常量，非扫盘发现）
STATES = ("default", "authoring", "narrating", "following", "discussing")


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

    # 运行时状态：两轴正交 —— 状态槽（current_state）与剧情槽（course + current_id）
    course: Course | None = None
    current_id: str = ""  # 当前章节 id；加载即入章，无"已加载未进入"中间态
    current_state: str = "default"  # 启动即默认态
    # states 走 Storage 句柄（app 自身目录下的 states/），读取经 storage.get()，
    # 不落 pathlib。状态集合是固定领域常量（见 STATES），不扫盘枚举。
    states = matrix.cell_workspace.root().sub_storage("states")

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

    # ── context_messages ──────────────────────────────────────────────────
    #
    #   Layer 0（状态槽）   — 始终可见。当前状态纪律全文，首行【当前状态】
    #                          即状态观测点。每次现读不缓存，改纪律热生效。
    #   Layer 1（课程列表） — 始终可见。
    #   剧情内容            — 按状态分形投影（内存里有什么 ≠ 模型看见什么）：
    #     default    无（硬地面态：剧情槽本应为空）
    #     authoring  全量原文视图（磁盘字节原样，所见即所改）
    #     narrating  概况 + 详文（单章课=body 全文；遗留分章课=当前章）
    #     following  同 narrating（详文留槽，不抢戏靠纪律）
    #     discussing 概况；详文退场
    #
    #   行为指导只有两个来源：状态 md（纪律）+ 课程文本本身。章级元数据
    #   （主题/布局/时长）不注入——语义在 body 里，机制不抬结构化字段。
    #
    @channel.build.context_messages
    async def context_messages() -> list[Message]:
        messages: list[Message] = []

        # ═══ Layer 0: 状态槽 — 始终可见 ═══
        state_md = _read_state(current_state)
        # 课程观测行：让"手里没课"这个事实可见（authoring 入场条款依赖它）
        if course:
            course_line = (
                f"【当前课程】{course.name}"
                f"（{len(course.ordered_ids)}章）"
            )
        else:
            course_line = "【当前课程】无"
        messages.append(
            Message.new("moshi_state").with_content(
                f"【当前状态】{current_state}\n{course_line}\n\n{state_md}"
            )
        )

        # ═══ Layer 1: 课程列表 — 始终可见 ═══
        if available:
            lines = []
            for name, meta in available.items():
                marker = " ◀ 当前" if (course and name == course.name) else ""
                lines.append(
                    f"  {name}: {meta.title}（{meta.chapter_count}章, {meta.duration}）{marker}"
                )
            courses_str = "\n".join(lines)
        else:
            courses_str = "（无可用剧本）"
        messages.append(
            Message.new("moshi_courses").with_content(
                f"【可加载剧本】\n{courses_str}"
            )
        )

        # ═══ 剧情内容 — 按状态分形 ═══
        if course and current_state == "authoring":
            # 备课 = 原文视图（所见即所改）
            messages.append(
                Message.new("moshi_source").with_content(
                    await _source_view(storage, course.name)
                )
            )
        elif course and current_state in ("narrating", "following", "discussing"):
            # 概况（渲染视图）；单章课不渲染章节索引（唯一章无索引价值）
            overview = f"【当前剧本】{course.name} — {course.title}\n"
            if len(course.ordered_ids) > 1:
                chapters_summary = "\n".join(
                    f"  {course.chapters[i].order}. {course.chapters[i].title}"
                    for i in course.ordered_ids
                )
                overview += f"【章节索引】\n{chapters_summary}\n"
            overview += f"\n{course.knowledge}"
            messages.append(Message.new("moshi_overview").with_content(overview))

            # 详文 — discussing 态退场
            if current_state != "discussing" and current_id:
                chap = course.chapters[current_id]
                if len(course.ordered_ids) == 1:
                    # 单章课：详文注入 = body 原文，无章头装饰
                    detail = chap.content
                else:
                    # 多章课：章头一行做定位（不是行为提示），body 原文
                    detail = f"第{chap.order}章「{chap.title}」\n\n{chap.content}"
                messages.append(Message.new("moshi_chapter").with_content(detail))

        return messages

    # ── 命令 ──────────────────────────────────────────────────────────────
    #
    # 显隐矩阵（available= 硬隐藏）：指令边界是状态的定义性特征。
    # 编排性不变量沉在代码里（回 default 即卸载、建课即加载），纪律只管判断。

    @channel.build.command()
    async def switch_state(name: str) -> Observe:
        """切换课堂状态。name ∈ default / authoring / narrating / following / discussing。"""
        nonlocal current_state, course, current_id
        if name not in STATES:
            return Observe.new(f"未知状态 '{name}'。可用：{', '.join(STATES)}")
        current_state = name
        # 硬地面态不变量进代码：回默认即卸载，剧情槽必空，不靠纪律记忆
        unloaded = ""
        if name == "default" and course is not None:
            unloaded = f"课程「{course.name}」已自动卸载，"
            course = None
            current_id = ""
        # 纪律全文常驻 moshi_state 层（每轮现读），Observe 不重复回吐
        return Observe.new(
            f"已进入状态 {name}，{unloaded}本状态纪律见 moshi_state。"
        )

    @channel.build.command(available=lambda: current_state in ("default", "authoring"))
    async def load_course(name: str) -> Observe:
        """加载课程到剧情槽（已有课时直接换）。name 为可用课程列表中的课程名。"""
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
            f"已加载「{course.name}」（{len(course.ordered_ids)}章：{chaps}）。"
        )

    # ── 写通道（authoring 态专属）──────────────────────────────────────────
    #
    # 五步一体自校环：写前预检（storage 抛 CourseWriteError）→ 写 → refresh
    # → 条件 reload（被写课程 == 槽内课程才同步派生视图，翻参照不隐式动剧情槽）
    # → Observe 报告扫描结果 + 节结构（纯显示，零 ## 标题合法）。

    async def _post_write(name: str, filename: str, head: str) -> str:
        """写后自校环的 channel 半段：重扫列表 → 条件 reload → 节结构报告。"""
        nonlocal available, course, current_id
        loaded_name = course.name if course else ""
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

    @channel.build.command(available=lambda: current_state == "authoring")
    async def create_course(name: str, description: str = "") -> Observe:
        """脚手架新建课程（.meta.md + 01-all.md 格式示范占位），建后自动加载进原文视图。description 可选，备课中随时补。"""
        nonlocal available, course, current_id
        try:
            storage.create_course(name, description)
        except CourseWriteError as e:
            return Observe.new(f"未建课：{e}")
        available = await _scan_from_storage(storage)
        # 建后必然要进原文视图，编排沉进代码：脚手架落盘即装入剧情槽
        course = await _load_course(storage, name)
        current_id = course.ordered_ids[0] if course.ordered_ids else ""
        return Observe.new(
            f"已建课并加载「{name}」（.meta.md + 01-all.md 脚手架），"
            f"原文视图见 moshi_source。"
        )

    @channel.build.command(available=lambda: current_state == "authoring")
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

    @channel.build.command(available=lambda: current_state == "authoring")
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
        # 章节指令只伺候分章课（单章课对模型直接不可见），且仅 narrating 态
        return (
            current_state == "narrating"
            and course is not None
            and len(course.ordered_ids) > 1
        )

    @channel.build.command(available=_chapters_available)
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

    @channel.build.command(available=_chapters_available)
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

    # browse 子 channel：网页窗遥控器（frame 树的根在 window 手里）
    channel.import_channels(build_browse_channel(window))

    await matrix.provide_channel(channel)

    # 保持 channel 存活，直到 Matrix 关闭
    await matrix.wait_closed()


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
