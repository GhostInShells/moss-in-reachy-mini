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
from dataclasses import dataclass, field
from typing import Callable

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

from course import Course, CourseMeta, _split_frontmatter, load_course as _load_course
from src.browse_channel import build_browse_channel
from src.dock_model import derive_dock_items
from framework.resources.course import CourseResourceStorage
from ghoshell_moss.core.mindflow.command_nucleus import new_command_signal
from src.window import MoshiWindow


@dataclass
class MoshiRuntimeState:
    """跨 channel 重建存活的运行时状态。

    看门狗重建 channel 时复用同一实例，课程/章节/备课态等运行期状态不丢失。
    """

    course: Course | None = None
    current_id: str = ""
    authoring_active: bool = False
    active_glyph: str = ""
    available: dict[str, CourseMeta] = field(default_factory=dict)
    # 每次 build_moshi_channel 自增，闭包捕获后用于 _default_startup 判断：
    # id==1 首 channel：清课正常执行（显式切回 default 仍清课）；
    # id>1 看门狗重建：跳过清课保留课程。
    _startup_id: int = 0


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
            chapter_count=info.chapter_count,
            duration=info.total_duration,
            description=info.description,
        )
    return result


async def main(matrix: Matrix, window: MoshiWindow):
    """moshi 主入口：看门狗循环，provider 死亡后自动重建 channel。

    Zenoh duplex 连接在反复 clear/rebuild 后会永久断开（abort、伪造 <result>
    token 触发的 mini-abort、甚至启动时首次 rebuild 都在制造 churn）。
    _consume_proxy_event_loop 的三个 break 路径（CancelledError /
    ConnectionClosedError / event is None 静默退出）任一触发即永久死亡。

    provide_channel 返回 =  provider 已退出。看门狗在此处重新扫描课程列表、
    构建新 channel、再次 provide——课程/章节/备课态通过 MoshiRuntimeState
    穿越 channel 重建存活。
    """
    storage = await _get_course_storage(matrix)
    available = await _scan_from_storage(storage)
    # states 走 Storage 句柄（app 自身目录下的 states/），读取经 storage.get()，
    # 不落 pathlib。状态集合是固定领域常量（见状态定义），不扫盘枚举。
    states = matrix.cell_workspace.root().sub_storage("states")

    def _emit(logos: str) -> None:
        # 「不过大脑」的 command signal：直接把 CTML 投进动作环，跳过 LLM。
        # 备课态进出/切课时 pin/unpin host 通用编辑器 channel 的可编辑文件。
        matrix.session.add_signal(
            new_command_signal(logos, description="moshi:editor_pin")
        )

    _log = logging.getLogger("moshi.watchdog")
    state = MoshiRuntimeState(available=available)
    rebuild_cooldown = 2  # provider 死亡后等待秒数再重建

    while matrix.is_running():
        channel = build_moshi_channel(
            storage, state.available, states, window, _emit, runtime_state=state,
        )
        _log.info(
            "提供 moshi channel（course=%s）",
            state.course.name if state.course else "none",
        )
        try:
            await matrix.provide_channel(channel)
        except asyncio.CancelledError:
            raise
        except Exception:
            _log.exception("channel provider 意外退出，%ds 后重建", rebuild_cooldown)

        if not matrix.is_running():
            break

        _log.warning(
            "channel provider 已死（Zenoh 双工断开或 consume loop 静默退出），"
            "%ds 后重新扫描课程并重建 channel",
            rebuild_cooldown,
        )
        # 重新扫描课程列表（可能有关闭期间新建/删除的课）
        new_available = await _scan_from_storage(storage)
        # 合并：新扫描覆盖同名 key（刷新元数据），保留旧字典中没被
        # create_course 更新的条目
        state.available = {**state.available, **new_available}
        await asyncio.sleep(rebuild_cooldown)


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
    emit_signal: Callable[[str], None] = lambda logos: None,
    runtime_state: MoshiRuntimeState | None = None,
) -> Channel:
    """构建 moshi 导演 channel（五状态机 + 剧情槽 + browse 子 channel）。

    与 matrix 生命周期解耦：storage/states/window/emit_signal 由 main 注入，纯构建
    返回 channel——便于 test_channel 真链路测试（storage/states 指 tmp 目录、window
    用 fake、emit_signal 用捕获替身），无需拉起整个 GUI + Matrix。

    emit_signal 发「不过大脑」的 command signal（CTML 字符串），备课态进出/切课时用它
    pin/unpin host 通用编辑 channel 的可编辑文件；默认 no-op（构建期无 matrix）。

    runtime_state 为看门狗提供的跨重建存活状态。未传时（如测试）自动新建独立实例。
    """
    state = runtime_state or MoshiRuntimeState(available=available)
    state._startup_id += 1
    _startup_id = state._startup_id  # 闭包捕获，_default_startup 用它判是否看门狗重建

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
        return state.course.name if state.course else ""

    async def _pin_course(name: str) -> None:
        # 发一条 pin_dir 信号：把课程目录整体声明为可编辑（含日后新建的章节文件）。
        # dir 用 assets 相对路径，与 host 通用编辑 channel 的 WorkspaceFileResolver 根对齐。
        emit_signal(
            f'<editor:pin_dir name="moshi_courses/{name}" />'
        )

    async def _unpin_course(name: str) -> None:
        # 按目录名精确 unpin 该课程——通用 channel 的可编辑集是所有来源共享的单一
        # 注册表，绝不发空名 unpin（那会清掉别的来源 pin 的范围）。unpin 认目录名。
        emit_signal(f'<editor:unpin name="moshi_courses/{name}" />')

    # ── 状态铭文（人面观测点，与 AI 侧 <states> 块/【当前课程】行同源）──────
    #
    # 状态轴：五态各挂一个 startup 钩子（框架 switch_state 入场即触发，
    # default 启动自动切入也触发——初始铭文免特判；同名切换框架 no-op 天然幂等）。
    # 剧情轴：课程名变化不切态，load/unload 处另行刷新。

    def _refresh_glyph() -> None:
        # default 不在 STATE_GLYPHS 中 → 空态名：无内容时整枚隐藏，挂内容时只显标题
        window.set_state_glyph(
            STATE_GLYPHS.get(state.active_glyph, ""),
            state.course.name if state.course else "",
        )

    def _glyph_hook(state_name: str):
        async def _on_enter() -> None:
            state.active_glyph = state_name
            _refresh_glyph()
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
        if state.course:
            course_line = f"【当前课程】{_course_name()}（{len(state.course.ordered_ids)}章）"
        else:
            course_line = "【当前课程】无"
        if state.available:
            lines = []
            for name, meta in state.available.items():
                marker = " ◀ 当前" if (state.course and name == _course_name()) else ""
                desc = f" — {meta.description}" if meta.description else ""
                lines.append(
                    f"  {name}（{meta.chapter_count}章, {meta.duration}）{marker}{desc}"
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

    async def _overview() -> Message:
        # 概况（渲染视图）：name 即展示名，knowledge 从 _load_course 加载。
        # 单章课不渲染章节索引（唯一章无索引价值）。
        if not state.course:
            return Message.new("moshi_overview").with_content("（未加载课程）")
        overview = f"【当前剧本】{state.course.name}\n"
        if len(state.course.ordered_ids) > 1:
            chapters_summary = "\n".join(
                f"  {state.course.chapters[i].order}. {state.course.chapters[i].title}"
                for i in state.course.ordered_ids
            )
            overview += f"【章节索引】\n{chapters_summary}\n"
        overview += f"\n{state.course.knowledge}"
        return Message.new("moshi_overview").with_content(overview)

    async def _detail() -> Message | None:
        if not state.current_id:
            return None
        chap = state.course.chapters[state.current_id]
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
        if len(state.course.ordered_ids) == 1:
            detail = body.strip()
        else:
            detail = f"第{chap.order}章「{chap.title}」\n\n{body.strip()}"
        return Message.new("moshi_chapter").with_content(detail)

    async def _lecture_ctx(state_name: str, with_detail: bool) -> list[Message]:
        msgs = [_discipline(state_name)]
        if state.course:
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
        # edit_file 前仍需 read_file 取磁盘原文——context 注入供阅读决策，
        # SEARCH 段逐字对齐以 editor:read_file 返回值为准。
        msgs = [_discipline("authoring")]
        if state.course:
            msgs.append(await _overview())
            if (d := await _detail()) is not None:
                msgs.append(d)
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
        if name not in state.available:
            opts = ", ".join(state.available.keys())
            return Observe.new(f"未知课程 '{name}'。可用：{opts}")

        # 备课态在场时切课要干净：先按旧课名 unpin 旧文件（course 尚未重绑），
        # 再加载新课并 pin 新文件。非备课态不动 pin（可编辑范围只在备课态声明）。
        if state.authoring_active and state.course:
            await _unpin_course(_course_name())

        # 标准路径：通过 ResourceStorage 加载（非直接文件读取）
        state.course = await _load_course(storage, name)
        # 加载一步到位：直接入首章，无"已加载未进入"中间态（概述台阶已取消）
        state.current_id = state.course.ordered_ids[0] if state.course.ordered_ids else ""
        if state.authoring_active:
            await _pin_course(_course_name())
        _refresh_glyph()  # 剧情轴变动不切态，铭文课程半边在此刷新
        chaps = " → ".join(state.course.ordered_ids)
        return Observe.new(
            f"已加载「{state.course.name}」（{len(state.course.ordered_ids)}章：{chaps}）。"
        )

    # authoring 态同样可 load（翻参照）——二次注册同一函数
    authoring_state.command()(load_course)

    async def create_course(name: str, description: str = "") -> Observe:
        """新建课程（脚手架建课：目录 + COURSE.md + 01-all.md），落盘即自动加载。

        name 为课程名（磁盘目录名），description 为可选的课程简介（建课时不必硬造，
        备完再补）。建课是 course 领域脚手架，与逐字编辑分离；
        备课态在场时新课目录自动 pin，可直接编辑无需再 pin。
        """
        storage.create_course(name, description)
        state.available = await _scan_from_storage(storage)
        # 新课自动进剧情槽（建后 load_course 编排消失）
        state.course = await _load_course(storage, name)
        state.current_id = state.course.ordered_ids[0] if state.course.ordered_ids else ""
        if state.authoring_active:
            await _pin_course(name)
        _refresh_glyph()
        return Observe.new(
            f"已建课「{name}」并加载（{len(state.course.ordered_ids)}章）。"
            f"进备课态后 write/edit 章节文件充实剧本。"
        )

    # 建课在默认态与备课态皆可发起（备课态建完即 pin，可直接编辑）
    default_state.command()(create_course)
    authoring_state.command()(create_course)

    @default_state.startup
    async def _default_startup() -> None:
        """进入默认态时清课（"硬地面态"不变量：default 不挂课）。

        _startup_id > 1 表示看门狗重建 channel——跳过清课，课程穿越重建存活。
        _startup_id == 1（首 channel 或测试单实例）时，正常清课：
        首次启动 course=None 为空操作，显式 switch 回 default 则清除。
        """
        if _startup_id > 1:
            # 看门狗重建的 channel：保留课程状态
            return
        if state.course:
            state.course = None
            state.current_id = ""
            _refresh_glyph()

    # ── 备课态可编辑范围（authoring 态生命周期钩子）────────────────────────
    #
    # 写/改/建文件全走 host 进程的通用编辑器 channel（editor）。moshi 只负责在
    # 进出备课态时发「不过大脑」的 command signal 声明可编辑范围：进态 pin 当前课
    # 全部文件、退态 unpin 清空。编辑机制（read/write_file/edit_file/create_file、
    # SEARCH/REPLACE、节结构报告）闭合在通用 channel 内部，本 app 不再持有。

    @authoring_state.startup
    async def _authoring_startup() -> None:
        state.authoring_active = True
        if state.course:
            await _pin_course(_course_name())

    @authoring_state.close
    async def _authoring_close() -> None:
        state.authoring_active = False
        if state.course:
            await _unpin_course(_course_name())

    def _chapters_available() -> bool:
        # 章节指令只伺候分章课（单章课对模型直接不可见）；narrating 归属由命令挂载保证
        return state.course is not None and len(state.course.ordered_ids) > 1

    @narrating_state.command(available=_chapters_available)
    async def next_chapter() -> Observe:
        """推进到下一章。"""
        if not state.course:
            return Observe.new("尚未加载课程。请先 load_course。")
        if not state.course.ordered_ids:
            return Observe.new("课程无章节。")
        if not state.current_id:
            state.current_id = state.course.ordered_ids[0]
        else:
            idx = state.course.ordered_ids.index(state.current_id)
            if idx + 1 >= len(state.course.ordered_ids):
                return Observe.new("已是最后一章。自然结束，不要再推进。")
            state.current_id = state.course.ordered_ids[idx + 1]
        chap = state.course.chapters[state.current_id]
        return Observe.new(f"已进入第{chap.order}章「{chap.title}」。")

    @narrating_state.command(available=_chapters_available)
    async def jump_chapter(id: str) -> Observe:
        """跳转到指定章节。id 为章节标识符。"""
        if not state.course:
            return Observe.new("尚未加载课程。请先 load_course。")
        if id not in state.course.chapters:
            opts = ", ".join(state.course.ordered_ids)
            return Observe.new(f"未知章节 '{id}'。可用：{opts}")
        state.current_id = id
        chap = state.course.chapters[id]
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
