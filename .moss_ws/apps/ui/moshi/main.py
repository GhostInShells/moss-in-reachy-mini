"""Moshi — show_moshi 导演 App。

四状态 course 模型：状态槽由框架 StatefulChannel 承载（with_state 四态 +
内建 switch_state），激活状态的 context 注入行为纪律（状态 md）并按状态
分形投影 course 内容，专属命令随状态并入/移出；course 槽（load_course，
course 内容）挂 main context，两轴正交。

course 数据通过标准 MOSS 资源体系（moshi-course scheme）管理：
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
from ghoshell_moss.core.blueprint.mindflow import Priority
from framework.mindflow.lifecycle_nucleus import LifecycleSignal, KIND_APP_READY
from ghoshell_moss.contracts import Storage
from framework.identity import PersonRegistry, ProfileStore
from framework.topics.hearing import HearingTopic

from framework.resources.course import CourseMetaTemplateConfig, CourseResourceStorage
from src.dock_model import derive_dock_items
from moshi import Moshi
from src.window import MoshiWindow


async def _get_course_storage(matrix: Matrix) -> CourseResourceStorage:
    """构造 CourseResourceStorage 实例（创作写通道的直接后端）。

    走 audio_importer 范式：直接构造。ResourceRegistry 只路由 locator→ResourceItem
    （读路径），不交回具体 storage 实例；且 storage 只进 registry、不进 IoC 容器
    （见 ResourceStorageFactoryBootstrapper），force_fetch 拿不到。加上 app 是独立
    进程独立容器，host 侧注册也不在本进程。故 app 直接构造——与 host 注册的 storage
    指向同一批磁盘 course 文件（workspace.assets() host/app 共享），只是各持一个句柄。
    """
    disk_root = matrix.workspace.assets().sub_storage("moshi_courses")
    template_storage = matrix.cell_workspace.root().sub_storage("templates")
    template_version = matrix.query_config(CourseMetaTemplateConfig).version
    return CourseResourceStorage(
        disk_root, template_storage=template_storage, template_version=template_version
    )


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


async def main(matrix: Matrix, window: MoshiWindow):
    course_storage = await _get_course_storage(matrix)
    root = matrix.cell_workspace.root()
    state_storage = root.sub_storage("states")
    config_storage = root.sub_storage("config")

    moshi = Moshi(
        course_storage, state_storage, window, config_storage,
        logger=matrix.logger, resource_registry=matrix.resources(),
    )
    await moshi.start()
    channel = await moshi.as_channel()
    await matrix.provide_channel(channel)
    await matrix.wait_closed()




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

    # course 打包依赖：CourseResourceStorage + ResourceRegistry + assets_dir
    course_storage = await _get_course_storage(matrix)
    registry = matrix.resources()
    window.stage.toolbox.set_bundle_deps(
        course_storage, registry, matrix.workspace.assets().abspath()
    )

    def _on_stage_entered() -> None:
        signal = LifecycleSignal(kind=KIND_APP_READY).to_signal(
            "MOSHI app 已就绪。",
            hint=(
                "MOSHI course 导演系统已就绪。\n\n"
                "注意：app 刚完成启动，屏幕是空的。history 里出现过的渲染画面都已随重启"
                "清空——不存在\"已经在屏上\"的内容，本轮必须重新发渲染命令；"
                "屏幕已是空白，不需要 clear_* 清屏。\n\n"
                "本轮铺开欢迎页（你是欢迎页管家，不讲课）：\n"
                "  1. 素材快照 2~3 张图最先推（从 <resource_bucket> 的 pil-image locator 选，"
                "不搜索、不生成，主题多样，只作边缘小窗）\n"
                "  2. 自我介绍文本窗：MOSHI 是什么、能做什么（讲课/创作/讨论/展示素材），2~3 句\n"
                "  3. 能力地图 diagram：根节点 MOSHI，展开创作/AI讲/跟随/讨论四分支，"
                "标注用途与切换口令，注明对 Ghost 说话即可切换\n"
                "  4. course 列表文本窗：列出 moshi_courses 全部 course 名与简介，一个不漏\n"
                "全部上齐后把能力地图设为主位、图片留在边缘小窗。\n"
                "铺完用一句话收尾，引导用户按口令招呼你。"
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
