"""Home 主布局 —— 心核 + 三维应用光环 + 毛玻璃多窗口。

空间模型:
- 心核(canvas 球体)永远在最底层呼吸,随 orb_mood 变换颜色与形态;
  有焦点窗口时缩小退后,成为毛玻璃背后活着的背景。
- 无焦点时,panes 以三维倾斜轨道环绕心核公转(icon-only,悬停浮出标签);
  轨道有两条:内环正转、外环反向公转且反向倾斜(ring 字段决定归属):
  转到后侧的图标缩小、变暗、轻微失焦,但轨道纵向半径大于球体投影半径,
  几何上从球的上缘外侧经过,永远不被真正遮挡,随时可点。
  canvas 里画同参数的椭圆轨道线,后段被球体遮住、前段明亮——3D 感由轨道线承担。
- 有焦点时,焦点窗以毛玻璃大窗居于屏幕正中(与心核同心),
  其余内容实例成为辅点小窗,环绕焦点窗按「槽位 + 种子抖动」散布——
  永不重叠、带缓慢漂浮,同一实例的位置稳定(空间记忆)。

内容模型(内容即实例):
- 每类内容一个列表字段(texts / images / videos / web_urls),
  列表的每个元素就是一个可聚焦的窗口实例,同类内容可开任意多个。
- focus 取值:"kind:index" 指向某个内容实例;裸 id 表示该类型空窗或
  自定义 shell pane;"" 为全景。
- 轨道图标仍是类型级(4 个 + 自定义),角标显示实例数量,
  点击聚焦该类型最新实例。

注意力模型(一个指针 + 一条推导):
- focus 是唯一存储的注意力状态;辅点由「所有内容实例 − 焦点」推导。
- 内容冒头:新内容实例到达(Append)即成为焦点——最新即主窗,无论当前焦点在哪;
  实例被删除后焦点自动钳到同类末尾或清空 —— 均由 apply_event 覆写实现。
- 用户点击与 AI 命令共用同一条事件总线,AI 看到的快照与用户操作始终一致。

AI 向的使用说明维护在同目录 LAYOUT.md(正文注入模型上下文),本文件的
docstring 只面向开发者。
"""

import asyncio
import logging
from pathlib import Path

import reflex as rx
from PIL import Image

from viewkit.events import AppendEvent, EventModel, ReplaceEvent, SetEvent, VideoLocator
from viewkit.helpers.folder_scan import FolderEntry, FolderView, diff_folder, scan_folder
from viewkit.helpers.mixin import LayoutMixin
from viewkit.layouts.home.components import focus_area, orbit, topbar, web_layer
from viewkit.layouts.home.panes import (
    CONTENT_FIELD_PANES,
    DEFAULT_PANES,
    PANE_CONTENT_FIELDS,
    WEB_BLOCKED_PREFIX,
    AuxItem,
    ChipView,
    PaneSpec,
    WebSlot,
)
from viewkit.layouts.home.webembed import frame_block_reason
from viewkit.runtime.bus import QUEUE

logger = logging.getLogger(__name__)

_ASSETS = Path(__file__).parent
# 心核动画 JS 与样式:真文件便于高亮/lint/diff。改 orb.js 必须递增其内的 VER。
_ORB_JS = (_ASSETS / "orb.js").read_text(encoding="utf-8")
_HOME_CSS = (_ASSETS / "home.css").read_text(encoding="utf-8")


# 注入方式:不用 rx.script —— 它经 react-helmet 且 defer=True,head 变更在
# rAF 回调里提交;QtWebEngine 隐藏页(MOSHI 壳后台预热)挂起 rAF,脚本会
# 永远进不了 <head>。这里用 defer=False 的 Helmet 强制同步提交。
class _HelmetSync(rx.Component):
    library = "react-helmet@6.1.0"
    tag = "Helmet"

    defer: rx.Var[bool]


async def _probe_web_embed(url: str) -> None:
    """异步后置探测:站点拒绝内嵌(X-Frame-Options/CSP)时,把 web_urls 中的
    URL 原地替换为 blocked:// 标记。值寻址(ReplaceEvent),不受索引漂移影响;
    窗口先开(loading 蒙层下),确认拒嵌后前端换渲染拒嵌卡片。"""
    reason = await frame_block_reason(url)
    if reason:
        logger.info("web embed blocked: %s (%s)", url, reason)
        QUEUE.put_nowait(ReplaceEvent(
            field="web_urls", old=url, new=WEB_BLOCKED_PREFIX + url,
        ))


class OrbMoodMixin(rx.State, mixin=True):
    """心核状态 mixin —— 刻意不写在 HomeLayout 的 annotations 里。

    event_generator.build() 和 LayoutSnapshot 都按
    layout State 的 __annotations__ 扫描字段;mixin 字段不进子类
    annotations,因此 orb_mood 不生成 AI 命令、不进状态快照,
    对模型完全不可见。状态切换由运行时(Topic 原生)驱动。
    """

    # 心核状态:idle / listening / thinking / speaking / executing,未知值回退 idle
    orb_mood: str = "idle"


class FolderViewMixin(rx.State, mixin=True):
    """文件夹条目视图 mixin —— 与 OrbMoodMixin 同款的 AI 隐身模式。

    mixin 字段不进 HomeLayout 的 __annotations__,因此 folder_views
    不生成 AI 命令、不进状态快照:AI 面只有路径列表 folders,
    条目与 diff 状态是纯渲染数据,由 layout_poller 周期驱动。
    """

    # path → 最新 FolderView(含条目 diff 状态),整体重赋值触发前端更新
    folder_views: dict[str, FolderView] = {}


class HomeLayout(rx.ComponentState, OrbMoodMixin, FolderViewMixin, LayoutMixin):
    """Home 主布局(内容即实例:每个列表元素 = 一个可聚焦窗口,同类可开多个)。

    AI 向使用说明见同目录 LAYOUT.md;字段命令面由 event_generator 按
    annotations 自动生成。
    """

    # 注意力:focus 是唯一存储的注意力状态,辅点由内容推导
    focus: str = ""

    # 面板类型注册表(可运行时增删)
    panes: list[PaneSpec] = DEFAULT_PANES

    # 内容实例列表:每个元素 = 一个窗口
    texts: list[str] = []
    images: list[Image.Image] = []
    videos: list[VideoLocator] = []
    web_urls: list[str] = []
    folders: list[str] = []

    # 倒计时:"秒" 或 "秒:标签"(如 "300:泡面");前端 deadline 制走字,归零脉冲
    timer: str = ""

    @classmethod
    def name(cls) -> str:
        return "home"

    # ── 后端辅助(不进前端)──
    def _parse_focus(self) -> tuple[str, int]:
        """focus → (kind, index);非实例焦点 index 为 -1。"""
        kind, sep, idx = self.focus.partition(":")
        if sep:
            try:
                return kind, int(idx)
            except ValueError:
                return kind, -1
        return kind, -1

    def _count_for(self, pane_id: str) -> int:
        field = PANE_CONTENT_FIELDS.get(pane_id)
        if not field:
            return 0
        val = getattr(self, field, None)
        return len(val) if isinstance(val, list) else 0

    # ── 推导(不存储)──
    # 动态 getattr 让自动依赖追踪失明,所有内容字段须显式声明 deps
    @rx.var(deps=["focus"])
    def focus_kind(self) -> str:
        return self._parse_focus()[0]

    @rx.var(deps=["focus"])
    def focus_index(self) -> int:
        return self._parse_focus()[1]

    @rx.var(deps=["focus", "panes"])
    def focus_pane_kind(self) -> str:
        """焦点渲染分发键:裸 id 焦点按 panes 注册表解析 kind,查不到回退原值。"""
        kind = self._parse_focus()[0]
        return next((p.kind for p in self.panes if p.id == kind), kind)

    @rx.var(deps=["focus", "panes"])
    def focus_panel_url(self) -> str:
        """panel 面板 iframe 源:PaneSpec 默认值即服务发现(app 自带面板)。"""
        kind = self._parse_focus()[0]
        return next((p.url for p in self.panes if p.id == kind), "")

    @rx.var(deps=["focus", "texts"])
    def focus_text(self) -> str:
        kind, idx = self._parse_focus()
        if kind == "text" and 0 <= idx < len(self.texts):
            return self.texts[idx]
        return ""

    @rx.var(deps=["focus", "videos"])
    def focus_video(self) -> str:
        kind, idx = self._parse_focus()
        if kind == "video" and 0 <= idx < len(self.videos):
            return self.videos[idx]
        return ""

    @rx.var(deps=["focus", "web_urls"])
    def focus_web(self) -> str:
        kind, idx = self._parse_focus()
        if kind == "web" and 0 <= idx < len(self.web_urls):
            return self.web_urls[idx].removeprefix(WEB_BLOCKED_PREFIX)
        return ""

    @rx.var(deps=["focus", "web_urls"])
    def focus_web_blocked(self) -> bool:
        kind, idx = self._parse_focus()
        if kind == "web" and 0 <= idx < len(self.web_urls):
            return self.web_urls[idx].startswith(WEB_BLOCKED_PREFIX)
        return False

    # ── 常驻 web iframe 层(seat 模式)──
    # iframe 永不卸载/换父(那是仅有的两个浏览器重载触发点):焦点窗/辅点卡只
    # 渲染空座位,iframe 全部住在常驻层里,由 orb.js 每帧贴到座位几何上。
    def _web_slots(self) -> list[WebSlot]:
        return [
            WebSlot(index=i, url=u.removeprefix(WEB_BLOCKED_PREFIX))
            for i, u in enumerate(self.web_urls)
        ]

    @rx.var(deps=["web_urls"])
    def web_slots(self) -> list[WebSlot]:
        """常驻层数据源:src 恒为真实 URL,拒嵌标记替换不改 src、不重载。"""
        return self._web_slots()

    # FolderView 整体作 var 会撞 Reflex ObjectVar 的 .entries() 方法
    # (属性访问返回 bound method 而非字段),拆成三个标量/列表 var
    def _focus_folder_view(self) -> FolderView:
        kind, idx = self._parse_focus()
        if kind == "folder" and 0 <= idx < len(self.folders):
            path = self.folders[idx]
            return self.folder_views.get(path) or FolderView(path=path)
        return FolderView(path="")

    @rx.var(deps=["focus", "folders"])
    def focus_folder_path(self) -> str:
        return self._focus_folder_view().path

    @rx.var(deps=["focus", "folders", "folder_views"])
    def focus_folder_missing(self) -> bool:
        return self._focus_folder_view().missing

    @rx.var(deps=["focus", "folders", "folder_views"])
    def focus_folder_entries(self) -> list[FolderEntry]:
        return self._focus_folder_view().entries

    @rx.var(deps=["panes", "texts", "images", "videos", "web_urls", "folders"])
    def chips_view(self) -> list[ChipView]:
        """轨道图标数据源:类型 + 实例数量角标。"""
        return [
            ChipView(
                id=p.id, label=p.label, icon=p.icon, kind=p.kind, ring=p.ring,
                count=self._count_for(p.id),
            )
            for p in self.panes
        ]

    def _aux_panes(self) -> list[AuxItem]:
        """辅点 = 所有内容实例 − 焦点实例;进行中的 timer(标量)也算一个辅点。"""
        labels = {p.id: p.label for p in self.panes}
        items = []
        for kind, field in PANE_CONTENT_FIELDS.items():
            values = getattr(self, field)
            for i in range(len(values)):
                iid = f"{kind}:{i}"
                if iid == self.focus:
                    continue
                url, blocked = "", False
                if kind == "web":
                    blocked = values[i].startswith(WEB_BLOCKED_PREFIX)
                    url = values[i].removeprefix(WEB_BLOCKED_PREFIX)
                items.append(AuxItem(
                    id=iid, kind=kind, index=i, field=field,
                    label=f"{labels.get(kind, kind)} {i + 1}",
                    url=url, blocked=blocked,
                ))
        # timer 是持续状态:焦点被抢时降级为辅点续显,而非蒸发
        if self.timer and self.focus != "timer":
            items.append(AuxItem(
                id="timer", kind="timer", index=-1, field="timer",
                label=labels.get("timer", "计时器"),
            ))
        return items

    @rx.var(deps=["panes", "focus", "texts", "images", "videos", "web_urls", "folders", "timer"])
    def aux_panes(self) -> list[AuxItem]:
        return self._aux_panes()

    # ── LayoutMixin 覆写:通用 reducer 之后做跨字段联动 ──
    def apply_event(self, event: EventModel) -> None:
        super().apply_event(event)
        self._sync_focus(event)

    def _sync_focus(self, event: EventModel) -> None:
        """内容冒头 + 焦点修复。直接改 self,快照由事后全量投影同步。

        - 冒头:新内容实例到达(AppendEvent),最新实例直接成为焦点
          ——最新即主窗,无论当前焦点在哪。
        - 修复:焦点实例被删(remove/pop/clear)后索引悬空,
          钳到同类末尾实例;同类清空则晋升末位辅点(辅点不随主窗塌方),
          辅点也没有才回全景。
        - timer 是标量非内容列表,单独处理:set 非空即弹窗(裸 id 焦点),
          clear 不动焦点(倒计时窗留在原地显示归零态由用户自行收起)。
        """
        field = event.field
        if field == "timer":
            if isinstance(event, SetEvent) and self.timer and self.focus != "timer":
                self.focus = "timer"
            return
        pane_id = CONTENT_FIELD_PANES.get(field)
        if pane_id is None:
            return
        if field == "folders":
            # 同步首扫:AI append 后立即有条目可看,不等 poller 周期
            self._sync_folder_views()
        n = len(getattr(self, field))
        if isinstance(event, AppendEvent) and n > 0:
            if field == "web_urls":
                url = self.web_urls[-1]
                if url and not url.startswith(WEB_BLOCKED_PREFIX):
                    asyncio.create_task(_probe_web_embed(url))
            self.focus = f"{pane_id}:{n - 1}"
            return
        if not self.focus:
            if n > 0:
                self.focus = f"{pane_id}:{n - 1}"
            return
        kind, idx = self._parse_focus()
        if kind == pane_id and idx >= n:
            self.focus = f"{pane_id}:{n - 1}" if n > 0 else self._promote_aux()

    def _promote_aux(self) -> str:
        """主窗被关且同类清空:晋升末位辅点当新主窗,无辅点才回全景。
        统一按 AuxItem 列表处理(timer 等标量辅点无特判)。"""
        aux = self._aux_panes()
        return aux[-1].id if aux else ""

    # ── 文件夹视图:AI 不可见的渲染数据,扫描/diff 逻辑在 helpers/folder_scan ──
    def _sync_folder_views(self) -> None:
        """按 folders 对齐 folder_views:新路径立即首扫,消失路径丢弃视图。"""
        views = {p: self.folder_views.get(p) or scan_folder(p) for p in self.folders}
        if set(views) != set(self.folder_views):
            self.folder_views = views

    def on_poll(self) -> None:
        """周期钩子(LayoutMixin):layout_poller 调用。重扫 folders 并 diff,
        把文件夹操作行为(增/删/改)翻译成条目状态供 CSS 可视化。"""
        if not self.folders:
            if self.folder_views:
                self.folder_views = {}
            return
        views = {p: diff_folder(self.folder_views.get(p), scan_folder(p)) for p in self.folders}
        if views != self.folder_views:
            self.folder_views = views

    # ── 用户交互:统一走事件总线,与 AI 命令同一条路径 ──
    @rx.event
    def open_pane(self, pane_id: str):
        """轨道图标点击:聚焦该类型最新实例;无实例则打开该类型空窗。"""
        n = self._count_for(pane_id)
        target = f"{pane_id}:{n - 1}" if n > 0 else pane_id
        if target == self.focus:
            return
        QUEUE.put_nowait(SetEvent(field="focus", data=target))

    @rx.event
    def open_instance(self, instance_id: str):
        if instance_id == self.focus:
            return
        QUEUE.put_nowait(SetEvent(field="focus", data=instance_id))

    # ── 渲染 ──
    @classmethod
    def get_component(cls, **props) -> rx.Component:
        return rx.box(
            # 心核画布:永远铺满全屏、垫底,有焦点时由 JS 缩小退后
            rx.el.canvas(id="home-orb", class_name="home-orb-canvas"),
            # state → JS 数据桥:JS 每帧读取,避免 websocket 洪泛
            rx.box(
                id="home-orb-data",
                custom_attrs={
                    "data-mood": cls.orb_mood,
                    "data-focused": rx.cond(cls.focus != "", "1", "0"),
                    "data-focus": cls.focus,
                    "data-timer": cls.timer,
                },
                display="none",
            ),
            topbar(cls),
            # 轨道/星河常驻渲染:聚焦态不熄屏,由上层 dim 遮罩压暗、玻璃窗透出
            orbit(cls),
            rx.box(
                class_name=rx.cond(
                    cls.focus != "", "home-dim home-dim-on", "home-dim"
                ),
            ),
            rx.cond(cls.focus != "", focus_area(cls)),
            # 常驻 web iframe 层:无条件挂载(全景时 JS 隐藏),切焦点永不重载
            web_layer(cls),
            _HelmetSync.create(rx.el.script(_ORB_JS), defer=False),
            rx.html(f"<style>{_HOME_CSS}</style>"),
            class_name="home-root",
            **props,
        )
