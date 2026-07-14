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
  实例被删除后焦点自动钳到同类末尾或清空 —— 均由 _on_content_event 实现。
- 用户点击与 AI 命令共用同一条事件总线,AI 看到的快照与用户操作始终一致。

AI 向的使用说明维护在同目录 LAYOUT.md(正文注入模型上下文),本文件的
docstring 只面向开发者。
"""

from pathlib import Path

import reflex as rx
from PIL import Image

from viewkit.events import AppendEvent, ClearEvent, EventModel, RemoveEvent, SetEvent, VideoLocator
from viewkit.helpers.mixin import NameMixin
from viewkit.layouts.home.components import focus_area, orbit, topbar
from viewkit.layouts.home.panes import (
    CONTENT_FIELD_PANES,
    DEFAULT_PANES,
    PANE_CONTENT_FIELDS,
    AuxItem,
    ChipView,
    PaneSpec,
)
from viewkit.runtime.bus import QUEUE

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


class OrbMoodMixin(rx.State, mixin=True):
    """心核状态 mixin —— 刻意不写在 HomeLayout 的 annotations 里。

    event_generator.build() 和 LayoutSnapshot 都按
    layout State 的 __annotations__ 扫描字段;mixin 字段不进子类
    annotations,因此 orb_mood 不生成 AI 命令、不进状态快照,
    对模型完全不可见。状态切换由运行时(Topic 原生)驱动。
    """

    # 心核状态:idle / listening / thinking / speaking / executing,未知值回退 idle
    orb_mood: str = "idle"


class HomeLayout(rx.ComponentState, OrbMoodMixin, NameMixin):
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
            return self.web_urls[idx]
        return ""

    @rx.var(deps=["panes", "texts", "images", "videos", "web_urls"])
    def chips_view(self) -> list[ChipView]:
        """轨道图标数据源:类型 + 实例数量角标。"""
        return [
            ChipView(
                id=p.id, label=p.label, icon=p.icon, kind=p.kind, ring=p.ring,
                count=self._count_for(p.id),
            )
            for p in self.panes
        ]

    @rx.var(deps=["panes", "focus", "texts", "images", "videos", "web_urls"])
    def aux_panes(self) -> list[AuxItem]:
        """辅点 = 所有内容实例 − 焦点实例。"""
        labels = {p.id: p.label for p in self.panes}
        items = []
        for kind, field in PANE_CONTENT_FIELDS.items():
            for i in range(len(getattr(self, field))):
                iid = f"{kind}:{i}"
                if iid == self.focus:
                    continue
                items.append(AuxItem(
                    id=iid, kind=kind, index=i, field=field,
                    label=f"{labels.get(kind, kind)} {i + 1}",
                ))
        return items

    # ── Layout 协议 hook:moss_listener 每次字段更新后调用 ──
    def _on_content_event(self, field: str, event: EventModel | None = None) -> dict | None:
        """内容冒头 + 焦点修复。返回 {字段: 新值} 供 LayoutSnapshot 同步。

        - 冒头:新内容实例到达(AppendEvent),最新实例直接成为焦点
          ——最新即主窗,无论当前焦点在哪。
        - 修复:焦点实例被删(remove/pop/clear)后索引悬空,
          钳到同类末尾实例,同类清空则回全景。
        """
        pane_id = CONTENT_FIELD_PANES.get(field)
        if pane_id is None:
            return None
        n = len(getattr(self, field))
        if isinstance(event, AppendEvent) and n > 0:
            target = f"{pane_id}:{n - 1}"
            if self.focus != target:
                self.focus = target
                return {"focus": target}
            return None
        if not self.focus:
            if n > 0:
                self.focus = f"{pane_id}:{n - 1}"
                return {"focus": self.focus}
            return None
        kind, idx = self._parse_focus()
        if kind == pane_id and idx >= n:
            self.focus = f"{pane_id}:{n - 1}" if n > 0 else ""
            return {"focus": self.focus}
        return None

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

    @rx.event
    def shrink(self):
        if self.focus:
            QUEUE.put_nowait(ClearEvent(field="focus"))

    @rx.event
    def close_instance(self, field: str, index: int):
        QUEUE.put_nowait(RemoveEvent(field=field, index=index))

    @rx.event
    def close_focus(self):
        """关闭焦点窗:删内容实例(焦点由 hook 自动落位);空窗等价收起。"""
        kind, idx = self._parse_focus()
        field = PANE_CONTENT_FIELDS.get(kind)
        if field is None or idx < 0:
            QUEUE.put_nowait(ClearEvent(field="focus"))
            return
        QUEUE.put_nowait(RemoveEvent(field=field, index=idx))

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
                },
                display="none",
            ),
            topbar(cls),
            rx.cond(cls.focus == "", orbit(cls)),
            rx.cond(cls.focus != "", focus_area(cls)),
            _HelmetSync.create(rx.el.script(_ORB_JS), defer=False),
            rx.html(f"<style>{_HOME_CSS}</style>"),
            class_name="home-root",
            **props,
        )
