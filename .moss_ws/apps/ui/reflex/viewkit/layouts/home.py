"""Home 主布局 —— 心核 + 三维应用光环 + 毛玻璃多窗口。

空间模型：
- 心核（canvas 球体）永远在最底层呼吸，随 orb_mood 变换颜色与形态；
  有焦点窗口时缩小退后，成为毛玻璃背后活着的背景。
- 无焦点时，panes 以三维倾斜轨道环绕心核公转（icon-only，悬停浮出标签）；
  轨道有两条：内环正转、外环反向公转且反向倾斜（ring 字段决定归属）：
  转到后侧的图标缩小、变暗、轻微失焦，但轨道纵向半径大于球体投影半径，
  几何上从球的上缘外侧经过，永远不被真正遮挡，随时可点。
  canvas 里画同参数的椭圆轨道线，后段被球体遮住、前段明亮——3D 感由轨道线承担。
- 有焦点时，焦点窗以毛玻璃大窗居于屏幕正中（与心核同心），
  其余内容实例成为辅点小窗，环绕焦点窗按「槽位 + 种子抖动」散布——
  永不重叠、带缓慢漂浮，同一实例的位置稳定（空间记忆）。

内容模型（内容即实例）：
- 每类内容一个列表字段（texts / images / videos / web_urls），
  列表的每个元素就是一个可聚焦的窗口实例，同类内容可开任意多个。
- focus 取值："kind:index" 指向某个内容实例；裸 id 表示该类型空窗或
  自定义 shell pane；"" 为全景。
- 轨道图标仍是类型级（4 个 + 自定义），角标显示实例数量，
  点击聚焦该类型最新实例。

注意力模型（一个指针 + 一条推导）：
- focus 是唯一存储的注意力状态；辅点由「所有内容实例 − 焦点」推导。
- 内容冒头：无焦点时内容到达，最新实例自动成为焦点；
  实例被删除后焦点自动钳到同类末尾或清空 —— 均由 _on_content_event 实现。
- 用户点击与 AI 命令共用同一条事件总线，AI 看到的快照与用户操作始终一致。
"""

import reflex as rx
from PIL import Image
from pydantic import BaseModel, Field

from viewkit.events import ClearEvent, RemoveEvent, SetEvent, VideoLocator
from viewkit.helpers.mixin import NameMixin
from viewkit.runtime.bus import QUEUE


# ── Pane 定义 ──
class PaneSpec(BaseModel):
    """一个可注意的应用面板类型。kind 决定渲染方式，未知 kind 走通用壳。"""

    id: str = Field(description="pane 类型唯一 id")
    label: str = Field(description="显示名称")
    icon: str = Field(default="·", description="kind 未内置时的回退字形（单字符）")
    kind: str = Field(default="shell", description="渲染方式: text | image | video | web | shell")
    ring: int = Field(default=0, description="所在轨道: 0 内环 | 1 外环")


class ChipView(BaseModel):
    """轨道图标视图 = PaneSpec + 实例数量（推导，不存储）。"""

    id: str
    label: str
    icon: str = "·"
    kind: str = "shell"
    ring: int = 0
    count: int = 0


class AuxItem(BaseModel):
    """辅点窗视图：一个非焦点的内容实例（推导，不存储）。"""

    id: str  # "kind:index"
    kind: str
    index: int
    field: str  # 承载内容的 state 字段（关闭时定位用）
    label: str
    icon: str = "·"


DEFAULT_PANES = [
    PaneSpec(id="text", label="文本", kind="text"),
    PaneSpec(id="image", label="图片", kind="image"),
    PaneSpec(id="video", label="视频", kind="video"),
    PaneSpec(id="web", label="网页", kind="web", ring=1),
]

# pane 类型 id → 承载内容实例的 list 字段；冒头/角标/辅点全部由这张表推导
PANE_CONTENT_FIELDS = {
    "text": "texts",
    "image": "images",
    "video": "videos",
    "web": "web_urls",
}
CONTENT_FIELD_PANES = {v: k for k, v in PANE_CONTENT_FIELDS.items()}


# ── SVG 字形（stroke 跟随 currentColor）──
_GLYPH_TEXT = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"'
    ' stroke-linecap="round"><path d="M4 6h16M4 12h16M4 18h10"/></svg>'
)
_GLYPH_IMAGE = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"'
    ' stroke-linecap="round" stroke-linejoin="round">'
    '<rect x="3" y="4" width="18" height="16" rx="3"/><circle cx="9" cy="10" r="1.6"/>'
    '<path d="M4.5 18.5 10 13l4 4 3-3 2.5 2.5"/></svg>'
)
_GLYPH_VIDEO = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"'
    ' stroke-linecap="round" stroke-linejoin="round">'
    '<rect x="3" y="5" width="18" height="14" rx="3"/><path d="m10 9.5 5 2.5-5 2.5z"/></svg>'
)
_GLYPH_WEB = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"'
    ' stroke-linecap="round" stroke-linejoin="round">'
    '<circle cx="12" cy="12" r="9"/><path d="M3 12h18"/>'
    '<path d="M12 3c2.5 2.6 3.9 5.7 3.9 9s-1.4 6.4-3.9 9c-2.5-2.6-3.9-5.7-3.9-9S9.5 5.6 12 3z"/></svg>'
)
_GLYPH_SHRINK = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"'
    ' stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M9 4v5H4M15 4v5h5M9 20v-5H4M15 20v-5h5"/></svg>'
)
_GLYPH_EXPAND = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"'
    ' stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/></svg>'
)
_GLYPH_CLOSE = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"'
    ' stroke-linecap="round"><path d="M6 6l12 12M18 6L6 18"/></svg>'
)


class OrbMoodMixin(rx.State, mixin=True):
    """心核状态 mixin —— 刻意不写在 HomeLayout 的 annotations 里。

    event_generator.build() 和 LayoutSnapshot 都按
    layout State 的 __annotations__ 扫描字段；mixin 字段不进子类
    annotations，因此 orb_mood 不生成 AI 命令、不进状态快照，
    对模型完全不可见。状态切换由运行时（Topic 原生）驱动。
    """

    # 心核状态：idle / listening / thinking / speaking / executing，未知值回退 idle
    orb_mood: str = "idle"


class HomeLayout(rx.ComponentState, OrbMoodMixin, NameMixin):
    """Home 主布局（内容即实例：每个列表元素 = 一个可聚焦窗口，同类可开多个）。

    本 channel 的命令必须带完整 channel 路径调用（CTML 格式），
    如 <apps.ui_reflex:append_web_urls t="https://..."/>。

    - texts: 文本窗列表。<apps.ui_reflex:stream_texts>...</apps.ui_reflex:stream_texts>
      开一个新文本窗并流式渲染；<apps.ui_reflex:remove_texts index="0"/> 关掉第 index 个。
    - images: 图片窗列表。<apps.ui_reflex:append_images locator="pil-image://..."/> 开新图片窗。
    - videos: 视频窗列表。<apps.ui_reflex:append_videos locator="local-video://..."/> 开新视频窗。
    - web_urls: 网页窗列表。<apps.ui_reflex:append_web_urls t="https://..."/>
      开新网页窗（内嵌 iframe）。
    - focus: 焦点。"kind:index" 指向内容实例（如 "text:1" = 第二个文本窗）；
      <apps.ui_reflex:set_focus t="text:1"/> 切换，<apps.ui_reflex:clear_focus/> 收回全景。
      无焦点时新内容会自动冒头成为焦点，通常不需要手动 set_focus。
      其余实例以辅点小窗环绕焦点窗展示。
    - panes: 面板类型注册表（list[PaneSpec] JSON），可运行时增删自定义类型；
      ring 字段决定轨道图标在内环(0)还是外环(1)。
    """

    # 注意力：focus 是唯一存储的注意力状态，辅点由内容推导
    focus: str = ""

    # 面板类型注册表（可运行时增删）
    panes: list[PaneSpec] = DEFAULT_PANES

    # 内容实例列表：每个元素 = 一个窗口
    texts: list[str] = []
    images: list[Image.Image] = []
    videos: list[VideoLocator] = []
    web_urls: list[str] = []

    @classmethod
    def name(cls) -> str:
        return "home"

    # ── 后端辅助（不进前端）──
    def _parse_focus(self) -> tuple[str, int]:
        """focus → (kind, index)；非实例焦点 index 为 -1。"""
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

    # ── 推导（不存储）──
    # 动态 getattr 让自动依赖追踪失明，所有内容字段须显式声明 deps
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
        """轨道图标数据源：类型 + 实例数量角标。"""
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

    # ── Layout 协议 hook：moss_listener 每次字段更新后调用 ──
    def _on_content_event(self, field: str) -> dict | None:
        """内容冒头 + 焦点修复。返回 {字段: 新值} 供 LayoutSnapshot 同步。

        - 冒头：无焦点时内容到达，最新实例成为焦点。
        - 修复：焦点实例被删（remove/pop/clear）后索引悬空，
          钳到同类末尾实例，同类清空则回全景。
        """
        pane_id = CONTENT_FIELD_PANES.get(field)
        if pane_id is None:
            return None
        n = len(getattr(self, field))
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

    # ── 用户交互：统一走事件总线，与 AI 命令同一条路径 ──
    @rx.event
    def open_pane(self, pane_id: str):
        """轨道图标点击：聚焦该类型最新实例；无实例则打开该类型空窗。"""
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
        """关闭焦点窗：删内容实例（焦点由 hook 自动落位）；空窗等价收起。"""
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
            # 心核画布：永远铺满全屏、垫底，有焦点时由 JS 缩小退后
            rx.el.canvas(id="home-orb", class_name="home-orb-canvas"),
            # state → JS 数据桥：JS 每帧读取，避免 websocket 洪泛
            rx.box(
                id="home-orb-data",
                custom_attrs={
                    "data-mood": cls.orb_mood,
                    "data-focused": rx.cond(cls.focus != "", "1", "0"),
                    "data-focus": cls.focus,
                },
                display="none",
            ),
            _topbar(cls),
            rx.cond(cls.focus == "", _orbit(cls)),
            rx.cond(cls.focus != "", _focus_area(cls)),
            _HelmetSync.create(rx.el.script(_ORB_JS), defer=False),
            rx.html(f"<style>{_HOME_CSS}</style>"),
            class_name="home-root",
            **props,
        )


# ── 组件构建器 ──
def _pane_glyph(pane) -> rx.Component:
    return rx.match(
        pane.kind,
        ("text", rx.html(_GLYPH_TEXT)),
        ("image", rx.html(_GLYPH_IMAGE)),
        ("video", rx.html(_GLYPH_VIDEO)),
        ("web", rx.html(_GLYPH_WEB)),
        rx.text(pane.icon),
    )


def _topbar(cls) -> rx.Component:
    return rx.hstack(
        rx.text("MOSS · HOME", class_name="home-eyebrow"),
        rx.spacer(),
        rx.box(id="home-mood-dot", class_name="home-mood-dot"),
        rx.text(cls.orb_mood, class_name="home-mood-text"),
        class_name="home-topbar",
        align="center",
    )


def _orbit(cls) -> rx.Component:
    """全景模式：pane 沿三维倾斜轨道环绕心核，位置/深度由 JS 每帧计算。"""
    return rx.box(
        rx.foreach(cls.chips_view, lambda chip: _orbit_chip(cls, chip)),
        id="home-orbit",
        class_name="home-orbit",
    )


def _orbit_chip(cls, chip) -> rx.Component:
    """icon-only 轨道图标：悬停浮出标签，角标显示实例数量，点击聚焦最新实例。"""
    return rx.box(
        rx.box(
            rx.box(_pane_glyph(chip), class_name="chip-glyph"),
            rx.cond(
                chip.count > 0,
                rx.text(chip.count, class_name="chip-count"),
            ),
            class_name="chip-disc",
        ),
        rx.text(chip.label, class_name="chip-hover-label"),
        class_name="orbit-chip",
        custom_attrs={"data-ring": chip.ring.to_string(), "data-pane": chip.id},
        on_click=cls.open_pane(chip.id),
    )


def _glass_window(cls, body: rx.Component) -> rx.Component:
    """毛玻璃焦点窗口：无标题栏，内容最大化，收起/关闭按钮悬浮于右上角。"""
    return rx.box(
        rx.hstack(
            rx.box(
                rx.html(_GLYPH_SHRINK),
                class_name="win-shrink",
                on_click=cls.shrink,
            ),
            rx.box(
                rx.html(_GLYPH_CLOSE),
                class_name="win-shrink",
                on_click=cls.close_focus,
            ),
            class_name="win-actions",
            spacing="1",
        ),
        rx.box(body, class_name="win-body"),
        class_name="glass-win focus-win win-pop",
    )


def _text_body(cls) -> rx.Component:
    return rx.box(
        rx.cond(
            cls.focus_text != "",
            rx.markdown(cls.focus_text, class_name="home-prose"),
            rx.text("等待内容……", class_name="win-empty"),
        ),
        class_name="text-scroll",
    )


def _image_body(cls) -> rx.Component:
    return rx.cond(
        (cls.focus_index >= 0) & (cls.focus_index < cls.images.length()),
        rx.image(src=cls.images[cls.focus_index], class_name="focus-image"),
        rx.text("等待图片……", class_name="win-empty"),
    )


def _video_body(cls) -> rx.Component:
    return rx.cond(
        cls.focus_video != "",
        rx.box(
            rx.video(
                src=cls.focus_video,
                controls=True,
                width="100%",
                height="100%",
            ),
            class_name="focus-video",
        ),
        rx.text("等待视频……", class_name="win-empty"),
    )


def _web_body(cls) -> rx.Component:
    return rx.cond(
        cls.focus_web != "",
        rx.box(
            rx.el.iframe(src=cls.focus_web, class_name="focus-iframe"),
            class_name="focus-web",
        ),
        rx.text("等待网址……", class_name="win-empty"),
    )


def _focus_window(cls) -> rx.Component:
    return rx.match(
        cls.focus_kind,
        ("text", _glass_window(cls, _text_body(cls))),
        ("image", _glass_window(cls, _image_body(cls))),
        ("video", _glass_window(cls, _video_body(cls))),
        ("web", _glass_window(cls, _web_body(cls))),
        # 未知 pane（运行时新增）：通用壳窗口
        _glass_window(
            cls,
            rx.text("此面板暂无渲染器", class_name="win-empty"),
        ),
    )


def _aux_card(cls, item) -> rx.Component:
    """辅点小窗：一个非焦点内容实例。外层槽由 JS 定位，内层卡做入场动画。"""
    return rx.box(
        rx.box(
            rx.hstack(
                rx.box(_pane_glyph(item), class_name="aux-glyph"),
                rx.text(item.label, class_name="aux-title"),
                rx.spacer(),
                rx.box(
                    rx.html(_GLYPH_CLOSE),
                    class_name="aux-close",
                    on_click=cls.close_instance(item.field, item.index).stop_propagation,
                ),
                rx.box(rx.html(_GLYPH_EXPAND), class_name="aux-expand"),
                class_name="aux-head",
                align="center",
            ),
            rx.box(
                rx.match(
                    item.kind,
                    (
                        "text",
                        rx.box(
                            rx.markdown(cls.texts[item.index], class_name="aux-prose"),
                            class_name="aux-clamp",
                        ),
                    ),
                    (
                        "image",
                        rx.image(src=cls.images[item.index], class_name="aux-thumb"),
                    ),
                    (
                        "video",
                        rx.hstack(
                            rx.box(rx.html(_GLYPH_VIDEO), class_name="aux-video-glyph"),
                            rx.text("视频就绪 · 点击展开", class_name="aux-hint"),
                            align="center",
                            spacing="2",
                        ),
                    ),
                    (
                        "web",
                        rx.hstack(
                            rx.box(rx.html(_GLYPH_WEB), class_name="aux-video-glyph"),
                            rx.text(cls.web_urls[item.index], class_name="aux-hint aux-url"),
                            align="center",
                            spacing="2",
                        ),
                    ),
                    rx.text("·", class_name="aux-hint"),
                ),
                class_name="aux-body",
            ),
            class_name="glass-win aux-card win-enter",
            on_click=cls.open_instance(item.id),
        ),
        class_name="aux-slot",
        custom_attrs={"data-pane": item.id},
    )


def _focus_area(cls) -> rx.Component:
    return rx.box(
        rx.box(_focus_window(cls), class_name="focus-slot"),
        rx.box(
            rx.foreach(cls.aux_panes, lambda item: _aux_card(cls, item)),
            id="home-aux",
            class_name="home-aux-layer",
        ),
        class_name="home-focus-area",
    )


# ── 心核动画 JS ──
# 注入方式：不用 rx.script —— 它经 react-helmet 且 defer=True，head 变更在
# rAF 回调里提交；QtWebEngine 隐藏页（MOSHI 壳后台预热）挂起 rAF，脚本会
# 永远进不了 <head>。这里用 defer=False 的 Helmet 强制同步提交。
class _HelmetSync(rx.Component):
    library = "react-helmet@6.1.0"
    tag = "Helmet"

    defer: rx.Var[bool]


# 单例守卫 + 每帧重查 DOM：hot-reload / layout 切换后无需重启动画循环。
# mood 参数表可直接加新条目扩展状态；未知 mood 回退 idle。
# 三维轨道：canvas 轨道线与 DOM 图标共用同一组几何参数（YF / 进动角 / 半径），
# 轨道线在球后的一段被真实遮挡（canvas 内先画后段再画球体），图标靠缩放/明暗/
# 失焦表现深度，且轨道纵向半径 > 球体投影半径，后侧图标从球顶外缘经过、永不被挡。
_ORB_JS = """
(function () {
  // 版本化单例：Reflex 热更新不刷新页面，旧循环靠版本号检查自行退出，
  // 新代码总能接管。（首次从无版本号的旧版升级需手动刷新一次页面。）
  var VER = 5;
  if (window.__mossHomeOrbVer === VER) return;
  window.__mossHomeOrbVer = VER;
  var myVer = VER;

  // ── 焦点窗弹出起点 ──
  // 统一从「焦点 pane 的 icon 实时位置」推导，点击与自动冒头走同一条路：
  // layoutOrbit 每帧记录各 chip 屏幕坐标；辅点卡点击另记点击位置（此时轨道已隐藏）。
  // win-pop 元素挂载瞬间（MutationObserver，先于首帧绘制）把起点写入 CSS 变量。
  var CHIP_POS = {};
  if (window.__mossPopClick) document.removeEventListener('click', window.__mossPopClick, true);
  window.__mossPopClick = function (e) {
    var src = e.target.closest && e.target.closest('.aux-card');
    if (!src) return;
    var r = src.getBoundingClientRect();
    window.__mossPopFrom = [r.left + r.width / 2, r.top + r.height / 2, Date.now()];
  };
  document.addEventListener('click', window.__mossPopClick, true);

  function setPopOrigin() {
    var bridge = document.getElementById('home-orb-data');
    var pane = bridge && bridge.dataset.focus;
    var from = null;
    var c = window.__mossPopFrom;
    if (c && Date.now() - c[2] < 900) from = c;
    else if (pane) {
      // 实例焦点 "kind:index" 回退到类型图标位置
      from = CHIP_POS[pane] || CHIP_POS[pane.split(':')[0]] || null;
    }
    var st = document.documentElement.style;
    st.setProperty('--pop-dx', (from ? from[0] - window.innerWidth / 2 : 0) + 'px');
    st.setProperty('--pop-dy', (from ? from[1] - window.innerHeight / 2 : 0) + 'px');
  }
  if (window.__mossPopObs) window.__mossPopObs.disconnect();
  window.__mossPopObs = new MutationObserver(function (muts) {
    for (var m = 0; m < muts.length; m++) {
      var added = muts[m].addedNodes;
      for (var n = 0; n < added.length; n++) {
        var el = added[n];
        if (el.nodeType !== 1) continue;
        if (el.classList.contains('win-pop') || (el.querySelector && el.querySelector('.win-pop'))) {
          setPopOrigin();
          return;
        }
      }
    }
  });
  // observe(document.body) 必须等 body 存在：helmet 把本脚本注入 <head>，
  // SSR 页面解析期同步执行时 body 还是 null，直接 observe 会抛 TypeError
  // 杀死整个 IIFE（版本号已写入，重试被单例守卫挡掉）→ 球体与轨道全灭。

  var MOODS = {
    idle:      { a: [138, 152, 255], b: [70, 76, 168],  c: [120, 240, 220], breath: 6.0, ring: 0.05, wobble: 0.14, dust: 26, energy: 0.22, fil: 3 },
    listening: { a: [94, 234, 212],  b: [26, 138, 152], c: [200, 255, 240], breath: 4.0, ring: 0.10, wobble: 0.30, dust: 44, energy: 0.50, fil: 5 },
    thinking:  { a: [176, 150, 255], b: [92, 88, 220],  c: [255, 170, 240], breath: 3.2, ring: 0.22, wobble: 0.44, dust: 60, energy: 0.62, fil: 8 },
    speaking:  { a: [255, 168, 104], b: [238, 80, 140], c: [255, 230, 170], breath: 2.4, ring: 0.13, wobble: 0.55, dust: 50, energy: 0.92, fil: 6 },
    executing: { a: [84, 226, 175],  b: [22, 142, 132], c: [190, 255, 220], breath: 2.0, ring: 0.30, wobble: 0.32, dust: 40, energy: 0.75, fil: 7 }
  };
  var MAX_DUST = 72;
  var YF = 0.46;              // 轨道纵向压扁率（canvas 轨道线与 DOM 图标共用）
  var BALL = 0.145;           // 球体半径系数（须 < YF * 轨道半径系数，保证后侧图标不被挡）

  var cur = {
    a: MOODS.idle.a.slice(), b: MOODS.idle.b.slice(), c: MOODS.idle.c.slice(),
    breath: MOODS.idle.breath, ring: MOODS.idle.ring, wobble: MOODS.idle.wobble,
    dust: MOODS.idle.dust, energy: MOODS.idle.energy, fil: MOODS.idle.fil
  };
  var scale = 1, alpha = 1, pulse = 0;

  var dust = [];
  for (var i = 0; i < MAX_DUST; i++) {
    dust.push({
      ang: Math.random() * 6.283,
      rad: 1.35 + Math.random() * 1.1,
      yf: 0.4 + Math.random() * 0.5,
      sp: (0.10 + Math.random() * 0.35) * (Math.random() < 0.5 ? 1 : -1),
      sz: 0.6 + Math.random() * 1.7,
      ph: Math.random() * 6.283
    });
  }
  var sparks = [];

  function lerp(x, y, k) { return x + (y - x) * k; }
  function lerp3(u, v, k) { u[0] = lerp(u[0], v[0], k); u[1] = lerp(u[1], v[1], k); u[2] = lerp(u[2], v[2], k); }
  function rgba(c, a) { return 'rgba(' + (c[0] | 0) + ',' + (c[1] | 0) + ',' + (c[2] | 0) + ',' + a + ')'; }
  function precess(t) { return 0.10 * Math.sin(t * 0.10) - 0.06; }

  // 倾斜椭圆轨道的半边（front=true 画前段），亮度随深度渐变
  function ringPass(ctx, cx, cy, R, cosP, sinP, color, width, alphaMax, front) {
    var steps = 96, prev = null;
    ctx.lineWidth = width;
    ctx.lineCap = 'round';
    for (var i = 0; i <= steps; i++) {
      var a = (i / steps) * 6.283;
      var d = Math.sin(a);
      if ((d > 0) !== front) { prev = null; continue; }
      var px = Math.cos(a) * R, py = d * R * YF;
      var x = cx + px * cosP - py * sinP;
      var y = cy + px * sinP + py * cosP;
      if (prev) {
        ctx.beginPath();
        ctx.moveTo(prev[0], prev[1]);
        ctx.lineTo(x, y);
        ctx.strokeStyle = rgba(color, alphaMax * (0.30 + 0.70 * (d + 1) / 2));
        ctx.stroke();
      }
      prev = [x, y];
    }
  }

  // 轨道上巡游的彗星流光（带渐亮尾迹）
  function ringComets(ctx, cx, cy, R, cosP, sinP, color, t, front, count, speed) {
    for (var j = 0; j < count; j++) {
      var a0 = t * speed + j * 6.283 / count;
      if ((Math.sin(a0 + 0.18) > 0) !== front) continue;
      var prev = null;
      ctx.lineCap = 'round';
      for (var s = 0; s <= 10; s++) {
        var a = a0 + s * 0.035;
        var d = Math.sin(a);
        var px = Math.cos(a) * R, py = d * R * YF;
        var x = cx + px * cosP - py * sinP;
        var y = cy + px * sinP + py * cosP;
        if (prev) {
          ctx.beginPath();
          ctx.moveTo(prev[0], prev[1]);
          ctx.lineTo(x, y);
          ctx.lineWidth = 0.5 + s * 0.18;
          ctx.strokeStyle = rgba(color, (s / 10) * 0.6 * (0.3 + 0.7 * (d + 1) / 2));
          ctx.stroke();
        }
        prev = [x, y];
      }
    }
  }

  function drawDust(ctx, cx, cy, R, t, front) {
    var nd = cur.dust | 0;
    for (var i = 0; i < nd && i < MAX_DUST; i++) {
      var d = dust[i];
      var a = d.ang + t * d.sp;
      var dep = Math.sin(a);
      if ((dep > 0) !== front) continue;
      var r = R * d.rad * (1 + 0.06 * Math.sin(t * 0.7 + d.ph));
      var x = cx + Math.cos(a) * r;
      var y = cy + dep * r * d.yf;
      var tw = 0.5 + 0.5 * Math.sin(t * 2 + d.ph * 5);
      var f = (dep + 1) / 2;
      ctx.beginPath();
      ctx.arc(x, y, d.sz * (0.6 + 0.5 * f), 0, 6.283);
      ctx.fillStyle = rgba(cur.a, (0.06 + 0.20 * tw) * (0.35 + 0.65 * f));
      ctx.fill();
    }
  }

  function frame(now) {
    if (window.__mossHomeOrbVer !== myVer) return;
    // 同一帧的重复回调只跑一个且不再排队：watchdog 补挂多余循环时在此自然衰减回单循环
    if (now === window.__mossHomeOrbLastNow) return;
    window.__mossHomeOrbLastNow = now;
    requestAnimationFrame(frame);
    window.__mossHomeOrbTick = Date.now();
    // 单帧绘制异常不许杀死循环（rAF 已重排队，下一帧重试）
    try { drawFrame(now); } catch (e) {}
  }

  function drawFrame(now) {
    var canvas = document.getElementById('home-orb');
    if (!canvas) return;

    var bridge = document.getElementById('home-orb-data');
    var mood = (bridge && bridge.dataset.mood) || 'idle';
    var focused = !!(bridge && bridge.dataset.focused === '1');
    var target = MOODS[mood] || MOODS.idle;

    var k = 0.035;
    lerp3(cur.a, target.a, k);
    lerp3(cur.b, target.b, k);
    lerp3(cur.c, target.c, k);
    cur.breath = lerp(cur.breath, target.breath, k);
    cur.ring = lerp(cur.ring, target.ring, k);
    cur.wobble = lerp(cur.wobble, target.wobble, k);
    cur.dust = lerp(cur.dust, target.dust, k);
    cur.energy = lerp(cur.energy, target.energy, k);
    cur.fil = lerp(cur.fil, target.fil, k);
    scale = lerp(scale, focused ? 0.55 : 1, 0.06);
    alpha = lerp(alpha, focused ? 0.45 : 1, 0.06);

    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var W = window.innerWidth, H = window.innerHeight;
    if (canvas.width !== (W * dpr | 0) || canvas.height !== (H * dpr | 0)) {
      canvas.width = W * dpr | 0;
      canvas.height = H * dpr | 0;
    }
    var ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);

    var t = now / 1000;
    var cx = W / 2, cy = H / 2;
    // 能量脉动：平滑整流（无 max(0,·) 折点）+ 低通，消除缩放的顿挫感
    var rawP = Math.sin(t * 4.2) * 0.6 + Math.sin(t * 2.3) * 0.4;
    rawP = (rawP + Math.sqrt(rawP * rawP + 0.16)) / 2;
    pulse = lerp(pulse, rawP * cur.energy, 0.12);
    // 呼吸：主频叠加半频副波（错相），打破单一正弦的节拍器感
    var bph = t * 6.283 / cur.breath;
    var breath = (Math.sin(bph) * 0.7 + Math.sin(bph * 0.5 + 1.2) * 0.3) * 0.05;
    var R = Math.min(W, H) * BALL * scale * (1 + breath + pulse * 0.06);
    var pr = precess(t), cosP = Math.cos(pr), sinP = Math.sin(pr);
    var orbitEl = document.getElementById('home-orbit');
    var Rt = Math.min(W, H) * 0.36 + 30;
    var Rt2 = Rt * 1.42;                 // 外环：更大半径、反向倾斜、反向公转

    ctx.globalAlpha = alpha;

    // 外层辉光星云
    var glow = ctx.createRadialGradient(cx, cy, R * 0.2, cx, cy, R * 2.8);
    glow.addColorStop(0, rgba(cur.a, 0.22 + pulse * 0.14));
    glow.addColorStop(0.5, rgba(cur.b, 0.08));
    glow.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, W, H);

    // ── 后段：被球体遮住的部分先画 ──
    ctx.globalCompositeOperation = 'lighter';
    if (orbitEl) {
      ringPass(ctx, cx, cy, Rt, cosP, sinP, cur.a, 1.0, 0.16, false);
      ringComets(ctx, cx, cy, Rt, cosP, sinP, cur.c, t, false, 3, 0.14);
      ringPass(ctx, cx, cy, Rt2, cosP, -sinP, cur.b, 0.9, 0.13, false);
      ringComets(ctx, cx, cy, Rt2, cosP, -sinP, cur.a, t, false, 2, -0.10);
    }
    ringPass(ctx, cx, cy, R * 1.34, cosP, sinP, cur.a, 1.4, 0.30 + pulse * 0.2, false);
    ringPass(ctx, cx, cy, R * 1.62, cosP, sinP, cur.b, 1.0, 0.20, false);
    ringComets(ctx, cx, cy, R * 1.34, cosP, sinP, cur.c, t, false, 2, cur.ring * 4);
    ctx.globalCompositeOperation = 'source-over';
    drawDust(ctx, cx, cy, R, t, false);

    // ── 球体 ──
    var wob = cur.wobble * (0.6 + pulse * 0.8);

    // 外层柔膜（加色混合、反相扰动）
    ctx.globalCompositeOperation = 'lighter';
    ctx.beginPath();
    var STEPS = 90;
    for (var s = 0; s <= STEPS; s++) {
      var th = (s / STEPS) * 6.283;
      var rr = R * (1.10
        + wob * 0.07 * Math.sin(4 * th - t * 1.1)
        + wob * 0.04 * Math.sin(7 * th + t * 1.6));
      var px = cx + Math.cos(th) * rr;
      var py = cy + Math.sin(th) * rr;
      if (s === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.fillStyle = rgba(cur.b, 0.16 + pulse * 0.08);
    ctx.fill();
    ctx.globalCompositeOperation = 'source-over';

    // 主膜：多重正弦扰动的闭合曲线
    ctx.beginPath();
    for (var s2 = 0; s2 <= STEPS; s2++) {
      var th2 = (s2 / STEPS) * 6.283;
      var rr2 = R * (1
        + wob * 0.10 * Math.sin(3 * th2 + t * 1.3)
        + wob * 0.06 * Math.sin(5 * th2 - t * 0.9)
        + wob * 0.035 * Math.sin(8 * th2 + t * 2.1));
      var px2 = cx + Math.cos(th2) * rr2;
      var py2 = cy + Math.sin(th2) * rr2;
      if (s2 === 0) ctx.moveTo(px2, py2); else ctx.lineTo(px2, py2);
    }
    ctx.closePath();
    var core = ctx.createRadialGradient(cx - R * 0.25, cy - R * 0.3, R * 0.1, cx, cy, R * 1.15);
    core.addColorStop(0, 'rgba(240,244,255,' + (0.85 + pulse * 0.15) + ')');
    core.addColorStop(0.35, rgba(cur.a, 0.78));
    core.addColorStop(1, rgba(cur.b, 0.30));
    ctx.fillStyle = core;
    ctx.fill();
    ctx.lineWidth = 1.2;
    ctx.strokeStyle = rgba(cur.a, 0.5 + pulse * 0.3);
    ctx.stroke();

    ctx.globalCompositeOperation = 'lighter';

    // 内部能量丝：从核心涌向膜面的弧线，数量/亮度随 mood 与 pulse
    var na = Math.max(1, cur.fil | 0);
    for (var f2 = 0; f2 < na; f2++) {
      var base = t * (0.35 + 0.13 * (f2 % 3)) + f2 * 6.283 / na;
      var a1 = base, a2 = base + 1.3 + 0.5 * Math.sin(t * 0.9 + f2 * 2);
      var r1 = R * 0.18, r2 = R * (0.52 + 0.26 * Math.sin(t * 1.7 + f2));
      var x1 = cx + Math.cos(a1) * r1, y1 = cy + Math.sin(a1) * r1;
      var x2 = cx + Math.cos(a2) * r2, y2 = cy + Math.sin(a2) * r2 * 0.9;
      var mx = cx + Math.cos((a1 + a2) / 2) * r2 * 0.75;
      var my = cy + Math.sin((a1 + a2) / 2) * r2 * 0.75;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.quadraticCurveTo(mx, my, x2, y2);
      ctx.lineWidth = 1.4;
      ctx.strokeStyle = rgba(cur.c, 0.08 + 0.22 * pulse + 0.06 * Math.sin(t * 3 + f2));
      ctx.stroke();
    }

    // 亮核
    var nuc = ctx.createRadialGradient(cx, cy, 0, cx, cy, R * (0.30 + pulse * 0.10));
    nuc.addColorStop(0, 'rgba(255,255,255,' + (0.55 + pulse * 0.35) + ')');
    nuc.addColorStop(0.5, rgba(cur.c, 0.30 + pulse * 0.2));
    nuc.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = nuc;
    ctx.beginPath();
    ctx.arc(cx, cy, R * (0.32 + pulse * 0.10), 0, 6.283);
    ctx.fill();

    // 高光 + 下缘轮辉
    var spec = ctx.createRadialGradient(cx - R * 0.34, cy - R * 0.40, 0, cx - R * 0.34, cy - R * 0.40, R * 0.4);
    spec.addColorStop(0, 'rgba(255,255,255,0.35)');
    spec.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = spec;
    ctx.beginPath();
    ctx.arc(cx - R * 0.34, cy - R * 0.40, R * 0.4, 0, 6.283);
    ctx.fill();
    ctx.beginPath();
    ctx.arc(cx, cy, R * 1.02, 0.5, 2.2);
    ctx.lineWidth = 2.2;
    ctx.strokeStyle = rgba(cur.c, 0.16 + pulse * 0.18);
    ctx.stroke();
    ctx.globalCompositeOperation = 'source-over';

    // ── 前段 ──
    drawDust(ctx, cx, cy, R, t, true);
    ctx.globalCompositeOperation = 'lighter';
    ringPass(ctx, cx, cy, R * 1.34, cosP, sinP, cur.a, 1.4, 0.42 + pulse * 0.25, true);
    ringPass(ctx, cx, cy, R * 1.62, cosP, sinP, cur.b, 1.0, 0.28, true);
    ringComets(ctx, cx, cy, R * 1.34, cosP, sinP, cur.c, t, true, 2, cur.ring * 4);
    if (orbitEl) {
      ringPass(ctx, cx, cy, Rt, cosP, sinP, cur.a, 1.0, 0.26, true);
      ringComets(ctx, cx, cy, Rt, cosP, sinP, cur.c, t, true, 3, 0.14);
      ringPass(ctx, cx, cy, Rt2, cosP, -sinP, cur.b, 0.9, 0.20, true);
      ringComets(ctx, cx, cy, Rt2, cosP, -sinP, cur.a, t, true, 2, -0.10);
    }

    // 火花：能量高（如 speaking）时从膜面喷出
    if (Math.random() < cur.energy * 0.25 + pulse * 0.35 - 0.15 && sparks.length < 60) {
      var sa = Math.random() * 6.283, sv = 0.6 + Math.random() * 1.6;
      sparks.push({
        x: cx + Math.cos(sa) * R * 0.95, y: cy + Math.sin(sa) * R * 0.95,
        vx: Math.cos(sa) * sv, vy: Math.sin(sa) * sv - 0.25,
        life: 1, sz: 0.8 + Math.random() * 1.4
      });
    }
    for (var sp = sparks.length - 1; sp >= 0; sp--) {
      var s3 = sparks[sp];
      s3.x += s3.vx; s3.y += s3.vy;
      s3.vx *= 0.985; s3.vy *= 0.985;
      s3.life -= 0.018;
      if (s3.life <= 0) { sparks.splice(sp, 1); continue; }
      ctx.beginPath();
      ctx.moveTo(s3.x - s3.vx * 4, s3.y - s3.vy * 4);
      ctx.lineTo(s3.x, s3.y);
      ctx.lineWidth = s3.sz * s3.life;
      ctx.strokeStyle = rgba(cur.c, 0.5 * s3.life);
      ctx.stroke();
    }
    ctx.globalCompositeOperation = 'source-over';

    ctx.globalAlpha = 1;

    // 顶栏状态点着色
    var dot = document.getElementById('home-mood-dot');
    if (dot) {
      dot.style.background = rgba(cur.a, 1);
      dot.style.boxShadow = '0 0 10px ' + rgba(cur.a, 0.8);
    }

    layoutOrbit(now, t, cosP, sinP);
    layoutAux(t);
    fitWebIframe();
  }

  // 网页 iframe 宽度优先适配：内部按固定设计宽度排版，整体缩放到容器宽，
  // 页面永远横向撑满、只留纵向滚动（AI 无法拖横向滚动条，宽度必须一次到位）
  var WEB_DESIGN_W = 1180;
  function fitWebIframe() {
    var ifr = document.querySelector('.focus-iframe');
    if (!ifr) return;
    var box = ifr.parentElement;
    var cw = box.clientWidth, chh = box.clientHeight;
    if (!cw || !chh) return;
    var s = cw / WEB_DESIGN_W;
    var w = WEB_DESIGN_W + 'px';
    var h = (chh / s).toFixed(1) + 'px';
    var tr = 'scale(' + s.toFixed(4) + ')';
    if (ifr.style.width !== w) ifr.style.width = w;
    if (ifr.style.height !== h) ifr.style.height = h;
    if (ifr.style.transform !== tr) ifr.style.transform = tr;
  }

  // 三维轨道图标布局：深度→缩放/透明度/失焦/层级；几何与 canvas 轨道线一致
  // 双轨道：data-ring 分组，内环正转、外环反向公转 + 反向倾斜（镜像轨道面）
  var RING_CFG = [
    { rk: 1.0,  spin: 0.00006,   mir: 1,  phase: 0   },
    { rk: 1.42, spin: -0.000042, mir: -1, phase: 1.1 }
  ];
  function layoutOrbit(now, t, cosP, sinP) {
    var orbit = document.getElementById('home-orbit');
    if (!orbit) return;
    var kids = orbit.children;
    if (!kids.length) return;
    var groups = [[], []];
    for (var i = 0; i < kids.length; i++) {
      groups[kids[i].getAttribute('data-ring') === '1' ? 1 : 0].push(kids[i]);
    }
    var w = window.innerWidth, h = window.innerHeight;
    var cx = w / 2, cy = h / 2;
    var Rbase = Math.min(w, h) * 0.36 + 30;
    for (var g = 0; g < 2; g++) {
      var n = groups[g].length;
      if (!n) continue;
      var cfg = RING_CFG[g];
      var R = Rbase * cfg.rk;
      var sP = sinP * cfg.mir;
      var spin = now * cfg.spin + cfg.phase;
      for (var j = 0; j < n; j++) {
        var a = spin + (j / n) * 6.283;
        var d = Math.sin(a);                 // 深度：>0 前侧
        var px = Math.cos(a) * R, py = d * R * YF;
        var x = cx + px * cosP - py * sP;
        var y = cy + px * sP + py * cosP + Math.sin(now * 0.001 + j * 2.1 + g * 3) * 5;
        var f = (d + 1) / 2;
        var kid = groups[g][j];
        var pid = kid.getAttribute('data-pane');
        if (pid) CHIP_POS[pid] = [x, y];
        kid.style.transform = 'translate(' + x + 'px,' + y + 'px) translate(-50%,-50%) scale(' + (0.62 + 0.5 * f) + ')';
        kid.style.opacity = (0.42 + 0.58 * f).toFixed(3);
        kid.style.zIndex = 120 + Math.round(d * 40);
        kid.style.filter = d < -0.2 ? 'blur(' + ((-d - 0.2) * 1.6).toFixed(2) + 'px)' : 'none';
      }
    }
  }
  // ── 辅点窗散布：焦点窗四周的确定性槽位 + 实例种子抖动 + 缓慢漂浮 ──
  // 槽位保证不重叠；随机感来自种子 jitter；同一实例位置稳定（空间记忆）。
  function hashSeed(s) {
    var h = 2166136261;
    for (var i = 0; i < s.length; i++) {
      h ^= s.charCodeAt(i);
      h = (h * 16777619) >>> 0;
    }
    return h;
  }
  function layoutAux(t) {
    var layer = document.getElementById('home-aux');
    if (!layer) return;
    var kids = layer.children;
    if (!kids.length) return;
    var w = window.innerWidth, h = window.innerHeight;
    // 焦点窗矩形（与 .focus-slot CSS 同参数，屏幕正中）
    var fw = Math.min(1080, w * 0.86), fh = Math.min(h * 0.70, 640);
    var fx0 = (w - fw) / 2, fx1 = fx0 + fw;
    var fy0 = (h - fh) / 2, fy1 = fy0 + fh;
    var M = 26;                          // 焦点窗与辅点窗的间距
    var CW = 300;                        // 卡片设计宽度
    var side = fx0;                      // 焦点窗两侧余量
    var sc = side < CW + M * 2 ? Math.max(0.62, (side - M * 2) / CW) : 1;
    var rxx = fx1 + M, lxx = fx0 - M - CW * sc;
    // 优先级：右上、左上、右下、左下、右中、左中；超过 6 个隐藏
    var slots = [
      [rxx, fy0],
      [lxx, fy0],
      [rxx, fy1 - 220],
      [lxx, fy1 - 220],
      [rxx, (fy0 + fy1) / 2 - 110],
      [lxx, (fy0 + fy1) / 2 - 110]
    ];
    for (var i = 0; i < kids.length; i++) {
      var kid = kids[i];
      if (i >= slots.length) { kid.style.display = 'none'; continue; }
      if (kid.style.display) kid.style.display = '';
      var id = kid.getAttribute('data-pane') || String(i);
      var seed = hashSeed(id);
      var jx = ((seed & 255) / 255 - 0.5) * 48;         // 种子抖动 ±24px
      var jy = (((seed >> 8) & 255) / 255 - 0.5) * 48;
      var ph = ((seed >> 16) & 255) / 255 * 6.283;
      var x = slots[i][0] + jx + Math.sin(t * 0.5 + ph) * 6;
      var y = slots[i][1] + jy + Math.cos(t * 0.4 + ph * 1.7) * 6;
      var chh = (kid.offsetHeight || 200) * sc;
      x = Math.max(10, Math.min(x, w - CW * sc - 10));
      y = Math.max(70, Math.min(y, h - chh - 20));
      kid.style.transform = 'translate(' + x + 'px,' + y + 'px)' + (sc < 1 ? ' scale(' + sc.toFixed(3) + ')' : '');
    }
  }

  // ── 自愈启动：body 就绪后才 observe + 起循环；watchdog 兜底重启停摆的循环 ──
  // QtWebEngine 陷阱：MOSHI 壳在 QStackedWidget 里后台预热 webview，页面以
  // document.hidden=true 加载，rAF 被挂起且切前台后排队的回调可能被丢弃。
  // 所以 watchdog 不看 hidden：停摆时既重挂 rAF，也直接驱动一帧 drawFrame
  //（timer 在隐藏页仍会跑），并在 visibilitychange/pageshow 时立即踢一脚。
  function boot() {
    if (window.__mossHomeOrbVer !== myVer) return;
    try {
      window.__mossPopObs.observe(document.body, { childList: true, subtree: true });
    } catch (e) {}
    requestAnimationFrame(frame);
  }
  if (document.body) boot();
  else document.addEventListener('DOMContentLoaded', boot);

  function kick() {
    if (window.__mossHomeOrbVer !== myVer) return;
    requestAnimationFrame(frame);
    if (Date.now() - (window.__mossHomeOrbTick || 0) > 300) {
      try { drawFrame(performance.now()); } catch (e) {}
    }
  }
  window.__mossHomeOrbKick = kick;
  if (window.__mossHomeOrbVis) {
    document.removeEventListener('visibilitychange', window.__mossHomeOrbVis);
    window.removeEventListener('pageshow', window.__mossHomeOrbVis);
    window.removeEventListener('focus', window.__mossHomeOrbVis);
  }
  window.__mossHomeOrbVis = kick;
  document.addEventListener('visibilitychange', kick);
  window.addEventListener('pageshow', kick);
  window.addEventListener('focus', kick);

  if (window.__mossHomeOrbWatch) clearInterval(window.__mossHomeOrbWatch);
  window.__mossHomeOrbWatch = setInterval(function () {
    if (window.__mossHomeOrbVer !== myVer) { clearInterval(window.__mossHomeOrbWatch); return; }
    if (!document.body) return;
    if (Date.now() - (window.__mossHomeOrbTick || 0) <= 2500) return;
    requestAnimationFrame(frame);
    try { drawFrame(performance.now()); } catch (e) {}
  }, 1500);
})();
"""

# ── 样式 ──
_HOME_CSS = """
.home-root {
  position: relative;
  width: 100%;
  height: 100vh;
  overflow: hidden;
  background: radial-gradient(120% 120% at 50% 30%, #0b0d20 0%, #04050e 70%);
  color: #e8eaff;
  font-family: -apple-system, "PingFang SC", "Noto Sans SC", sans-serif;
}
.home-root::before, .home-root::after {
  content: "";
  position: absolute;
  width: 55vw; height: 55vw;
  border-radius: 50%;
  filter: blur(110px);
  opacity: 0.16;
  pointer-events: none;
  z-index: 0;
}
.home-root::before {
  background: #35f5d8;
  top: -20vw; left: -15vw;
  animation: home-drift-a 52s ease-in-out infinite alternate;
}
.home-root::after {
  background: #6d5cff;
  bottom: -22vw; right: -12vw;
  animation: home-drift-b 64s ease-in-out infinite alternate;
}
@keyframes home-drift-a { to { transform: translate(9vw, 7vh) scale(1.15); } }
@keyframes home-drift-b { to { transform: translate(-8vw, -6vh) scale(0.9); } }

.home-orb-canvas {
  position: fixed;
  inset: 0;
  width: 100%;
  height: 100%;
  z-index: 0;
  pointer-events: none;
}

/* ── 顶栏 ── */
.home-topbar {
  position: absolute;
  top: 0; left: 0; right: 0;
  padding: 22px 30px;
  z-index: 5;
  pointer-events: none;
}
.home-eyebrow {
  font-size: 12px;
  letter-spacing: 0.42em;
  color: rgba(180, 188, 235, 0.55);
  font-weight: 600;
}
.home-mood-dot {
  width: 8px; height: 8px;
  border-radius: 50%;
  background: #8896ff;
  margin-right: 4px;
  transition: background 0.4s;
}
.home-mood-text {
  font-size: 12px;
  letter-spacing: 0.22em;
  text-transform: uppercase;
  color: rgba(180, 188, 235, 0.7);
}

/* ── 毛玻璃窗口基底 ── */
.glass-win {
  background: rgba(18, 20, 40, 0.44);
  -webkit-backdrop-filter: blur(26px) saturate(1.25);
  backdrop-filter: blur(26px) saturate(1.25);
  border: 1px solid rgba(255, 255, 255, 0.08);
  border-radius: 22px;
  box-shadow: 0 24px 70px rgba(0, 0, 5, 0.55),
              inset 0 1px 0 rgba(255, 255, 255, 0.07);
  isolation: isolate;
}
/* 入场动画禁用 filter：blur(0) 残留会强制合成层，破坏 backdrop-filter 圆角裁剪（四角灰底） */
@keyframes win-condense {
  0% { opacity: 0; transform: translateY(18px) scale(0.95); }
  100% { opacity: 1; transform: translateY(0) scale(1); }
}
.win-enter { animation: win-condense 0.6s cubic-bezier(0.22, 0.61, 0.36, 1) both; }

/* 焦点窗弹出：从点击来源（icon/辅点卡）飞入放大；无点击来源时从中心扩出 */
@keyframes win-pop-out {
  0% { opacity: 0; transform: translate(var(--pop-dx, 0px), var(--pop-dy, 0px)) scale(0.10); }
  55% { opacity: 1; }
  100% { opacity: 1; transform: translate(0, 0) scale(1); }
}
.win-pop {
  animation: win-pop-out 0.5s cubic-bezier(0.16, 1, 0.3, 1) both;
  transform-origin: 50% 50%;
}

/* ── 三维全景光环（icon-only）── */
.home-orbit {
  position: absolute;
  inset: 0;
  z-index: 3;
}
.orbit-chip {
  position: absolute;
  top: 0; left: 0;
  cursor: pointer;
  will-change: transform, opacity, filter;
}
.chip-disc {
  position: relative;
  width: 62px; height: 62px;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  background: rgba(22, 25, 48, 0.5);
  -webkit-backdrop-filter: blur(14px);
  backdrop-filter: blur(14px);
  border: 1px solid rgba(255, 255, 255, 0.10);
  box-shadow: 0 10px 30px rgba(0, 0, 5, 0.4);
  color: rgba(212, 218, 255, 0.85);
  transition: transform 0.25s, border-color 0.25s, color 0.25s, box-shadow 0.25s;
}
.orbit-chip:hover .chip-disc {
  transform: scale(1.18);
  border-color: rgba(140, 160, 255, 0.55);
  color: #fff;
  box-shadow: 0 10px 34px rgba(90, 110, 255, 0.35);
}
.chip-glyph { width: 26px; height: 26px; }
.chip-glyph svg { width: 100%; height: 100%; }
.chip-hover-label {
  position: absolute;
  top: calc(100% + 10px);
  left: 50%;
  transform: translateX(-50%) translateY(-4px);
  font-size: 12px;
  letter-spacing: 0.14em;
  white-space: nowrap;
  color: rgba(205, 212, 250, 0.92);
  background: rgba(14, 16, 32, 0.72);
  -webkit-backdrop-filter: blur(8px);
  backdrop-filter: blur(8px);
  padding: 3px 10px;
  border-radius: 8px;
  border: 1px solid rgba(255, 255, 255, 0.06);
  opacity: 0;
  pointer-events: none;
  transition: opacity 0.2s, transform 0.2s;
}
.orbit-chip:hover .chip-hover-label {
  opacity: 1;
  transform: translateX(-50%) translateY(0);
}
.chip-count {
  position: absolute;
  top: -3px; right: -3px;
  min-width: 18px; height: 18px;
  padding: 0 5px;
  border-radius: 9px;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 11px;
  font-weight: 700;
  color: #04150f;
  background: #58f5c8;
  box-shadow: 0 0 10px rgba(88, 245, 200, 0.65);
}

/* ── 焦点区（焦点大窗居中 + 辅点窗绝对定位散布）── */
.home-focus-area {
  position: absolute;
  inset: 0;
  z-index: 4;
  display: flex;
  align-items: center;
  justify-content: center;
}
/* 焦点窗：屏幕正中（与心核同心）横版卡片，不铺满 */
.focus-slot {
  width: min(1080px, 86vw);
  height: min(70vh, 640px);
  display: flex;
}
.focus-win {
  position: relative;
  flex: 1;
  display: flex;
  flex-direction: column;
  min-height: 0;
}
.win-actions {
  position: absolute;
  top: 10px; right: 10px;
  z-index: 10;
  display: flex;
  gap: 6px;
}
.win-shrink {
  width: 34px; height: 34px;
  padding: 7px;
  border-radius: 10px;
  cursor: pointer;
  color: rgba(190, 197, 240, 0.7);
  background: rgba(14, 16, 32, 0.55);
  -webkit-backdrop-filter: blur(8px);
  backdrop-filter: blur(8px);
  border: 1px solid rgba(255, 255, 255, 0.08);
  transition: background 0.2s, color 0.2s;
}
.win-shrink:hover { background: rgba(255, 255, 255, 0.10); color: #fff; }
.win-shrink svg { width: 100%; height: 100%; }

/* 内容内嵌：玻璃留窄边，内容最大化 */
.win-body {
  flex: 1;
  min-height: 0;
  padding: 14px;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
}
.win-empty {
  color: rgba(160, 168, 215, 0.45);
  font-size: 14px;
  letter-spacing: 0.2em;
}

.text-scroll {
  width: 100%;
  height: 100%;
  overflow-y: auto;
  padding: 6px 12px;
}
.home-prose { max-width: 760px; margin: 0 auto; }
.home-prose p { color: #d4daf7; line-height: 2.0; font-size: 16px; }
.home-prose h1, .home-prose h2, .home-prose h3 { color: #f0f2ff; letter-spacing: 0.02em; }
.home-prose code { background: rgba(255, 255, 255, 0.08); border-radius: 6px; padding: 1px 6px; }
.home-prose pre { background: rgba(6, 8, 20, 0.7); border-radius: 12px; padding: 14px; }

.focus-image {
  max-width: 100%;
  max-height: 56vh;
  object-fit: contain;
  border-radius: 14px;
  box-shadow: 0 18px 50px rgba(0, 0, 5, 0.6);
}

.focus-video {
  width: 100%;
  max-width: 960px;
  aspect-ratio: 16 / 9;
  border-radius: 14px;
  overflow: hidden;
  box-shadow: 0 18px 50px rgba(0, 0, 5, 0.6);
  background: rgba(4, 5, 14, 0.8);
}

.focus-web {
  width: 100%;
  height: 100%;
  border-radius: 14px;
  overflow: hidden;
  box-shadow: 0 18px 50px rgba(0, 0, 5, 0.6);
  background: rgba(10, 12, 24, 0.85);
  border: 1px solid rgba(255, 255, 255, 0.06);
}
/* 尺寸与缩放由 JS 按「设计宽度 → 容器宽」实时计算（宽度优先，无横向滚动） */
.focus-iframe {
  border: 0;
  display: block;
  background: #fff;
  transform-origin: 0 0;
}
.aux-url {
  max-width: 200px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

/* ── 辅点窗散布层（JS 每帧定位 .aux-slot）── */
.home-aux-layer {
  position: absolute;
  inset: 0;
  pointer-events: none;
  z-index: 3;
}
.aux-slot {
  position: absolute;
  top: 0; left: 0;
  width: 300px;
  pointer-events: auto;
  transform-origin: 0 0;
  will-change: transform;
}
.aux-card {
  border-radius: 18px;
  padding: 14px 16px 16px 16px;
  cursor: pointer;
  transition: border-color 0.25s, box-shadow 0.25s;
}
.aux-card:hover {
  border-color: rgba(140, 160, 255, 0.45);
  box-shadow: 0 24px 70px rgba(0, 0, 5, 0.55),
              0 0 24px rgba(90, 110, 255, 0.18),
              inset 0 1px 0 rgba(255, 255, 255, 0.07);
}
.aux-head { display: flex; gap: 8px; color: rgba(200, 207, 248, 0.85); margin-bottom: 10px; }
.aux-glyph { width: 15px; height: 15px; }
.aux-glyph svg { width: 100%; height: 100%; }
.aux-title { font-size: 12px; letter-spacing: 0.22em; font-weight: 600; }
.aux-close {
  width: 15px; height: 15px;
  color: rgba(170, 178, 225, 0.4);
  transition: color 0.2s;
}
.aux-close svg { width: 100%; height: 100%; }
.aux-close:hover { color: #ff8896; }
.aux-expand {
  width: 14px; height: 14px;
  color: rgba(170, 178, 225, 0.4);
  transition: color 0.2s;
}
.aux-expand svg { width: 100%; height: 100%; }
.aux-card:hover .aux-expand { color: rgba(205, 212, 250, 0.9); }
.aux-clamp {
  max-height: 200px;
  overflow: hidden;
  -webkit-mask-image: linear-gradient(#000 60%, transparent);
  mask-image: linear-gradient(#000 60%, transparent);
}
.aux-prose p { color: rgba(200, 207, 245, 0.82); font-size: 13px; line-height: 1.75; margin: 0 0 6px 0; }
.aux-thumb {
  width: 100%;
  height: 160px;
  object-fit: cover;
  border-radius: 12px;
  box-shadow: 0 8px 24px rgba(0, 0, 5, 0.45);
}
.aux-video-glyph { width: 26px; height: 26px; color: rgba(200, 207, 248, 0.8); }
.aux-video-glyph svg { width: 100%; height: 100%; }
.aux-hint { font-size: 12px; color: rgba(170, 178, 225, 0.6); }

/* 滚动条 */
.text-scroll::-webkit-scrollbar { width: 6px; height: 6px; }
.text-scroll::-webkit-scrollbar-thumb {
  background: rgba(140, 150, 220, 0.25);
  border-radius: 3px;
}
"""
