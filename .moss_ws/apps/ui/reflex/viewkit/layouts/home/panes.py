"""Pane 数据定义 —— 类型注册表、视图模型、映射表与 SVG 字形。

layout.py(hook 推导)与 components.py(渲染)共用的公共底层,不 import 两者。
"""

from pydantic import BaseModel, Field

from viewkit.helpers.folder_scan import FolderEntry

# web_urls 元素的拒嵌标记前缀:后置探测确认站点拒绝 iframe 内嵌后,
# 原 URL 被值寻址替换为 "blocked://<url>";前端渲染拒嵌卡片,AI 经快照可见。
WEB_BLOCKED_PREFIX = "blocked://"

# 体量等级:占地大小的内在属性(与「醒目程度」正交,后者归瞬时强调机制)
TIER_RANK = {"stage": 2, "tile": 1, "float": 0}
# 并列级共享舞台的平铺上限(3 窗上二下一、4 窗 2×2),溢出时最旧的降为浮卡
TILE_CAP = 4


class NoteItem(BaseModel):
    """纯文本便签:悬浮级浮卡,永不进舞台,支持大小/加粗/斜体。"""

    text: str = Field(description="显示的文本内容")
    size: str = Field(default="md", description="文字大小: sm | md | lg | xl")
    bold: bool = Field(default=False, description="是否加粗")
    italic: bool = Field(default=False, description="是否斜体")


class HeadlineItem(BaseModel):
    """影院大字:整屏覆盖层的一行巨字;新行到场时旧行缩小退居屏缘。"""

    text: str = Field(description="显示的一行文字(可含换行强制断行)")
    dock: str = Field(default="top", description="被新行顶替后退居的位置: top | bottom")


# ── Pane 定义 ──
class PaneSpec(BaseModel):
    """一个可注意的应用面板类型。kind 决定渲染方式,未知 kind 走通用壳。"""

    id: str = Field(description="pane 类型唯一 id")
    label: str = Field(description="显示名称")
    icon: str = Field(default="·", description="kind 未内置时的回退字形(单字符)")
    kind: str = Field(default="shell", description="渲染方式: text | image | video | web | shell")
    ring: int = Field(default=0, description="所在轨道: 0 内环 | 1 外环")
    url: str = Field(default="", description="iframe 内容源 URL")
    tier: str = Field(default="tile", description="体量等级: stage 独占舞台 | tile 可共享平铺 | float 永不进舞台")


class ChipView(BaseModel):
    """轨道图标视图 = PaneSpec + 实例数量(推导,不存储)。"""

    id: str
    label: str
    icon: str = "·"
    kind: str = "shell"
    ring: int = 0
    count: int = 0


class AuxItem(BaseModel):
    """浮卡视图:一个非焦点的内容实例(推导,不存储)。"""

    id: str  # "kind:index"
    kind: str
    index: int
    field: str  # 承载内容的 state 字段(关闭时定位用)
    label: str
    icon: str = "·"
    url: str = ""  # web 实例:去掉拒嵌前缀后的真实 URL
    blocked: bool = False  # web 实例:站点拒绝内嵌
    folder_path: str = ""
    folder_missing: bool = False
    folder_entries: list[FolderEntry] = []  # 浮卡截取前几条,非全量


class WebSlot(BaseModel):
    """常驻 web iframe 层的条目(推导,不存储),index 对齐 web_urls。

    url 恒为去掉拒嵌前缀的真实 URL:ReplaceEvent 打 blocked:// 标记时
    src 不变,iframe 不重载;拒嵌只影响座位侧渲染(卡片替代占位)。
    """

    index: int
    url: str


class StageItem(BaseModel):
    """舞台格视图:一个在台上的内容实例(推导,不存储)。

    folder 条目直接物化进 item:FolderView 整体作 var 会撞 Reflex
    ObjectVar 的 .entries() 方法(见 layout.py 同款注),按 item 摊平绕开。
    """

    id: str  # "kind:index" 或裸 id(timer)
    kind: str  # 渲染分发键: text | image | video | web | folder | timer | shell
    index: int = -1
    label: str = ""
    url: str = ""  # web 真实 URL / panel iframe 源
    blocked: bool = False  # web 实例:站点拒绝内嵌
    folder_path: str = ""
    folder_missing: bool = False
    folder_entries: list[FolderEntry] = []
    # CSS Grid 定位(1-based,由 _stage_items 根据 boost 布局计算)
    grid_row: int = 1
    grid_col: int = 1
    grid_row_span: int = 1
    grid_col_span: int = 1
    # grid-area 简写 "row-start / col-start / row-end / col-end",服务端算成整串。
    # span 必须与起始格同时到达 CSS:拆成 gridRowSpan/gridColumnSpan 是非标准属性,
    # 浏览器静默忽略,格子退化成自动流(3 窗会摊成三行)。
    grid_area: str = "auto"
    solo_in_row: bool = False  # 行内唯一格:不出让余列,居中约束


# 轨道分类:内环(0) = 流式内容,外环(1) = 窗口/工具
DEFAULT_PANES = [
    PaneSpec(id="text", label="文本", kind="text", tier="tile"),
    PaneSpec(id="image", label="图片", kind="image", tier="tile"),
    PaneSpec(id="diagram", label="结构图", kind="diagram", tier="tile"),
    PaneSpec(id="chart", label="数据图", kind="chart", tier="tile"),
    PaneSpec(id="video", label="视频", kind="video", tier="stage"),
    PaneSpec(id="web", label="网页", kind="web", ring=1, tier="stage"),
    PaneSpec(id="folder", label="文件夹", kind="folder", ring=1, tier="tile"),
    PaneSpec(id="timer", label="计时器", kind="timer", ring=1, tier="float"),
    PaneSpec(id="note", label="便签", kind="note", tier="float"),
]

# pane 类型 id → 承载内容实例的 list 字段;冒头/角标全部由这张表推导
# (timer 无内容列表,不在此表:永不产生浮卡,shrink 即收回轨道)
PANE_CONTENT_FIELDS = {
    "text": "texts",
    "image": "images",
    "diagram": "diagrams",
    "chart": "charts",
    "video": "videos",
    "web": "web_urls",
    "folder": "folders",
    "note": "notes",
}
CONTENT_FIELD_PANES = {v: k for k, v in PANE_CONTENT_FIELDS.items()}


# ── SVG 字形(stroke 跟随 currentColor)──
GLYPH_TEXT = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"'
    ' stroke-linecap="round"><path d="M4 6h16M4 12h16M4 18h10"/></svg>'
)
GLYPH_IMAGE = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"'
    ' stroke-linecap="round" stroke-linejoin="round">'
    '<rect x="3" y="4" width="18" height="16" rx="3"/><circle cx="9" cy="10" r="1.6"/>'
    '<path d="M4.5 18.5 10 13l4 4 3-3 2.5 2.5"/></svg>'
)
GLYPH_VIDEO = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"'
    ' stroke-linecap="round" stroke-linejoin="round">'
    '<rect x="3" y="5" width="18" height="14" rx="3"/><path d="m10 9.5 5 2.5-5 2.5z"/></svg>'
)
GLYPH_WEB = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"'
    ' stroke-linecap="round" stroke-linejoin="round">'
    '<circle cx="12" cy="12" r="9"/><path d="M3 12h18"/>'
    '<path d="M12 3c2.5 2.6 3.9 5.7 3.9 9s-1.4 6.4-3.9 9c-2.5-2.6-3.9-5.7-3.9-9S9.5 5.6 12 3z"/></svg>'
)
GLYPH_FOLDER = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"'
    ' stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M3 7a2 2 0 0 1 2-2h4.2l2 2.4H19a2 2 0 0 1 2 2V17a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/></svg>'
)
GLYPH_FILE = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"'
    ' stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M7 2.5h6.5L19 8v11.5a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2v-15a2 2 0 0 1 2-2z"/>'
    '<path d="M13.5 2.5V8H19"/></svg>'
)
GLYPH_TIMER = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"'
    ' stroke-linecap="round" stroke-linejoin="round">'
    '<circle cx="12" cy="13.5" r="7.5"/><path d="M12 10v3.5l2.6 2.6M9.5 2.5h5"/></svg>'
)
GLYPH_DIAGRAM = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"'
    ' stroke-linecap="round" stroke-linejoin="round">'
    '<rect x="3" y="3.5" width="7" height="5.5" rx="1.5"/>'
    '<rect x="14" y="15" width="7" height="5.5" rx="1.5"/>'
    '<path d="M6.5 9v5a2 2 0 0 0 2 2H14"/></svg>'
)
GLYPH_CHART = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"'
    ' stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M4 4v15.5h16"/><path d="m7 14 4-4.5 3 2.5 5-6"/></svg>'
)
GLYPH_NOTE = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"'
    ' stroke-linecap="round" stroke-linejoin="round">'
    '<rect x="4" y="3" width="16" height="18" rx="3"/>'
    '<path d="m4 15 3-3 2 2 4-4 3 3"/><circle cx="8.5" cy="9" r="1"/></svg>'
)
