"""Pane 数据定义 —— 类型注册表、视图模型、映射表与 SVG 字形。

layout.py(hook 推导)与 components.py(渲染)共用的公共底层,不 import 两者。
"""

from pydantic import BaseModel, Field


# ── Pane 定义 ──
class PaneSpec(BaseModel):
    """一个可注意的应用面板类型。kind 决定渲染方式,未知 kind 走通用壳。"""

    id: str = Field(description="pane 类型唯一 id")
    label: str = Field(description="显示名称")
    icon: str = Field(default="·", description="kind 未内置时的回退字形(单字符)")
    kind: str = Field(default="shell", description="渲染方式: text | image | video | web | shell")
    ring: int = Field(default=0, description="所在轨道: 0 内环 | 1 外环")


class ChipView(BaseModel):
    """轨道图标视图 = PaneSpec + 实例数量(推导,不存储)。"""

    id: str
    label: str
    icon: str = "·"
    kind: str = "shell"
    ring: int = 0
    count: int = 0


class AuxItem(BaseModel):
    """辅点窗视图:一个非焦点的内容实例(推导,不存储)。"""

    id: str  # "kind:index"
    kind: str
    index: int
    field: str  # 承载内容的 state 字段(关闭时定位用)
    label: str
    icon: str = "·"


DEFAULT_PANES = [
    PaneSpec(id="text", label="文本", kind="text"),
    PaneSpec(id="image", label="图片", kind="image"),
    PaneSpec(id="video", label="视频", kind="video"),
    PaneSpec(id="web", label="网页", kind="web", ring=1),
]

# pane 类型 id → 承载内容实例的 list 字段;冒头/角标/辅点全部由这张表推导
PANE_CONTENT_FIELDS = {
    "text": "texts",
    "image": "images",
    "video": "videos",
    "web": "web_urls",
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
GLYPH_SHRINK = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"'
    ' stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M9 4v5H4M15 4v5h5M9 20v-5H4M15 20v-5h5"/></svg>'
)
GLYPH_EXPAND = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"'
    ' stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/></svg>'
)
GLYPH_CLOSE = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"'
    ' stroke-linecap="round"><path d="M6 6l12 12M18 6L6 18"/></svg>'
)
