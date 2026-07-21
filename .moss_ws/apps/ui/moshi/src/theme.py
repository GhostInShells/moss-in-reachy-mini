"""MOSHI 主题 token — Apple 式深色。

设计原则（macOS / tvOS 隐喻）：
- 无框优先：层次靠间距、字号、透明度，不靠边框和盒子；
- 状态极小化：流指示器如菜单栏时间——极小但常在；
- 中性近黑底 + 白字灰阶 + 少量系统色点缀。
"""

# ── 底与文字 ─────────────────────────────────────────────────────
BG = "#0a0a0e"                             # 全局底色（壳、loading、webview 同色无缝）
TEXT_HI = "rgba(255, 255, 255, 0.92)"      # 主文字
TEXT_MID = "rgba(255, 255, 255, 0.55)"     # 次级
TEXT_LO = "rgba(255, 255, 255, 0.28)"      # 三级 / 空闲
HAIRLINE = "rgba(255, 255, 255, 0.07)"     # 发丝分隔线
MATERIAL = "rgba(26, 26, 30, 0.92)"        # 浮层材质（PiP）
MATERIAL_LT = "rgba(16, 16, 20, 0.72)"     # 字幕材质
IDLE_DOT = "#3a3a42"                       # 空闲指示点

# ── Apple 系统色（dark mode 变体）────────────────────────────────
ACCENT_BLUE = "#0A84FF"     # Mind Flow
ACCENT_TEAL = "#64D2FF"     # Hearing (primary)
ACCENT_TEAL_LO = "#3A8FBF"  # Hearing (ambient)
ACCENT_ORANGE = "#FF9F0A"   # Vision
ACCENT_PINK = "#FF375F"     # Vision 2
GOOD = "#30D158"
BAD = "#FF453A"

# ── 几何 ─────────────────────────────────────────────────────────
BAR_HEIGHT = 38      # 顶部状态栏（menu bar）
RADIUS = 12          # 浮层圆角
RADIUS_SM = 8
PIP_WIDTH = 280      # 画中画视觉小窗宽（16:9），与 RosterPanel 同宽对齐
PIP_INSET = 16       # PiP 距舞台边缘
SUBTITLE_HEIGHT = 72

# ── 字体 ─────────────────────────────────────────────────────────
# body 不指定 family：继承系统默认（macOS = SF / PingFang），最接近 Apple 原生
FONT_MONO = '"SF Mono", "Menlo", ui-monospace, monospace'


def mono_qss(size: int = 10, color: str = TEXT_LO, tracking: int = 1) -> str:
    return (
        f"color: {color}; font-family: {FONT_MONO}; font-size: {size}px;"
        f"letter-spacing: {tracking}px; background: transparent; border: none;"
    )


def body_qss(size: int = 12, color: str = TEXT_MID, weight: int = 400) -> str:
    return (
        f"color: {color}; font-size: {size}px; font-weight: {weight};"
        "background: transparent; border: none;"
    )
