"""Desktop channel 的数据模型:窗口/屏幕信息、语义布局枚举、原生 app 注册表配置。"""

from dataclasses import dataclass
from enum import Enum

from ghoshell_moss.contracts import ConfigType
from pydantic import BaseModel, Field


class Layout(str, Enum):
    LEFT_HALF = "left-half"
    RIGHT_HALF = "right-half"
    TOP_LEFT = "top-left"
    TOP_RIGHT = "top-right"
    BOTTOM_LEFT = "bottom-left"
    BOTTOM_RIGHT = "bottom-right"
    CENTER = "center"
    FULLSCREEN = "fullscreen"
    SIDE_BY_SIDE = "side-by-side"


@dataclass
class WindowInfo:
    """一个 on-screen 普通窗口(z-order 前→后)。坐标系:主屏左上角为原点。"""

    wid: int
    pid: int
    owner: str
    x: float
    y: float
    width: float
    height: float


@dataclass
class ScreenInfo:
    """一块显示器。

    frame_x/y 是屏幕完整区域左上角在全局坐标系中的位置（主屏左上角为原点）。
    avail_* 是可用区域（排除菜单栏/Dock），同为全局坐标。
    本屏局部坐标 = 全局坐标 - (frame_x, frame_y)。
    """

    index: int
    width: float
    height: float
    frame_x: float
    frame_y: float
    avail_x: float
    avail_y: float
    avail_width: float
    avail_height: float
    main: bool


class RegisteredApp(BaseModel):
    """原生 app 注册表条目。

    window_name 用于匹配窗口 owner(本地化名,如"豆包"),bundle 用于平台级
    拉起(如 open -a 的 "Doubao"),两者运行时互相猜不到,必须都登记。
    """

    id: str
    window_name: str
    bundle: str
    platform: str = "darwin"


class DesktopAppsConfig(ConfigType):
    """可控原生 app 注册表:一行 YAML 换一个明确授权的可操作 app。"""

    @classmethod
    def conf_name(cls) -> str:
        return "desktop_apps"

    apps: list[RegisteredApp] = Field(default_factory=list)
    animation_speed: float = Field(
        default=1000.0, description="窗口平滑移动的标称速度(px/s),越大越快"
    )


def compute_layout_frame(
    layout: Layout, screen: ScreenInfo
) -> tuple[float, float, float, float]:
    """把语义布局换算为指定屏幕可用区域内的 (x, y, w, h)。side-by-side 不在此处理。"""
    ax, ay, aw, ah = screen.avail_x, screen.avail_y, screen.avail_width, screen.avail_height
    half_w, half_h = aw / 2, ah / 2
    match layout:
        case Layout.LEFT_HALF:
            return ax, ay, half_w, ah
        case Layout.RIGHT_HALF:
            return ax + half_w, ay, half_w, ah
        case Layout.TOP_LEFT:
            return ax, ay, half_w, half_h
        case Layout.TOP_RIGHT:
            return ax + half_w, ay, half_w, half_h
        case Layout.BOTTOM_LEFT:
            return ax, ay + half_h, half_w, half_h
        case Layout.BOTTOM_RIGHT:
            return ax + half_w, ay + half_h, half_w, half_h
        case Layout.CENTER:
            return ax + aw * 0.125, ay + ah * 0.125, aw * 0.75, ah * 0.75
        case Layout.FULLSCREEN:
            return ax, ay, aw, ah
        case _:
            raise ValueError(f"layout '{layout}' 不能直接换算单窗口 frame")


def screen_at(x: float, y: float, screens: list[ScreenInfo]) -> ScreenInfo | None:
    """点 (x, y) 落在哪块屏的可用区内(全局 top-left 坐标系),都不落返回 None。"""
    for s in screens:
        if (
            s.avail_x <= x < s.avail_x + s.avail_width
            and s.avail_y <= y < s.avail_y + s.avail_height
        ):
            return s
    return None


def screen_relation(screen: ScreenInfo, main: ScreenInfo) -> str:
    """副屏相对主屏的方位词(上方/下方/左侧/右侧),取中心点偏移的主导轴。"""
    dx = (screen.avail_x + screen.avail_width / 2) - (main.avail_x + main.avail_width / 2)
    dy = (screen.avail_y + screen.avail_height / 2) - (main.avail_y + main.avail_height / 2)
    if abs(dy) >= abs(dx):
        return "上方" if dy < 0 else "下方"
    return "左侧" if dx < 0 else "右侧"
