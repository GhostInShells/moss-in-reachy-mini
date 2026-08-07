"""Desktop 呈现层契约:DesktopUI 抽象基类、平台 factory、MOSS GUI app 窗口上报 helper。

DesktopUI 只管 UI 呈现(show/hide/focus/layout...),没有 quit——进程生死归
AppHub。方法全部同步(平台 API 本质同步且 AX 调用慢),channel 层用
asyncio.to_thread 包装,不阻塞事件循环。
"""

import abc
import json
import os
import sys
from typing import TYPE_CHECKING

from framework.desktop.models import DesktopAppsConfig, ScreenInfo, WindowInfo

if TYPE_CHECKING:
    from ghoshell_moss.core.blueprint.matrix import Matrix

# Matrix Cache KV:JSON dict {fullname: {"pid": int, "window_title": str}}
# 不用 hash map——Cache 契约没有枚举成员的方法,desktop 侧需要全量读
DESKTOP_WINDOWS_CACHE_KEY = "desktop.windows"
_DESKTOP_WINDOWS_CACHE_LOCK = "desktop.windows.lock"


class DesktopUI(abc.ABC):
    """跨平台桌面窗口呈现层。纯呈现语义,不碰进程生死。"""

    @abc.abstractmethod
    def check_permission(self) -> str | None:
        """探测平台授权。已授权返回 None,否则返回指路修复的错误文案。"""

    @abc.abstractmethod
    def screens(self) -> list[ScreenInfo]:
        """所有显示器信息,主屏在前。"""

    @abc.abstractmethod
    def windows(self) -> list[WindowInfo]:
        """所有 on-screen 普通窗口,z-order 前→后。"""

    @abc.abstractmethod
    def windows_all(self) -> list[WindowInfo]:
        """所有 Space 的普通窗口(含当前 Space 看不到的),用于补全屏幕标注。"""

    @abc.abstractmethod
    def window_frame(self, pid: int) -> tuple[float, float, float, float] | None:
        """AX 读回主窗口 frame (x, y, w, h),跨 Space 可靠(真坐标)。

        用于定位"窗口当前在哪块屏上":on-screen CG 清单只反映当前 Space,
        CG all 对非当前 Space 的窗口报偏移坐标,AX 才是真位置。
        窗口不可用(无窗/隐藏)返回 None。
        """

    @abc.abstractmethod
    def running_pid(self, app_name: str) -> int | None:
        """按应用本地化名找运行中进程的 pid(含已 hide 的 app),找不到返回 None。"""

    @abc.abstractmethod
    def has_window(self, pid: int) -> bool:
        """该进程是否已有可操作的窗口(刚 launch 的进程可能窗口未建)。"""

    @abc.abstractmethod
    def activate(self, pid: int) -> None:
        """置顶激活该 app。"""

    @abc.abstractmethod
    def deactivate(self, pid: int) -> None:
        """让出前台,窗口留在原处(激活 z-order 下一个 app)。"""

    @abc.abstractmethod
    def hide(self, pid: int) -> None:
        """app 级隐身:UI 消失,进程活着。"""

    @abc.abstractmethod
    def unhide(self, pid: int) -> None:
        """撤销 hide,窗口回到桌面。"""

    @abc.abstractmethod
    def minimize(self, pid: int) -> None:
        """主窗口收进任务栏/Dock。"""

    @abc.abstractmethod
    def restore(self, pid: int) -> None:
        """从任务栏/Dock 恢复主窗口并激活。"""

    @abc.abstractmethod
    def set_frame(
        self, pid: int, x: float, y: float, width: float, height: float,
        animate: bool = True,
    ) -> None:
        """移动+缩放主窗口。animate 时平滑拖拽(smoothstep,按真实流逝时间插值)。"""

    @abc.abstractmethod
    def launch(self, bundle: str) -> None:
        """平台级"打开应用"(macOS open -a)。异步生效,不等窗口出现。"""


def new_desktop_ui(config: DesktopAppsConfig | None = None) -> DesktopUI:
    """按当前平台选 DesktopUI 实现。config 携带动画速度等平台无关的呈现参数。"""
    if sys.platform == "darwin":
        from framework.desktop.macos import MacOSDesktopUI

        return MacOSDesktopUI(config=config)
    raise NotImplementedError(f"DesktopUI 暂无 {sys.platform} 实现")


def register_window(
    fullname: str, *, window_title: str = "", matrix: "Matrix | None" = None
) -> None:
    """MOSS GUI app 建窗后调用:把 {pid, window_title} 上报 Matrix Cache。

    desktop channel 读此表,把窗口清单里对应窗口标注为该 fullname 的 MOSS app。
    desktop 与 AppHub 各自单向读对方事实,互不发命令。
    """
    if matrix is None:
        from ghoshell_moss.core.blueprint.matrix import Matrix

        matrix = Matrix.discover()
    cache = matrix.session.cache
    with cache.locked(_DESKTOP_WINDOWS_CACHE_LOCK, overdue=5):
        data = json.loads(cache.get(DESKTOP_WINDOWS_CACHE_KEY) or "{}")
        data[fullname] = {"pid": os.getpid(), "window_title": window_title}
        cache.set(DESKTOP_WINDOWS_CACHE_KEY, json.dumps(data, ensure_ascii=False))
