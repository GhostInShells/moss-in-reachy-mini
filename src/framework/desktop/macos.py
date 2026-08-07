"""macOS DesktopUI 实现:Quartz 读窗口列表 + Accessibility API 写位置/尺寸。

吸收自 mac_ui/main.py 原型(已在豆包上验证)。AX 写操作硬依赖「辅助功能」授权。
已验证的坑:AX 调用本身慢,动画每帧按已流逝时间取进度而非固定步长,时长才准确。
"""

import subprocess
import time

import Quartz
from AppKit import NSRunningApplication, NSScreen, NSWorkspace
from ApplicationServices import (
    AXIsProcessTrusted,
    AXUIElementCopyAttributeValue,
    AXUIElementCreateApplication,
    AXUIElementSetAttributeValue,
    AXValueCreate,
    AXValueGetValue,
    kAXMinimizedAttribute,
    kAXPositionAttribute,
    kAXSizeAttribute,
    kAXValueCGPointType,
    kAXValueCGSizeType,
    kAXWindowsAttribute,
)
from Quartz import CGPoint, CGSize

from framework.desktop.contract import DesktopUI
from framework.desktop.models import DesktopAppsConfig, ScreenInfo, WindowInfo

_PERMISSION_HINT = (
    "macOS「辅助功能」权限未授予,无法操作窗口。"
    "请在 系统设置 → 隐私与安全性 → 辅助功能 中勾选运行 MOSS 的终端/应用,然后重启进程。"
)


class MacOSDesktopUI(DesktopUI):
    def __init__(self, config: DesktopAppsConfig | None = None):
        self._config = config or DesktopAppsConfig()

    def check_permission(self) -> str | None:
        return None if AXIsProcessTrusted() else _PERMISSION_HINT

    def screens(self) -> list[ScreenInfo]:
        main_frame = NSScreen.mainScreen().frame()
        main_h = main_frame.size.height

        def to_top_left_y(ns_y: float, height: float) -> float:
            # NSScreen 全局坐标原点在主屏左下,CG/AX 在主屏左上
            return main_h - (ns_y + height)

        result = []
        for i, screen in enumerate(NSScreen.screens()):
            frame = screen.frame()
            vis = screen.visibleFrame()
            result.append(
                ScreenInfo(
                    index=i,
                    width=frame.size.width,
                    height=frame.size.height,
                    frame_x=frame.origin.x,
                    frame_y=to_top_left_y(frame.origin.y, frame.size.height),
                    avail_x=vis.origin.x,
                    avail_y=to_top_left_y(vis.origin.y, vis.size.height),
                    avail_width=vis.size.width,
                    avail_height=vis.size.height,
                    main=(frame.origin.x == 0 and frame.origin.y == 0),
                )
            )
        result.sort(key=lambda s: not s.main)
        return result

    def windows(self) -> list[WindowInfo]:
        return self._window_infos(
            Quartz.kCGWindowListOptionOnScreenOnly
            | Quartz.kCGWindowListExcludeDesktopElements
        )

    def windows_all(self) -> list[WindowInfo]:
        """全 Space 的普通窗口(含其他 Space 的),用于补全 moss 窗口的屏幕标注。"""
        return self._window_infos(
            Quartz.kCGWindowListOptionAll | Quartz.kCGWindowListExcludeDesktopElements
        )

    def _window_infos(self, options) -> list[WindowInfo]:
        window_list = Quartz.CGWindowListCopyWindowInfo(options, Quartz.kCGNullWindowID)
        windows = []
        for win in window_list or []:
            # layer 0 才是普通应用窗口,排除菜单栏图标、Dock 等
            if win.get(Quartz.kCGWindowLayer, 0) != 0:
                continue
            bounds = win[Quartz.kCGWindowBounds]
            windows.append(
                WindowInfo(
                    wid=win[Quartz.kCGWindowNumber],
                    pid=win[Quartz.kCGWindowOwnerPID],
                    owner=win.get(Quartz.kCGWindowOwnerName, ""),
                    x=bounds["X"],
                    y=bounds["Y"],
                    width=bounds["Width"],
                    height=bounds["Height"],
                )
            )
        return windows

    def running_pid(self, app_name: str) -> int | None:
        if not app_name:
            return None
        # 优先扫全量窗口列表(实时):NSWorkspace.runningApplications 在无
        # NSRunLoop 的进程里是陈旧快照,launch 后查不到新进程
        options = Quartz.kCGWindowListOptionAll | Quartz.kCGWindowListExcludeDesktopElements
        for win in Quartz.CGWindowListCopyWindowInfo(options, Quartz.kCGNullWindowID) or []:
            if win.get(Quartz.kCGWindowLayer, 0) != 0:
                continue
            if app_name in win.get(Quartz.kCGWindowOwnerName, ""):
                return win[Quartz.kCGWindowOwnerPID]
        # 兜底:无窗口的运行中进程只有 NSWorkspace 能找到
        for app in NSWorkspace.sharedWorkspace().runningApplications():
            if app_name in (app.localizedName() or ""):
                return app.processIdentifier()
        return None

    def has_window(self, pid: int) -> bool:
        app_ref = AXUIElementCreateApplication(pid)
        err, ax_windows = AXUIElementCopyAttributeValue(
            app_ref, kAXWindowsAttribute, None
        )
        return err == 0 and bool(ax_windows)

    def activate(self, pid: int) -> None:
        app = self._running_app(pid)
        if app is not None:
            app.activateWithOptions_(0)

    def deactivate(self, pid: int) -> None:
        # macOS 无直接 blur API:激活 z-order 下一个 app,窗口留在原处
        for win in self.windows():
            if win.pid != pid:
                self.activate(win.pid)
                return

    def hide(self, pid: int) -> None:
        app = self._running_app(pid)
        if app is not None:
            app.hide()

    def unhide(self, pid: int) -> None:
        app = self._running_app(pid)
        if app is not None:
            app.unhide()

    def minimize(self, pid: int) -> None:
        window = self._ax_window(pid)
        AXUIElementSetAttributeValue(window, kAXMinimizedAttribute, True)

    def restore(self, pid: int) -> None:
        window = self._ax_window(pid)
        AXUIElementSetAttributeValue(window, kAXMinimizedAttribute, False)
        self.activate(pid)

    def set_frame(
        self, pid: int, x: float, y: float, width: float, height: float,
        animate: bool = True,
    ) -> None:
        window = self._ax_window(pid)
        current = next((w for w in self.windows() if w.pid == pid), None)
        if not animate or current is None:
            self._apply_frame(window, x, y, width, height, resize=True)
            return
        self._animate(window, current, x, y, width, height)

    def launch(self, bundle: str) -> None:
        subprocess.run(["open", "-a", bundle], check=True)

    def window_frame(self, pid: int) -> tuple[float, float, float, float] | None:
        """AX 读回主窗口 frame,跨 Space 返回真坐标。窗口不可用返回 None。"""
        try:
            window = self._ax_window(pid)
            _, posv = AXUIElementCopyAttributeValue(window, kAXPositionAttribute, None)
            _, sizev = AXUIElementCopyAttributeValue(window, kAXSizeAttribute, None)
            _, pt = AXValueGetValue(posv, kAXValueCGPointType, None)
            _, sz = AXValueGetValue(sizev, kAXValueCGSizeType, None)
            return pt.x, pt.y, sz.width, sz.height
        except RuntimeError:
            return None

    # --- helpers -------------------------------------------------

    @staticmethod
    def _running_app(pid: int):
        # 按 pid 直接构造,不走 runningApplications 列表(无 NSRunLoop 时列表陈旧)
        return NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)

    @staticmethod
    def _ax_window(pid: int):
        app_ref = AXUIElementCreateApplication(pid)
        err, ax_windows = AXUIElementCopyAttributeValue(
            app_ref, kAXWindowsAttribute, None
        )
        if err != 0:
            raise RuntimeError(f"无法获取窗口列表 (AX err={err})。{_PERMISSION_HINT}")
        if not ax_windows:
            raise RuntimeError("该应用当前没有可操作的窗口(可能已隐藏或未打开主窗口)")
        # 多窗口 app 取主窗口(AX 列表第一个)
        return ax_windows[0]

    @staticmethod
    def _apply_frame(window, x: float, y: float, width: float, height: float, *, resize: bool) -> None:
        pos = AXValueCreate(kAXValueCGPointType, CGPoint(x, y))
        AXUIElementSetAttributeValue(window, kAXPositionAttribute, pos)
        if resize:
            size = AXValueCreate(kAXValueCGSizeType, CGSize(width, height))
            AXUIElementSetAttributeValue(window, kAXSizeAttribute, size)

    def _animate(
        self, window, current: WindowInfo,
        x: float, y: float, width: float, height: float,
    ) -> None:
        x0, y0, w0, h0 = current.x, current.y, current.width, current.height
        resizing = (w0 != width or h0 != height)
        distance = max(
            ((x - x0) ** 2 + (y - y0) ** 2) ** 0.5,
            abs(width - w0),
            abs(height - h0),
        )
        duration = max(0.1, distance / self._config.animation_speed)
        start = time.monotonic()
        while True:
            t = min(1.0, (time.monotonic() - start) / duration)
            e = t * t * (3 - 2 * t)  # smoothstep 缓动
            self._apply_frame(
                window,
                x0 + (x - x0) * e,
                y0 + (y - y0) * e,
                w0 + (width - w0) * e,
                h0 + (height - h0) * e,
                resize=resizing,
            )
            if t >= 1.0:
                break
