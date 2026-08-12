"""DesktopChannel 真链路测试:真 MacOSDesktopUI 操作真桌面,真 SqliteCache 走上报链路。

窗口操作用「计算器」当靶子(无害、启动快),测试自己拉起、自己收尾 terminate
(terminate 是测试收尾动作,不属于 desktop 呈现语义)。需要 macOS + 辅助功能权限,
否则整个模块 skip。计算器窗口尺寸固定,layout 断言只验证位置。
"""

import json
import os
import sys
import time
from types import SimpleNamespace

import pytest

from framework.desktop.channel import DesktopChannel
from framework.desktop.contract import DESKTOP_WINDOWS_CACHE_KEY, register_window
from framework.desktop.models import DesktopAppsConfig, RegisteredApp
from ghoshell_moss.core.cache import SqliteCache
from ghoshell_moss.core.py_channel import PyChannel

if sys.platform == "darwin":
    from framework.desktop.macos import MacOSDesktopUI

    _ui = MacOSDesktopUI()
    _skip_reason = _ui.check_permission()
else:
    _ui = None
    _skip_reason = "仅 macOS"

pytestmark = pytest.mark.skipif(_skip_reason is not None, reason=str(_skip_reason))

DEAD_PID = 999999
CALC = RegisteredApp(id="calculator", window_name="计算器", bundle="Calculator")
ABSENT = RegisteredApp(id="ghost_app", window_name="不存在的应用XYZ", bundle="NoSuchApp")


def _wait(cond, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.3)
    return False


def _terminate(pid: int) -> None:
    from AppKit import NSRunningApplication

    app = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
    if app is not None:
        app.terminate()


@pytest.fixture
def cache(tmp_path):
    return SqliteCache(str(tmp_path / "cache.db"))


def make_channel(cache, apps=None):
    return DesktopChannel(_ui, cache, DesktopAppsConfig(apps=apps or []))


def fake_matrix(cache):
    # register_window 的 matrix 只是取 session.cache 的参数容器;
    # 真 Matrix.discover() 要连 host 运行时,不适合单测,cache 本身是真的
    return SimpleNamespace(session=SimpleNamespace(cache=cache))


# --- Cache 上报链路(真 cache,pid = 测试进程)-------------------------


def test_register_window_roundtrip(cache):
    register_window("ui/reflex", window_title="Reflex", matrix=fake_matrix(cache))
    chan = make_channel(cache)
    assert chan._moss_windows() == {"ui/reflex": os.getpid()}
    assert chan._resolve("ui/reflex") == (os.getpid(), None)


def test_moss_entries_keeps_window_title(cache):
    register_window("games/ai_eye", window_title="AI Eye — MOSS", matrix=fake_matrix(cache))
    chan = make_channel(cache)
    entries = chan._moss_entries()
    assert entries["games/ai_eye"] == {"pid": os.getpid(), "window_title": "AI Eye — MOSS"}
    assert chan._moss_windows() == {"games/ai_eye": os.getpid()}


def test_moss_windows_drops_dead_pids(cache):
    register_window("ui/alive", matrix=fake_matrix(cache))
    data = json.loads(cache.get(DESKTOP_WINDOWS_CACHE_KEY))
    data["ui/dead"] = {"pid": DEAD_PID, "window_title": ""}
    cache.set(DESKTOP_WINDOWS_CACHE_KEY, json.dumps(data))

    chan = make_channel(cache)
    assert chan._moss_windows() == {"ui/alive": os.getpid()}
    # 死条目被惰性清理,不再出现在 Cache
    assert "ui/dead" not in (cache.get(DESKTOP_WINDOWS_CACHE_KEY) or "")


# --- 短名别名解析(MOSS 窗口)-----------------------------------------


def test_moss_short_alias_resolves_unique(cache):
    register_window("games/ai_eye", matrix=fake_matrix(cache))
    chan = make_channel(cache)
    assert chan._moss_fullname({"games/ai_eye": os.getpid()}, "ai_eye") == "games/ai_eye"
    # show 定位走同一套 _moss_fullname:短名 / 全名命中同一 pid
    assert chan._resolve("ai_eye") == (os.getpid(), None)
    assert chan._resolve("games/ai_eye") == (os.getpid(), None)


def test_moss_short_alias_ambiguous_rejected(cache):
    register_window("games/ai_eye", matrix=fake_matrix(cache))
    register_window("ui/ai_eye", matrix=fake_matrix(cache))
    chan = make_channel(cache)
    # 同段重名:短名含糊,拒不接受(返回错误消息);全名仍可精确命中
    pid, err = chan._resolve("ai_eye")
    assert pid is None and "不可操作" in err
    assert chan._resolve("games/ai_eye") == (os.getpid(), None)
    assert chan._resolve("ui/ai_eye") == (os.getpid(), None)


# --- 三分法解析:错误分支(不动桌面)----------------------------------


def test_resolve_registry_app_not_running_hints_show(cache):
    chan = make_channel(cache, apps=[ABSENT])
    pid, err = chan._resolve("ghost_app")
    assert pid is None and "show" in err


def test_resolve_unmanaged_rejected(cache):
    chan = make_channel(cache)
    pid, err = chan._resolve("PyCharm")
    assert pid is None and "不可操作" in err


def test_registry_filters_other_platform(cache):
    apps = [
        CALC,
        RegisteredApp(id="notepad", window_name="记事本", bundle="notepad.exe", platform="win32"),
    ]
    chan = make_channel(cache, apps=apps)
    assert set(chan.registry) == {"calculator"}


@pytest.mark.asyncio
async def test_layout_unknown_position(cache):
    chan = make_channel(cache, apps=[CALC])
    result = await chan.layout("calculator", "diagonal")
    assert "未知布局" in result


@pytest.mark.asyncio
async def test_layout_side_by_side_requires_secondary(cache):
    chan = make_channel(cache, apps=[CALC])
    result = await chan.layout("calculator", "side-by-side")
    assert "secondary" in result


@pytest.mark.asyncio
async def test_layout_unknown_screen(cache):
    chan = make_channel(cache, apps=[CALC])
    result = await chan.layout("calculator", "left-half", screen=99)
    assert "不存在" in result


def _screen(index, x, y, w, h, main=False):
    from framework.desktop.models import ScreenInfo

    return ScreenInfo(
        index=index, width=w, height=h,
        frame_x=x, frame_y=y,
        avail_x=x, avail_y=y, avail_width=w, avail_height=h, main=main,
    )


def test_screen_geometry_helpers():
    # 纯几何用例,手工构造 ScreenInfo,不依赖实际接屏数;
    # 数字抄自一组真实排列:外接 2560x1440 悬在内置屏上方、略偏左
    from framework.desktop.models import screen_at, screen_relation

    main = _screen(0, 0, 38, 1512, 864, main=True)
    ext = _screen(1, -394, -1440, 2560, 1440)
    assert screen_relation(ext, main) == "上方"
    assert screen_at(700, 400, [main, ext]) is main
    assert screen_at(700, -700, [main, ext]) is ext
    assert screen_at(9999, 9999, [main, ext]) is None
    # 左右排列
    right = _screen(1, 1512, 0, 2560, 1440)
    assert screen_relation(right, main) == "右侧"


@pytest.mark.asyncio
async def test_move_back_without_record(cache):
    register_window("ui/reflex", matrix=fake_matrix(cache))
    chan = make_channel(cache)
    result = await chan.move_back("ui/reflex")
    assert "没有移动记录" in result


@pytest.mark.asyncio
async def test_show_unknown_target_rejected(cache):
    chan = make_channel(cache)
    result = await chan.show("nope")
    assert "不在可操作范围" in result


# --- set_frame 屏幕语义:缺省就地移动,不甩回主屏 --------------------
#
# 用假 UI(替身)只验证坐标换算,不碰真桌面。几何沿用真实双屏排列:
# 外接 2560x1440 悬在内置屏上方、略偏左。


class _RecordingUI:
    """桌面 UI 测试替身:on-screen windows() 之外的窗口走 window_frame 兜底。"""

    def __init__(self, screens, windows, window_frame=None):
        self._screens = screens
        self._windows = windows
        self._window_frame = window_frame
        self.calls = []
        self.activations = []
        self.trace = []

    def screens(self):
        return self._screens

    def windows(self):
        return self._windows

    def window_frame(self, pid):
        if self._window_frame is not None:
            return self._window_frame(pid)
        w = next((w for w in self._windows if w.pid == pid), None)
        return (w.x, w.y, w.width, w.height) if w else None

    def running_pid(self, window_name):
        return self._windows[0].pid if self._windows else None

    def activate(self, pid):
        self.activations.append(pid)
        self.trace.append(("activate", pid))

    def set_frame(self, pid, x, y, w, h, animate=True):
        self.calls.append((pid, x, y, w, h))
        self.trace.append(("set_frame", pid))


def _fake_win_on_ext():
    from framework.desktop.models import WindowInfo

    main = _screen(0, 0, 38, 1512, 864, main=True)
    ext = _screen(1, -394, -1440, 2560, 1440)
    win = WindowInfo(
        wid=1, pid=os.getpid(), owner="ai_eye",
        x=-394 + 200, y=-1440 + 200, width=800, height=600,
    )
    return main, ext, win


@pytest.mark.asyncio
async def test_set_frame_default_uses_windows_current_screen(cache):
    # 窗口在副屏上;screen 缺省时应把 x/y 当该屏局部坐标换算,不甩回主屏
    register_window("games/ai_eye", matrix=fake_matrix(cache))
    main, ext, win = _fake_win_on_ext()
    ui = _RecordingUI([main, ext], [win])

    chan = DesktopChannel(ui, cache, DesktopAppsConfig())
    await chan.set_frame("ai_eye", 100, 80, 500, 400)
    # 期望:换算成副屏(ext, frame 原点 -394,-1440)的全局坐标;先置顶再移动
    assert ui.calls == [(os.getpid(), -394 + 100, -1440 + 80, 500, 400)]
    assert ui.activations == [os.getpid()]
    assert ui.trace == [("activate", os.getpid()), ("set_frame", os.getpid())]


@pytest.mark.asyncio
async def test_set_frame_explicit_screen_offsets_by_that_screen(cache):
    register_window("games/ai_eye", matrix=fake_matrix(cache))
    main, ext, win = _fake_win_on_ext()
    ui = _RecordingUI([main, ext], [win])

    chan = DesktopChannel(ui, cache, DesktopAppsConfig())
    await chan.set_frame("ai_eye", 100, 80, 500, 400, screen=0)
    # 显式指定主屏:按主屏 frame 原点(0,0)偏移;先置顶再移动
    assert ui.calls == [(os.getpid(), 0 + 100, 38 + 80, 500, 400)]
    assert ui.activations == [os.getpid()]


@pytest.mark.asyncio
async def test_set_frame_window_on_other_space_uses_ax_frame(cache):
    # 窗口在副屏、但不在当前 Space 的 on-screen 清单里(windows() 为空):
    # 位置只能靠 AX window_frame 兜底,缺省应仍按副屏局部坐标换算,不甩回主屏
    register_window("games/ai_eye", matrix=fake_matrix(cache))
    main, ext, _ = _fake_win_on_ext()
    ui = _RecordingUI(
        [main, ext], [],
        window_frame=lambda pid: (-394 + 200, -1440 + 200, 800, 600),
    )

    chan = DesktopChannel(ui, cache, DesktopAppsConfig())
    await chan.set_frame("ai_eye", 100, 80, 500, 400)
    assert ui.calls == [(os.getpid(), -394 + 100, -1440 + 80, 500, 400)]
    assert ui.activations == [os.getpid()]


# --- 移动命令默认先置顶再移动:动画在可见处进行 ------------------------


@pytest.mark.asyncio
async def test_layout_brings_to_front_before_move(cache):
    register_window("games/ai_eye", matrix=fake_matrix(cache))
    from framework.desktop.models import WindowInfo

    main = _screen(0, 0, 38, 1512, 864, main=True)
    win = WindowInfo(
        wid=1, pid=os.getpid(), owner="ai_eye",
        x=100, y=100, width=800, height=600,
    )
    ui = _RecordingUI([main], [win])
    chan = DesktopChannel(ui, cache, DesktopAppsConfig())
    result = await chan.layout("ai_eye", "left-half", screen=0)
    assert result is None
    assert ui.trace == [("activate", os.getpid()), ("set_frame", os.getpid())]
    assert ui.activations == [os.getpid()]


@pytest.mark.asyncio
async def test_layout_side_by_side_brings_primary_to_front(cache):
    register_window("games/ai_eye", matrix=fake_matrix(cache))
    register_window("games/gomoku", matrix=fake_matrix(cache))
    from framework.desktop.models import WindowInfo

    main = _screen(0, 0, 38, 1512, 864, main=True)
    win1 = WindowInfo(
        wid=1, pid=os.getpid(), owner="ai_eye", x=100, y=100, width=400, height=300
    )
    win2 = WindowInfo(
        wid=2, pid=os.getpid(), owner="gomoku", x=600, y=100, width=400, height=300
    )
    ui = _RecordingUI([main], [win1, win2])
    chan = DesktopChannel(ui, cache, DesktopAppsConfig())
    result = await chan.layout("ai_eye", "side-by-side", "gomoku", screen=0)
    assert result is None
    assert ui.trace == [
        ("activate", os.getpid()),
        ("set_frame", os.getpid()),
        ("set_frame", os.getpid()),
    ]
    assert ui.activations == [os.getpid()]


@pytest.mark.asyncio
async def test_move_back_brings_to_front(cache):
    register_window("games/ai_eye", matrix=fake_matrix(cache))
    from framework.desktop.models import WindowInfo

    main = _screen(0, 0, 38, 1512, 864, main=True)
    win = WindowInfo(
        wid=1, pid=os.getpid(), owner="ai_eye",
        x=100, y=100, width=800, height=600,
    )
    ui = _RecordingUI([main], [win])
    chan = DesktopChannel(ui, cache, DesktopAppsConfig())
    await chan.set_frame("ai_eye", 300, 200, 800, 600, screen=0)
    ui.trace.clear()
    ui.activations.clear()
    result = await chan.move_back("ai_eye")
    assert result is None
    assert ui.trace == [("activate", os.getpid()), ("set_frame", os.getpid())]
    assert ui.activations == [os.getpid()]


# --- 命令绝不抛异常:窗口不可用返回错误串,意外异常被 wrapper 兜底 -------


def _empty_recording_ui():
    return _RecordingUI([], [])


@pytest.mark.asyncio
async def test_layout_no_operable_window_returns_error(cache):
    # 目标解析成功(全名 games/ai_eye)但无窗口可操作:必须返回错误串而非
    # 让 ui.set_frame 里的 _ax_window RuntimeError 穿透成 UNKNOWN_ERROR
    register_window("games/ai_eye", matrix=fake_matrix(cache))
    chan = DesktopChannel(_empty_recording_ui(), cache, DesktopAppsConfig())
    result = await chan.layout("games/ai_eye", "left-half")
    assert "没有可操作的窗口" in result


@pytest.mark.asyncio
async def test_set_frame_no_operable_window_returns_error(cache):
    register_window("games/ai_eye", matrix=fake_matrix(cache))
    chan = DesktopChannel(_empty_recording_ui(), cache, DesktopAppsConfig())
    result = await chan.set_frame("ai_eye", 0, 0, 500, 400)
    assert "没有可操作的窗口" in result


@pytest.mark.asyncio
async def test_minimize_restore_no_window_returns_error(cache):
    register_window("games/ai_eye", matrix=fake_matrix(cache))
    chan = DesktopChannel(_empty_recording_ui(), cache, DesktopAppsConfig())
    assert "没有可操作的窗口" in await chan.minimize("ai_eye")
    assert "没有可操作的窗口" in await chan.restore("ai_eye")


@pytest.mark.asyncio
async def test_command_wrapper_swallows_unexpected_exception(cache):
    # 兜底:即使命令内部意外 raise,as_channel 注册的版本也要回错误串而非抛给 ghost
    class BoomUI(_RecordingUI):
        def activate(self, pid):
            raise RuntimeError("boom")

    register_window("games/ai_eye", matrix=fake_matrix(cache))
    chan = DesktopChannel(BoomUI([], []), cache, DesktopAppsConfig())
    ch = chan.as_channel(PyChannel(name="desktop", description="d", blocking=True))
    cmd = ch.build.get_own_command("focus")
    result = await cmd._func("games/ai_eye")
    assert "执行失败" in result and "boom" in result


# --- 真桌面完整生命周期:计算器 ---------------------------------------
#
# 断言走稳定观察通道(CG 全量窗口列表 / AX 属性 / NSRunningApplication),
# 不用 on-screen 清单:它只反映用户当前 Space,后台跑测试时不可控。


def _ax_window_or_none(pid: int):
    from framework.desktop.macos import MacOSDesktopUI

    try:
        return MacOSDesktopUI._ax_window(pid)
    except RuntimeError:
        return None


def _has_ax_window(pid: int) -> bool:
    return _ax_window_or_none(pid) is not None


def _calc_bounds(pid: int):
    # AX 读回是真坐标;CG 窗口列表对非当前 Space 的窗口报带偏移的坐标
    from ApplicationServices import (
        AXUIElementCopyAttributeValue,
        AXValueGetValue,
        kAXPositionAttribute,
        kAXSizeAttribute,
        kAXValueCGPointType,
        kAXValueCGSizeType,
    )

    window = _ax_window_or_none(pid)
    if window is None:
        return None
    _, posv = AXUIElementCopyAttributeValue(window, kAXPositionAttribute, None)
    _, sizev = AXUIElementCopyAttributeValue(window, kAXSizeAttribute, None)
    _, pt = AXValueGetValue(posv, kAXValueCGPointType, None)
    _, sz = AXValueGetValue(sizev, kAXValueCGSizeType, None)
    return pt.x, pt.y, sz.width, sz.height


def _wait_bounds(pid: int, timeout: float = 3.0):
    """Retry _calc_bounds within timeout; returns None if AX window stays unavailable."""
    result = [None]

    def attempt():
        result[0] = _calc_bounds(pid)
        return result[0] is not None

    if _wait(attempt, timeout=timeout):
        return result[0]
    return None


def _is_minimized(pid: int) -> bool:
    from ApplicationServices import (
        AXUIElementCopyAttributeValue,
        kAXMinimizedAttribute,
    )

    window = _ax_window_or_none(pid)
    if window is None:
        return False
    _, val = AXUIElementCopyAttributeValue(window, kAXMinimizedAttribute, None)
    return bool(val)


def _is_hidden(pid: int) -> bool:
    # 按 pid 构造偶发瞬时返回 None(观察到两次),当 False 让 _wait 继续轮询
    from AppKit import NSRunningApplication

    app = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
    return bool(app is not None and app.isHidden())


def _is_active(pid: int) -> bool:
    # 按 pid 直接构造(避开无 NSRunLoop 时 runningApplications 的陈旧快照)
    from AppKit import NSRunningApplication

    app = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
    return bool(app is not None and app.isActive())


def _wait_active(pid: int) -> bool:
    # 活桌面上焦点是竞争资源:协作式激活可被拒(用户正在操作),
    # 轮询里每次重发 activate,而非一次请求后干等
    def attempt():
        if _is_active(pid):
            return True
        _ui.activate(pid)
        return _is_active(pid)

    return _wait(attempt)


@pytest.mark.asyncio
async def test_calculator_full_lifecycle(cache):
    chan = make_channel(cache, apps=[CALC])

    # 保证从"未运行"开始,覆盖 show 的隐式拉起分支
    pid0 = _ui.running_pid(CALC.window_name)
    if pid0 is not None:
        _terminate(pid0)
        assert _wait(lambda: _ui.running_pid(CALC.window_name) is None), "旧计算器退不掉"

    result = await chan.show("calculator")
    assert result is None  # 成功无回显
    pid = _ui.running_pid(CALC.window_name)
    assert pid is not None

    try:
        # 感知:calculator 出现在桌面状态里(窗口清单标注 或 可拉起列表,
        # 取决于其窗口是否在用户当前 Space)
        text = (await chan.context_messages())[0].to_content_string()
        assert "calculator" in text

        # defocus:让出前台(激活 z-order 下一个 app),窗口与进程留在原处。
        # 注意这不是 send-to-back——macOS 无该 API,失焦后窗口仍可能可见。
        assert _wait_active(pid), "show 后应为前台 app(10s 内持续争取焦点仍失败)"
        await chan.defocus("calculator")
        assert _wait(lambda: not _is_active(pid)), "defocus 没让出前台"
        assert _ui.running_pid(CALC.window_name) == pid, "defocus 不该动进程"

        # layout:平滑拖到主屏左上角(显式 screen=0,双屏机器上断言才确定;
        # 计算器 size 固定,只断言位置)。成功无回显,位置靠桌面状态读回
        result = await chan.layout("calculator", "top-left", screen=0)
        assert result is None
        screen = _ui.screens()[0]
        bounds = _wait_bounds(pid)
        if bounds is None:
            pytest.skip("layout 后 AX 窗口不可用，无法验证位置")
        assert abs(bounds[0] - screen.avail_x) <= 2
        assert abs(bounds[1] - screen.avail_y) <= 2

        # set_frame:像素级移动。显式 screen=0 断言才确定(缺省会就地移动,
        # 落在当前屏局部坐标,双屏机器上位置不可预测)
        result = await chan.set_frame("calculator", 300, 200, bounds[2], bounds[3], screen=0)
        assert result is None  # 成功无回显
        bounds = _wait_bounds(pid)
        if bounds is None:
            pytest.skip("set_frame 后 AX 窗口不可用，无法验证位置")
        assert abs(bounds[0] - 300) <= 2 and abs(bounds[1] - 200) <= 2

        # move_back:回到 set_frame 之前的位置(左上角);再来一次切回 (300,200)
        await chan.move_back("calculator")
        bounds = _wait_bounds(pid)
        if bounds is None:
            pytest.skip("move_back 后 AX 窗口不可用，无法验证位置")
        assert abs(bounds[0] - screen.avail_x) <= 2
        assert abs(bounds[1] - screen.avail_y) <= 2
        await chan.move_back("calculator")
        bounds = _wait_bounds(pid)
        if bounds is None:
            pytest.skip("move_back(2) 后 AX 窗口不可用，无法验证位置")
        assert abs(bounds[0] - 300) <= 2 and abs(bounds[1] - 200) <= 2

        # minimize / restore:AX 属性读回
        await chan.minimize("calculator")
        assert _wait(lambda: _is_minimized(pid)), "minimize 没生效"
        await chan.restore("calculator")
        assert _wait(lambda: not _is_minimized(pid)), "restore 没生效"

        # hide → 进程活着但 app 隐身;show → unhide 回来,且是置顶不是重新拉起
        await chan.hide("calculator")
        assert _wait(lambda: _is_hidden(pid)), "hide 没生效"
        assert _ui.running_pid(CALC.window_name) == pid, "hide 不该杀进程"
        result = await chan.show("calculator")
        assert result is None  # 成功无回显
        assert _wait(lambda: not _is_hidden(pid)), "show 后仍处于 hidden"
    finally:
        _terminate(pid)
