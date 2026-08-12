"""DesktopChannel:桌面窗口呈现层的 channel 体现。

- 命令全部纯呈现语义(show/hide/focus/defocus/minimize/restore/layout/set_frame),
  没有 quit——进程生死归 AppHub(apps channel)。
- 感知全开、控制收窄:context_messages 每轮注入屏幕 + 全量窗口清单,但可操作面
  = 注册表原生 app + Cache 上报的 MOSS GUI app,其余窗口只看不碰。
- 平台调用(AX 慢、动画阻塞)统一 asyncio.to_thread,不阻塞事件循环。
"""

import asyncio
import functools
import json
import logging
import os
import sys
import time

from ghoshell_container import IoCContainer
from ghoshell_moss import Message, PyChannel, Text
from ghoshell_moss.contracts import LoggerItf
from ghoshell_moss.contracts.cache import Cache

from framework.desktop.contract import (
    DESKTOP_WINDOWS_CACHE_KEY,
    DesktopUI,
    new_desktop_ui,
)
from framework.desktop.models import (
    DesktopAppsConfig,
    Layout,
    RegisteredApp,
    WindowInfo,
    compute_layout_frame,
    screen_at,
    screen_relation,
)

_SHOW_TIMEOUT = 15.0


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class DesktopChannel:
    def __init__(
        self,
        ui: DesktopUI,
        cache: Cache,
        config: DesktopAppsConfig,
        logger: LoggerItf = None,
    ):
        self.ui = ui
        self.cache = cache
        self.registry: dict[str, RegisteredApp] = {
            app.id: app for app in config.apps if app.platform == sys.platform
        }
        self.logger = logger or logging.getLogger("Desktop")
        # {app 标识: 上次移动前的 frame}——一格记忆,move_back 用;会话级,不落盘
        self._last_frames: dict[str, tuple[float, float, float, float]] = {}

    # --- 窗口宇宙三分:MOSS app / 注册表 app / 未纳管 ------------------

    def _moss_entries(self) -> dict[str, dict]:
        """Cache 上报的 {fullname: {"pid", "window_title"}},剔除已死进程。"""
        data = json.loads(self.cache.get(DESKTOP_WINDOWS_CACHE_KEY) or "{}")
        alive = {name: v for name, v in data.items() if _pid_alive(v["pid"])}
        if len(alive) != len(data):
            self.cache.set(
                DESKTOP_WINDOWS_CACHE_KEY,
                json.dumps(
                    {k: v for k, v in data.items() if k in alive}, ensure_ascii=False
                ),
            )
        return alive

    def _moss_windows(self) -> dict[str, int]:
        return {name: v["pid"] for name, v in self._moss_entries().items()}

    @staticmethod
    def _moss_fullname(moss: dict[str, int], target: str) -> str | None:
        """MOSS 窗口定位:精确 fullname,或唯一短名别名 → 规范 fullname。

        短名 = fullname 最后一段(如 'ai_eye' → 'games/ai_eye')。模型常按
        口语简称(如 app 面板里的名字)说话,全名反而记错;同段重名时拒不接受
        缩写,避免含糊。返回 None 表示不可定位。
        """
        if target in moss:
            return target
        cands = [full for full in moss if full.rsplit("/", 1)[-1] == target]
        return cands[0] if len(cands) == 1 else None

    def _resolve(self, target: str) -> tuple[int | None, str | None]:
        """target → (pid, None) 成功;或 (None, 错误消息)。

        不再 raise——命令错误作为返回值回给 ghost,避免打断当前轮回复。
        """
        moss = self._moss_windows()
        fullname = self._moss_fullname(moss, target)
        if fullname is not None:
            return moss[fullname], None
        app = self.registry.get(target)
        if app is not None:
            pid = self.ui.running_pid(app.window_name)
            if pid is None:
                return None, f"'{target}' 未在运行。可用 show('{target}') 拉起。"
            return pid, None
        return None, (
            f"'{target}' 不可操作。可操作对象 = MOSS 窗口 {sorted(moss)} "
            f"+ 注册表 app {sorted(self.registry)}。未注册窗口只能感知不能控制,"
            f"如需控制请让用户在 desktop_apps 配置里加一条注册表条目。"
        )

    # --- commands ----------------------------------------------------

    async def show(self, app: str) -> str | None:
        """把目标带到前台;已注册第三方 app 未运行时隐式拉起(open 应用并等窗口出现)。

        成功无回显(fire-and-forget);只有"发起启动但没等到窗口"才回显提示。
        幂等,无进程托管责任——MOSS app 的启动仍走 apps channel。

        :param app: MOSS app fullname(如 'ui/reflex')、唯一短名(如 'ai_eye')
            或注册表 app id(如 'doubao')。
        """
        moss = await asyncio.to_thread(self._moss_windows)
        fullname = self._moss_fullname(moss, app)
        if fullname is not None:
            pid = moss[fullname]
            await self._reveal(pid)
            return
        entry = self.registry.get(app)
        if entry is None:
            return (
                f"'{app}' 不在可操作范围(MOSS 窗口 {sorted(moss)} / "
                f"注册表 {sorted(self.registry)})。MOSS app 未启动请先 apps.start。"
            )
        pid = await asyncio.to_thread(self.ui.running_pid, entry.window_name)
        if pid is not None:
            await self._reveal(pid)
            return
        try:
            await asyncio.to_thread(self.ui.launch, entry.bundle)
        except Exception as e:
            return f"'{app}' 启动失败({entry.bundle}): {e}"
        pid = await self._wait_for_window(entry.window_name)
        if pid is None:
            return (
                f"'{app}' 已发起启动({entry.bundle}),但 {_SHOW_TIMEOUT:.0f}s 内"
                f"未等到窗口出现。可稍后重试 show,或检查应用是否安装。"
            )
        await asyncio.to_thread(self.ui.activate, pid)

    async def hide(self, app: str) -> str | None:
        """app 级隐身:UI 从桌面消失,进程活着。用 show 恢复。"""
        pid, err = await asyncio.to_thread(self._resolve, app)
        if err is not None:
            return err
        await asyncio.to_thread(self.ui.hide, pid)

    async def focus(self, app: str) -> str | None:
        """置顶激活目标窗口。"""
        pid, err = await asyncio.to_thread(self._resolve, app)
        if err is not None:
            return err
        await asyncio.to_thread(self.ui.activate, pid)

    async def defocus(self, app: str) -> str | None:
        """让目标让出前台,窗口留在原处。"""
        pid, err = await asyncio.to_thread(self._resolve, app)
        if err is not None:
            return err
        await asyncio.to_thread(self.ui.deactivate, pid)

    async def minimize(self, app: str) -> str | None:
        """把目标主窗口收进 Dock(≠ hide)。"""
        pid, err = await asyncio.to_thread(self._resolve, app)
        if err is not None:
            return err
        win = await self._window_of(pid)
        if win is None:
            return f"'{app}' 当前没有可操作的窗口(可能已隐藏或未打开主窗口)"
        await asyncio.to_thread(self.ui.minimize, pid)

    async def restore(self, app: str) -> str | None:
        """把目标主窗口从 Dock 恢复并激活。"""
        pid, err = await asyncio.to_thread(self._resolve, app)
        if err is not None:
            return err
        win = await self._window_of(pid)
        if win is None:
            return f"'{app}' 当前没有可操作的窗口(可能已隐藏或未打开主窗口)"
        await asyncio.to_thread(self.ui.restore, pid)

    async def layout(self, app: str, position: str, secondary: str = "", screen: int = -1) -> str | None:
        """语义布局:把窗口平滑拖到某块屏幕的指定区域(自动避开菜单栏/Dock),并带到前台。

        成功无回显(fire-and-forget),位置以每轮桌面状态为准。撤销移动用 move_back。

        :param app: 目标(MOSS fullname 或注册表 id)。
        :param position: left-half / right-half / top-left / top-right /
            bottom-left / bottom-right / center / fullscreen / side-by-side。
        :param secondary: position 为 side-by-side 时必填,app 居左、secondary 居右。
        :param screen: 目标屏幕序号,取桌面状态清单里的 `screen N`。
            默认 -1 = 在窗口当前所在的那块屏上布局(日常"挪到左半边"不用传);
            只有要把窗口挪去另一块屏(如"放到上方的外接屏")才指定序号。
        """
        try:
            lay = Layout(position)
        except ValueError:
            return f"未知布局 '{position}',可选: {[m.value for m in Layout]}"
        if lay is Layout.SIDE_BY_SIDE and not secondary:
            return "side-by-side 需要 secondary 参数(右侧 app)"
        screens = await asyncio.to_thread(self.ui.screens)
        if screen >= len(screens):
            return (
                f"屏幕 {screen} 不存在,当前共 {len(screens)} 块"
                f"(序号 0..{len(screens) - 1},见桌面状态清单)"
            )
        pid, err = await asyncio.to_thread(self._resolve, app)
        if err is not None:
            return err
        win = await self._window_of(pid)
        if win is None:
            return f"'{app}' 当前没有可操作的窗口(可能已隐藏或未打开主窗口)"
        if screen >= 0:
            target = screens[screen]
        else:
            target = (
                screen_at(win.x + win.width / 2, win.y + win.height / 2, screens)
            ) or screens[0]
        if lay is Layout.SIDE_BY_SIDE:
            pid2, err2 = await asyncio.to_thread(self._resolve, secondary)
            if err2 is not None:
                return err2
            win2 = await self._window_of(pid2)
            if win2 is None:
                return f"'{secondary}' 当前没有可操作的窗口(可能已隐藏或未打开主窗口)"
            self._remember(app, win)
            self._remember(secondary, win2)
            await asyncio.to_thread(self.ui.activate, pid)
            x, y, w, h = compute_layout_frame(Layout.LEFT_HALF, target)
            await asyncio.to_thread(self.ui.set_frame, pid, x, y, w, h)
            x, y, w, h = compute_layout_frame(Layout.RIGHT_HALF, target)
            await asyncio.to_thread(self.ui.set_frame, pid2, x, y, w, h)
            return
        self._remember(app, win)
        await asyncio.to_thread(self.ui.activate, pid)
        x, y, w, h = compute_layout_frame(lay, target)
        await asyncio.to_thread(self.ui.set_frame, pid, x, y, w, h)

    async def set_frame(
        self, app: str, x: float, y: float, width: float, height: float, screen: int = -1
    ) -> str | None:
        """像素级移动+缩放目标主窗口(平滑动画),并带到前台。

        成功无回显(fire-and-forget),位置以每轮桌面状态为准。撤销移动用 move_back。

        :param screen: 目标屏幕序号。
            -1 = x/y 相对窗口当前所在屏左上角(本屏局部坐标,默认;就地移动,
            不会把窗口甩到主屏);>=0 = 相对该屏左上角,内部自动换算为全局坐标。
        """
        pid, err = await asyncio.to_thread(self._resolve, app)
        if err is not None:
            return err
        win = await self._window_of(pid)
        if win is None:
            return f"'{app}' 当前没有可操作的窗口(可能已隐藏或未打开主窗口)"
        if screen >= 0:
            screens = await asyncio.to_thread(self.ui.screens)
            if screen >= len(screens):
                return f"屏幕 {screen} 不存在,当前共 {len(screens)} 块"
            s = screens[screen]
            x = s.frame_x + x
            y = s.frame_y + y
        else:
            screens = await asyncio.to_thread(self.ui.screens)
            s = screen_at(win.x + win.width / 2, win.y + win.height / 2, screens)
            if s is not None:
                x = s.frame_x + x
                y = s.frame_y + y
        self._remember(app, win)
        await asyncio.to_thread(self.ui.activate, pid)
        await asyncio.to_thread(self.ui.set_frame, pid, x, y, width, height)

    async def move_back(self, app: str) -> str | None:
        """把窗口移回上一次移动/缩放之前的位置(平滑动画),并带到前台。

        成功无回显(fire-and-forget),位置以每轮桌面状态为准。
        "移回去/还原位置"用这个,不要自己猜坐标。一格记忆:layout /
        set_frame / move_back 都会先记下当前位置,连续 move_back 在两个
        位置间来回切换。仅本会话有效,没有记录时返回提示。

        :param app: 目标(MOSS fullname 或注册表 id)。
        """
        pid, err = await asyncio.to_thread(self._resolve, app)
        if err is not None:
            return err
        prev = self._last_frames.get(app)
        if prev is None:
            return f"'{app}' 本会话内没有移动记录,无处可回"
        win = await self._window_of(pid)
        if win is None:
            return f"'{app}' 当前没有可操作的窗口(可能已隐藏或未打开主窗口)"
        self._remember(app, win)
        await asyncio.to_thread(self.ui.activate, pid)
        x, y, w, h = prev
        await asyncio.to_thread(self.ui.set_frame, pid, x, y, w, h)

    # --- helpers -----------------------------------------------------

    async def _window_of(self, pid: int):
        # on-screen 清单只反映当前 Space:当前 Space 直接返回(CG 坐标即真坐标)。
        # 其他 Space 的窗口不在清单里,且 CG all 对它们报偏移坐标,改用 AX 真坐标
        # 兜底——否则 set_frame 定位不到当前屏,缺省坐标会被当全局甩回主屏。
        for w in await asyncio.to_thread(self.ui.windows):
            if w.pid == pid:
                return w
        frame = await asyncio.to_thread(self.ui.window_frame, pid)
        if frame is None:
            return None
        x, y, w, h = frame
        return WindowInfo(wid=0, pid=pid, owner="", x=x, y=y, width=w, height=h)

    def _remember(self, app: str, win) -> None:
        if win is not None:
            self._last_frames[app] = (win.x, win.y, win.width, win.height)

    async def _reveal(self, pid: int) -> None:
        """unhide + 尽力 restore + activate:无论目标被 hide 还是 minimize 都能回来。"""
        await asyncio.to_thread(self.ui.unhide, pid)
        try:
            await asyncio.to_thread(self.ui.restore, pid)
        except RuntimeError:
            pass
        await asyncio.to_thread(self.ui.activate, pid)

    async def _wait_for_window(self, window_name: str) -> int | None:
        # 先等进程,再等窗口建好:刚 launch 的进程 AX 窗口列表可能还是空的。
        # 不用 on-screen 窗口清单等——它只反映当前 Space,会误判超时
        deadline = time.monotonic() + _SHOW_TIMEOUT
        while time.monotonic() < deadline:
            pid = await asyncio.to_thread(self.ui.running_pid, window_name)
            if pid is not None and await asyncio.to_thread(self.ui.has_window, pid):
                return pid
            await asyncio.sleep(0.5)
        return None

    # --- context -----------------------------------------------------

    async def context_messages(self) -> list[Message]:
        text = await asyncio.to_thread(self._render_state)
        return [Message.new(name="__desktop_state__").with_content(Text(text=text))]

    def _render_state(self) -> str:
        lines = ["### [Desktop 桌面状态]"]
        denied = self.ui.check_permission()
        if denied:
            lines.append(f"[WARN] {denied}")

        screens = self.ui.screens()
        main = screens[0]
        for s in screens:
            tag = (
                f"screen {s.index}(主屏)"
                if s.main
                else f"screen {s.index}(位于主屏{screen_relation(s, main)})"
            )
            local_x = s.avail_x - s.frame_x
            local_y = s.avail_y - s.frame_y
            lines.append(
                f"{tag}: {s.width:.0f}x{s.height:.0f}, "
                f"可用区 x {local_x:.0f}~{local_x + s.avail_width:.0f}"
                f" y {local_y:.0f}~{local_y + s.avail_height:.0f}"
            )

        moss = self._moss_entries()
        pid_to_fullname = {v["pid"]: name for name, v in moss.items()}
        lines.append("窗口(前→后):")
        seen_moss: set[str] = set()
        seen_registry: set[str] = set()
        for w in self.ui.windows():
            geo = f"({w.x:.0f},{w.y:.0f}) {w.width:.0f}x{w.height:.0f}"
            on_screen = screen_at(w.x + w.width / 2, w.y + w.height / 2, screens)
            screen_tag = f"[screen {on_screen.index}] " if on_screen else ""
            full = pid_to_fullname.get(w.pid)
            if full is not None:
                # 与其他注册 app 同格式:短名当 id,ghost 直接拿来 show/layout
                seen_moss.add(full)
                lines.append(f"- [id:{full.rsplit('/', 1)[-1]}] {w.owner} {screen_tag}{geo}")
                continue
            entry = next(
                (a for a in self.registry.values() if a.window_name in w.owner), None
            )
            if entry is not None:
                seen_registry.add(entry.id)
                lines.append(f"- [id:{entry.id}] {w.owner} {screen_tag}{geo}")
            else:
                lines.append(f"- {w.owner} {screen_tag}{geo} [未纳管,不可操作]")

        # on-screen 清单只反映当前 Space:别的 Space 的 MOSS 窗口看不到,但仍可
        # 操作,必须照常展示。用全量清单取代表窗口(每 pid 面积最大)标屏幕。
        if len(seen_moss) < len(moss):
            by_pid: dict[int, WindowInfo] = {}
            for w in self.ui.windows_all():
                cur = by_pid.get(w.pid)
                if cur is None or w.width * w.height > cur.width * cur.height:
                    by_pid[w.pid] = w
            for full in sorted(moss):
                if full in seen_moss:
                    continue
                alias = full.rsplit("/", 1)[-1]
                title = moss[full].get("window_title") or full
                w = by_pid.get(moss[full]["pid"])
                if w is None:
                    lines.append(f"- [id:{alias}] {title}")
                    continue
                on_screen = screen_at(w.x + w.width / 2, w.y + w.height / 2, screens)
                screen_tag = f"[screen {on_screen.index}] " if on_screen else ""
                lines.append(
                    f"- [id:{alias}] {title} {screen_tag}"
                    f"({w.x:.0f},{w.y:.0f}) {w.width:.0f}x{w.height:.0f}"
                )

        launchable = [
            f"{a.id}({a.window_name})"
            for a in self.registry.values()
            if a.id not in seen_registry
        ]
        if launchable:
            lines.append("可 show 拉起的注册 app: " + ", ".join(launchable))
        return "\n".join(lines)

    # --- assembly ----------------------------------------------------

    def as_channel(self, channel: PyChannel = None) -> PyChannel:
        if channel is None:
            channel = _new_desktop_chan()
        build = channel.build

        # 任何命令都不允许把异常抛给 ghost——UNKNOWN_ERROR 会打断当前轮回复。
        # wraps 保留原签名:parse_function_interface 经 __wrapped__ 反射真实参数,
        # 模型看到的 interface 不变。
        def _safe(func):
            @functools.wraps(func)
            async def wrapper(*args, **kwargs):
                try:
                    return await func(*args, **kwargs)
                except Exception as e:
                    self.logger.warning("desktop:%s 执行异常: %r", func.__name__, e)
                    return f"desktop:{func.__name__} 执行失败: {e}"
            return wrapper

        # show 的观察收益极低(成功无决策价值,失败有系统日志);免观察避免触发过度执行
        build.command(always_observe=False)(_safe(self.show))
        for func in (
            self.hide,
            self.focus,
            self.defocus,
            self.minimize,
            self.restore,
            self.layout,
            self.set_frame,
            self.move_back,
        ):
            build.command(always_observe=False)(_safe(func))
        build.context_messages(self.context_messages)
        return channel


def _new_desktop_chan() -> PyChannel:
    return PyChannel(
        name="desktop",
        description=(
            "桌面窗口呈现层:移动/缩放/置顶/隐藏任意已纳管窗口,语义布局编排注意力舞台。"
            "移动/缩放/move_back/show 都默认先把窗口带到屏幕最前再操作。"
            "只管 UI 呈现,进程生死走 apps channel。"
            "ctml格式 <desktop:xxx .../>"
        ),
        blocking=True,
    )


def _bootstrap_desktop(channel: PyChannel, container: IoCContainer) -> None:
    """挂 main 的 desktop channel 构建钩子:factory 选平台实现,读注册表配置。"""
    from ghoshell_moss.core.blueprint.matrix import Matrix

    matrix = container.force_fetch(Matrix)
    logger = container.force_fetch(LoggerItf)
    config = matrix.query_config(DesktopAppsConfig)
    ui = new_desktop_ui(config)
    denied = ui.check_permission()
    if denied:
        logger.warning("desktop channel: %s", denied)
    DesktopChannel(
        ui=ui, cache=matrix.session.cache, config=config, logger=logger
    ).as_channel(channel)


# 模块级空壳 + 自己的 bootstrap(同 identity_chan 的路子):import 期只有名字/描述,
# 运行期由 _bootstrap_desktop 填命令。main 直接 import_channels(desktop_chan) 即可。
desktop_chan = _new_desktop_chan()
desktop_chan.on_bootstrap(_bootstrap_desktop)
