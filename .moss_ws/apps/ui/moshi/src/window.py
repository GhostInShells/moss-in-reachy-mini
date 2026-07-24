"""MoshiWindow — Apple 式极简壳窗口。

构型（macOS 隐喻）：

    ┌──────────────────────────────────────────────┐
    │●●●                                    ┌────┐ │
    │                                       │PiP │ │ ← 视觉流悬浮小窗
    │              Stage（边到边）            └────┘ │
    │                                              │
    │            ╌╌ 字幕（tvOS 风）╌╌               │
    └──────────────────────────────────────────────┘

保留原有能力：Reflex 健康检查轮询、load_url / eval_js / subtitle API
（与 main.py 完全兼容）。

独立预览：`uv run python -m src.window`；
离屏截图：`QT_QPA_PLATFORM=offscreen uv run python -m src.window --grab out.png`。
"""

import sys

from PySide6.QtWidgets import (
    QApplication, QGraphicsOpacityEffect, QLabel, QMainWindow,
    QStackedWidget, QVBoxLayout, QWidget,
)
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWebEngineCore import QWebEngineSettings
from PySide6.QtCore import (
    QEasingCurve, QEvent, QPropertyAnimation, QTimer, Qt, QUrl, Signal,
)
from PySide6.QtGui import QColor, QKeySequence, QPainterPath, QRegion, QShortcut
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest

from . import theme
from .cards import PiPCard
from .input_bar import InputBar
from .panel_spec import DEFAULT_SLOTS, SlotKind, StreamSlot, slots_of
from .regions import (
    AppRail, FlowTimeline, RailDivider, ShellButtons, StateGlyph,
    SubtitleOverlay, TrafficLights,
)
from .roster import RosterPanel
from .toolbox import ToolboxDrawer


class _LoadingOverlay(QWidget):
    """启动画面：纯底色 + 一词三义轮播字标 + 呼吸副标（无进度条）。

    对称构型：每帧都是「字标 + 下方一行呼吸副标」。帧 1（MOSHI）副标为
    状态文案"正在启动"，帧 2/3 副标换成该帧含义注释（魔师——会魔法的老师 /
    もしもし——moshi moshi · 喂，听得见吗？），同一位置、同样呼吸闪烁。
    节拍谐波对齐：换帧由副标呼吸动画的循环计数驱动（每 _BREATHS_PER_PHASE
    次呼吸换一帧），字标淡出/淡入各占半个呼吸——字标最暗点与副标呼吸
    最暗点重合，两条动画永远同拍。
    每完整轮播一轮发射 round_completed——壳窗口以此做切换节拍：
    Reflex 就绪也要等当前一轮播完才切入舞台。
    """

    round_completed = Signal()

    _BREATH_MS = 1500
    _BREATHS_PER_PHASE = 1

    # (字标, 副标——空串则显示状态文案, 字距px)
    _PHASES = (
        ("MOSHI", "", 14),
        ("魔师", "会魔法的老师", 12),
        ("もしもし", "moshi moshi · 喂，听得见吗？", 6),
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAutoFillBackground(True)
        p = self.palette()
        p.setColor(self.backgroundRole(), QColor(theme.BG))
        self.setPalette(p)

        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setSpacing(14)
        layout.addStretch(3)

        self._word = QLabel()
        self._word.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._word)
        layout.addSpacing(18)

        self._status = "正在启动"
        self._sub = QLabel(self._status)
        self._sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._sub.setStyleSheet(theme.body_qss(size=12, color=theme.TEXT_LO))
        layout.addWidget(self._sub)

        layout.addStretch(4)

        # 副标呼吸动画（同时是全页的节拍器）
        effect = QGraphicsOpacityEffect(self._sub)
        self._sub.setGraphicsEffect(effect)
        self._breath = QPropertyAnimation(effect, b"opacity", self)
        self._breath.setDuration(self._BREATH_MS)
        self._breath.setStartValue(1.0)
        self._breath.setKeyValueAt(0.5, 0.25)
        self._breath.setEndValue(1.0)
        self._breath.setEasingCurve(QEasingCurve.Type.InOutSine)
        self._breath.setLoopCount(-1)
        self._breath.currentLoopChanged.connect(self._on_breath_loop)
        self._breath.start()

        # 三义轮播：渐隐 → 换词 → 渐显（字标层），各占半个呼吸
        self._phase = 0
        self._apply_phase(0)
        self._brand_fx = QGraphicsOpacityEffect(self._word)
        self._word.setGraphicsEffect(self._brand_fx)

        half_breath = self._BREATH_MS // 2
        self._fade_out = QPropertyAnimation(self._brand_fx, b"opacity", self)
        self._fade_out.setDuration(half_breath)
        self._fade_out.setStartValue(1.0)
        self._fade_out.setEndValue(0.0)
        self._fade_out.setEasingCurve(QEasingCurve.Type.InOutSine)
        self._fade_out.finished.connect(self._swap_phase)

        self._fade_in = QPropertyAnimation(self._brand_fx, b"opacity", self)
        self._fade_in.setDuration(half_breath)
        self._fade_in.setStartValue(0.0)
        self._fade_in.setEndValue(1.0)
        self._fade_in.setEasingCurve(QEasingCurve.Type.InOutSine)

    def _on_breath_loop(self, loop: int) -> None:
        if loop and loop % self._BREATHS_PER_PHASE == 0:
            self._fade_out.start()

    def _apply_phase(self, index: int) -> None:
        word, caption, spacing = self._PHASES[index]
        self._word.setText(word)
        self._word.setStyleSheet(
            f"color: {theme.TEXT_HI}; font-size: 26px; font-weight: 300;"
            f"letter-spacing: {spacing}px; background: transparent; border: none;"
            f"padding-left: {spacing}px;"  # 补偿末字符字距，保持视觉居中
        )
        self._sub.setText(caption or self._status)

    def _swap_phase(self) -> None:
        self._phase = (self._phase + 1) % len(self._PHASES)
        if self._phase == 0:
            self.round_completed.emit()
        self._apply_phase(self._phase)
        self._fade_in.start()

    def set_message(self, text: str) -> None:
        self._status = text
        if not self._PHASES[self._phase][1]:
            self._sub.setText(text)


class StageContainer(QWidget):
    """中央舞台：loading/webview 栈 + PiP 视觉小窗 + 字幕的定位宿主。"""

    def __init__(self, slots: tuple[StreamSlot, ...], parent: QWidget | None = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.loading = _LoadingOverlay()
        self.webview = QWebEngineView()
        self.webview.page().setBackgroundColor(QColor(theme.BG))
        # 有声视频自动播放:AI 驱动的窗口没有"用户手势",放开 Chromium 的 autoplay 门槛
        self.webview.settings().setAttribute(
            QWebEngineSettings.WebAttribute.PlaybackRequiresUserGesture, False,
        )
        # Canvas 2D GPU 加速:QtWebEngine 默认可能走 CPU 软渲染,明确开启
        self.webview.settings().setAttribute(
            QWebEngineSettings.WebAttribute.Accelerated2dCanvasEnabled, True,
        )

        self.stack = QStackedWidget()
        self.stack.addWidget(self.loading)
        self.stack.addWidget(self.webview)
        layout.addWidget(self.stack)

        self.pips: dict[str, PiPCard] = {}
        for slot in slots_of(slots, SlotKind.VISION):
            self.pips[slot.id] = PiPCard(slot, self)

        self.rail = AppRail(self)
        self.rail_divider = RailDivider(self)
        self.state_glyph = StateGlyph(self)
        self.traffic_lights = TrafficLights(self)
        self.roster = RosterPanel(self)
        self.shell_buttons = ShellButtons(self)
        self.timeline = FlowTimeline(slots, self)
        self.subtitle = SubtitleOverlay(self)
        self.toolbox = ToolboxDrawer(self)
        self.input_bar = InputBar(self)
        self.shell_buttons.toolbox_requested.connect(self.toolbox.toggle)
        self.shell_buttons.input_requested.connect(self.input_bar.toggle)
        self.rail.items_changed.connect(self._position_rail)
        self.state_glyph.changed.connect(self._position_rail)
        self.subtitle.installEventFilter(self)

    def _position_rail(self) -> None:
        # 右下列自下而上：功能钮 → app 名录 → 淡分割线（带 apps 短标）→ 状态铭文
        right = self.width() - theme.PIP_INSET
        self.shell_buttons.move(
            right - self.shell_buttons.width(),
            self.height() - self.shell_buttons.height() - theme.PIP_INSET,
        )
        self.shell_buttons.raise_()
        self.rail.move(
            right - self.rail.width(),
            self.shell_buttons.y() - 14 - self.rail.height(),
        )
        self.rail.raise_()
        # 分割线只在状态铭文在场时出现（否则名录上方一条孤线）
        self.rail_divider.setVisible(self.state_glyph.isVisible())
        if self.state_glyph.isVisible():
            width = max(self.rail.width(), self.state_glyph.width(), 72)
            self.rail_divider.setFixedWidth(width)
            self.rail_divider.move(
                right - width,
                self.rail.y() - 8 - self.rail_divider.height(),
            )
            self.rail_divider.raise_()
            self.state_glyph.move(
                right - self.state_glyph.width(),
                self.rail_divider.y() - 6 - self.state_glyph.height(),
            )
            self.state_glyph.raise_()

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        super().resizeEvent(event)
        # PiP 右上角竖排
        x = self.width() - theme.PIP_WIDTH - theme.PIP_INSET
        y = theme.PIP_INSET
        for pip in self.pips.values():
            pip.move(x, y)
            pip.raise_()
            y += pip.height() + 10
        self._position_rail()
        # 工具箱抽屉：贴右缘（收起时停在右缘外）
        self.toolbox.update_geometry(self.width(), self.height())
        if self.toolbox.is_open:
            self.toolbox.raise_()
        self._layout_overlays()

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 (Qt override)
        # 字幕显隐变化时重排左下列，隐藏的不再占位
        if obj is self.subtitle and event.type() in (
            QEvent.Type.Show, QEvent.Type.Hide,
        ):
            self._layout_overlays()
        return super().eventFilter(obj, event)

    def _layout_overlays(self) -> None:
        """左下列（时间线/字幕）+ 输入条 + 左上窗控灯布局，只给实际可见的浮层让位。"""
        # 窗控三灯：左上角悬浮
        self.traffic_lights.move(theme.PIP_INSET, theme.PIP_INSET)
        self.traffic_lights.raise_()

        # 身份名册：右侧浮层，PiP 下方与 ShellButtons 之间
        w = self.width()
        h = self.height()
        x_roster = w - self.roster.width() - theme.PIP_INSET
        # PiP 区底缘
        pip_bottom = theme.PIP_INSET
        for pip in self.pips.values():
            pip_bottom = pip.y() + pip.height() + 10
        # 右下区顶缘（ShellButtons 往上：buttons → rail → divider → glyph）
        shelf_top = h - theme.PIP_INSET - self.shell_buttons.height()
        if self.rail.isVisible():
            shelf_top = min(shelf_top, self.rail.y() - 14)
        if self.rail_divider.isVisible():
            shelf_top = min(shelf_top, self.rail_divider.y() - 8)
        if self.state_glyph.isVisible():
            shelf_top = min(shelf_top, self.state_glyph.y() - 6)
        roster_h = max(120, shelf_top - pip_bottom - 16)
        self.roster.setGeometry(
            x_roster, pip_bottom + 8,
            self.roster.width(), roster_h,
        )
        self.roster.raise_()

        col_width = min(int(self.width() * 0.32), 460)
        bottom = self.height() - 20
        # 字幕：左下角贴底（与时间线同列同宽）
        self.subtitle.setGeometry(
            theme.PIP_INSET,
            self.height() - self.subtitle.height() - 20,
            col_width,
            self.subtitle.height(),
        )
        self.subtitle.raise_()
        if self.subtitle.isVisible():
            bottom -= self.subtitle.height() + 8
        # 输入条：底部居中悬浮，与左下列互不影响
        ib_width = min(int(self.width() * 0.62), 760)
        self.input_bar.setGeometry(
            (self.width() - ib_width) // 2,
            self.height() - 20 - self.input_bar.height(),
            ib_width,
            self.input_bar.height(),
        )
        self.input_bar.raise_()
        # 时间线：字幕上方贴底向上生长
        tl_height = min(int(self.height() * 0.45), 380)
        self.timeline.setGeometry(
            theme.PIP_INSET, bottom - tl_height, col_width, tl_height,
        )
        self.timeline.raise_()


class MoshiWindow(QMainWindow):
    """全屏舞台壳窗口，内嵌 Chromium webview，带启动加载检测。"""

    def __init__(
        self,
        url: str = "http://localhost:3000",
        title: str = "MOSHI",
        width: int = 1280,
        height: int = 800,
        check_interval_ms: int = 1000,
        slots: tuple[StreamSlot, ...] = DEFAULT_SLOTS,
        fullscreen: bool = True,
    ):
        super().__init__()
        self.setWindowTitle(title)
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint)
        self.resize(width, height)  # 退出全屏后的恢复尺寸
        if fullscreen:
            self.setWindowState(Qt.WindowState.WindowFullScreen)
        self.slots = slots

        central = QWidget()
        central.setObjectName("moshiRoot")
        central.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        central.setStyleSheet(f"QWidget#moshiRoot {{ background: {theme.BG}; }}")
        self.setCentralWidget(central)

        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.stage = StageContainer(slots)
        layout.addWidget(self.stage, stretch=1)

        # ---- Reflex 健康检查（就绪后仍等 loading 轮播完当前一轮再切入） ----
        self._target_url = url
        self._checking = False
        self._server_ready = False
        self._page_loaded = False
        self._network = QNetworkAccessManager()
        self._network.finished.connect(self._on_check_response)
        self.webview.loadFinished.connect(self._on_page_loaded)

        self._check_timer = QTimer()
        self._check_timer.setInterval(check_interval_ms)
        self._check_timer.timeout.connect(self._check_server)

        self.stage.stack.setCurrentIndex(0)
        self.stage.loading.round_completed.connect(self._maybe_enter_stage)
        self._check_timer.start()

        # 全局快捷键唤出文本输入条（macOS 上 Ctrl 即 Cmd）
        shortcut = QShortcut(QKeySequence("Ctrl+K"), self)
        shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
        shortcut.activated.connect(self.stage.input_bar.toggle)

    # ---- 兼容属性 ----

    @property
    def webview(self) -> QWebEngineView:
        return self.stage.webview

    @property
    def subtitle(self) -> SubtitleOverlay:
        return self.stage.subtitle

    @property
    def input_bar(self) -> InputBar:
        return self.stage.input_bar

    # ---- 席位喂入 ----

    def feed_slot(self, slot_id: str, text: str) -> None:
        """喂入时间线对应席位。"""
        self.stage.timeline.append_text(slot_id, text)

    # ---- 状态铭文 ----

    def set_state_glyph(self, label: str, course_title: str = "") -> None:
        """刷新课堂状态铭文（channel 状态钩子/剧情槽变动处调用）。"""
        self.stage.state_glyph.set_state(label, course_title)

    # ---- 健康检查 ----

    _CHECK_TIMEOUT_MS = 5000

    def _check_server(self) -> None:
        if self._checking:
            return
        self._checking = True
        req = QNetworkRequest(QUrl(self._target_url))
        self._network.head(req)
        QTimer.singleShot(self._CHECK_TIMEOUT_MS, self._reset_check)

    def _reset_check(self) -> None:
        if self._checking:
            self._checking = False

    def _on_check_response(self, reply: QNetworkReply) -> None:
        self._checking = False
        if reply.error() == QNetworkReply.NetworkError.NoError:
            self._check_timer.stop()
            self._server_ready = True
            self.webview.setUrl(QUrl(self._target_url))
        reply.deleteLater()

    def _on_page_loaded(self, ok: bool) -> None:
        self._page_loaded = ok

    def _maybe_enter_stage(self) -> None:
        if self._server_ready and self._page_loaded and self.stage.stack.currentIndex() == 0:
            self.stage.stack.setCurrentIndex(1)
            kick = "window.__mossHomeOrbKick && window.__mossHomeOrbKick()"
            self.eval_js(kick)
            QTimer.singleShot(600, lambda: self.eval_js(kick))

    # ---- public ----

    def load_url(self, url: str) -> None:
        self._target_url = url
        self._checking = False
        self._server_ready = False
        self._page_loaded = False
        self.stage.stack.setCurrentIndex(0)
        self.stage.loading.set_message(f"正在连接 {url}")
        self._check_timer.start()

    def eval_js(self, code: str) -> None:
        self.webview.page().runJavaScript(code)

    def show_subtitle(self) -> None:
        self.subtitle.show()

    def hide_subtitle(self) -> None:
        self.subtitle.hide()

    def toggle_subtitle(self) -> None:
        if self.subtitle.isVisible():
            self.subtitle.hide()
        else:
            self.subtitle.show()

    # ---- 无边框窗口的圆角遮罩 ----

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        super().resizeEvent(event)
        if self.isFullScreen():
            self.clearMask()
            return
        path = QPainterPath()
        path.addRoundedRect(0, 0, self.width(), self.height(), theme.RADIUS, theme.RADIUS)
        self.setMask(QRegion(path.toFillPolygon().toPolygon()))


_DEMO_FEED = (
    ("logos", "正在解析当前章节剧本… "),
    ("logos", "观众落座，灯光就绪。"),
    ("talk", "你好，你是谁？"),
    ("logos", "选定布局 circle，"),
    ("logos", "调用视频素材 peach_blossom/presto，"),
    ("talk", "给我讲个故事吧。"),
    ("logos", "推进到第 2 幕。情绪基调：昂扬。"),
)


def _run_demo() -> None:
    """独立预览：mock 数据喂时间线/指示器/字幕，展示活跃态 vs 待接入态。"""
    app = QApplication(sys.argv)
    window = MoshiWindow()
    window.show()

    step = 0

    def feed() -> None:
        nonlocal step
        slot_id, delta = _DEMO_FEED[step % len(_DEMO_FEED)]
        window.feed_slot(slot_id, delta)
        window.subtitle.append_text(delta)
        step += 1

    feeder = QTimer()
    feeder.setInterval(400)
    feeder.timeout.connect(feed)
    feeder.start()
    window.input_bar.submitted.connect(
        lambda text: window.feed_slot("talk", f"你(输入): {text} ")
    )

    if "--toolbox" in sys.argv:
        QTimer.singleShot(800, window.stage.toolbox.open_drawer)

    if "--grab" in sys.argv:
        out = sys.argv[sys.argv.index("--grab") + 1]

        def grab() -> None:
            window.grab().save(out)
            app.quit()

        QTimer.singleShot(2500, grab)

    sys.exit(app.exec())


if __name__ == "__main__":
    _run_demo()
