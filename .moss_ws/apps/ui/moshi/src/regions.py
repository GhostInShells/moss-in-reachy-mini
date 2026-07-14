"""布局区域 — 顶部状态栏 + 舞台浮层（Apple 式无框）。

StatusBar：38px 顶栏，窗控点 / 字标 / session 诊断。
FlowTimeline：TEXT 流正文的半透明合并时间线，浮在舞台内容上层，
无背景框、老行渐隐——文字本身就是界面。
SubtitleOverlay：tvOS 风字幕。MiniDock：右下角 app 启动器。
"""

import html

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QTextCursor
from PySide6.QtWidgets import (
    QFrame, QGraphicsOpacityEffect, QHBoxLayout, QLabel, QPushButton,
    QTextEdit, QVBoxLayout, QWidget,
)

from . import theme
from .panel_spec import SlotKind, StreamSlot, slots_of


class StatusBar(QWidget):
    """顶部状态栏（menu bar 隐喻），兼作无边框窗口的拖拽区：

    ●● MOSHI                                          session

    流正文在舞台的 FlowTimeline 浮层。
    """

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedHeight(theme.BAR_HEIGHT)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 0, 16, 0)
        layout.setSpacing(20)

        # 窗口控件（无边框窗口的红黄灯）
        controls = QHBoxLayout()
        controls.setSpacing(8)
        close_btn = self._traffic_dot("#FF5F57", "#FF7B73")
        close_btn.setToolTip("关闭")
        close_btn.clicked.connect(lambda: self.window().close())
        controls.addWidget(close_btn)
        min_btn = self._traffic_dot("#FEBC2E", "#FFD059")
        min_btn.setToolTip("最小化")
        min_btn.clicked.connect(lambda: self.window().showMinimized())
        controls.addWidget(min_btn)
        full_btn = self._traffic_dot("#28C840", "#5FD675")
        full_btn.setToolTip("全屏 / 还原")
        full_btn.clicked.connect(self._toggle_fullscreen)
        controls.addWidget(full_btn)
        layout.addLayout(controls)

        logo = QLabel("MOSHI")
        logo.setStyleSheet(
            f"color: {theme.TEXT_HI}; font-size: 12px; font-weight: 600;"
            "letter-spacing: 3px; background: transparent; border: none;"
        )
        layout.addWidget(logo)

        layout.addStretch()

        self._session = QLabel("")
        self._session.setStyleSheet(theme.mono_qss(size=9, color=theme.TEXT_LO))
        layout.addWidget(self._session)

    def _toggle_fullscreen(self) -> None:
        win = self.window()
        if win.isFullScreen():
            win.showNormal()
        else:
            win.showFullScreen()

    @staticmethod
    def _traffic_dot(color: str, hover: str) -> QPushButton:
        btn = QPushButton()
        btn.setFixedSize(12, 12)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setStyleSheet(
            f"QPushButton {{ background: {color}; border: none; border-radius: 6px; }}"
            f"QPushButton:hover {{ background: {hover}; }}"
        )
        return btn

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt override)
        if event.button() == Qt.MouseButton.LeftButton:
            handle = self.window().windowHandle()
            if handle:
                handle.startSystemMove()
        super().mousePressEvent(event)

    def set_session(self, text: str) -> None:
        self._session.setText(text)

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt override)
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setPen(QColor(255, 255, 255, 18))
        painter.drawLine(0, self.height() - 1, self.width(), self.height() - 1)


_TL_MAX_ROWS = 6
_TL_TAIL_CHARS = 280
_TL_FLUSH_MS = 50
_TL_MIN_OPACITY = 0.25


class _FlowRow(QLabel):
    """时间线的一行：● name  正文尾部（可换行）。渐隐由 opacity effect 控制。"""

    def __init__(self, slot: StreamSlot, parent: QWidget | None = None):
        super().__init__(parent)
        self.slot = slot
        self._buffer = ""
        self.setTextFormat(Qt.TextFormat.RichText)
        self.setWordWrap(True)
        self.setStyleSheet(
            "QLabel { background: transparent; border: none;"
            f"  color: {theme.TEXT_HI}; font-size: 17px; }}"
        )
        self._effect = QGraphicsOpacityEffect(self)
        self._effect.setOpacity(1.0)
        self.setGraphicsEffect(self._effect)

    def feed(self, text: str) -> None:
        self._buffer = (self._buffer + text)[-_TL_TAIL_CHARS:]
        self.render_line()

    def render_line(self) -> None:
        single_line = " ".join(self._buffer.split())
        name = html.escape(self.slot.title)
        self.setText(
            f'<span style="color:{self.slot.accent}">●</span>'
            f'&nbsp;<span style="color:{theme.TEXT_MID};'
            f' font-family:{theme.FONT_MONO}; font-size:13px;">{name}</span>'
            f'&nbsp;&nbsp;{html.escape(single_line)}'
        )

    def set_opacity(self, value: float) -> None:
        self._effect.setOpacity(value)


class FlowTimeline(QWidget):
    """舞台左下角的合并时间线：各 TEXT 席位输出按时间交织。

    无背景框，文字直接浮在舞台内容上；同席位连续输出并入当前行，
    换席位则新起一行；最新行贴底、老行向上渐隐（控制台日志式），
    最多保留 _TL_MAX_ROWS 行。鼠标穿透，不挡舞台交互。
    定位由 StageContainer.resizeEvent 完成。
    """

    def __init__(self, slots: tuple[StreamSlot, ...], parent: QWidget | None = None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._slots = {s.id: s for s in slots_of(slots, SlotKind.TEXT)}
        self._rows: list[_FlowRow] = []
        self._pending: dict[str, list[str]] = {}

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(6)
        self._layout.addStretch()

        self._flush_timer = QTimer(self)
        self._flush_timer.setSingleShot(True)
        self._flush_timer.setInterval(_TL_FLUSH_MS)
        self._flush_timer.timeout.connect(self._flush)

    def append_text(self, slot_id: str, delta: str) -> None:
        """TopicFeed 喂入口。50ms 合并节流。"""
        if slot_id not in self._slots or not delta:
            return
        self._pending.setdefault(slot_id, []).append(delta)
        if not self._flush_timer.isActive():
            self._flush_timer.start()

    def _flush(self) -> None:
        for slot_id, chunks in self._pending.items():
            text = "".join(chunks)
            if self._rows and self._rows[-1].slot.id == slot_id:
                self._rows[-1].feed(text)
            else:
                row = _FlowRow(self._slots[slot_id], self)
                row.feed(text)
                self._layout.addWidget(row)
                self._rows.append(row)
        self._pending.clear()

        while len(self._rows) > _TL_MAX_ROWS:
            old = self._rows.pop(0)
            self._layout.removeWidget(old)
            old.deleteLater()

        n = len(self._rows)
        for i, row in enumerate(self._rows):
            fade = 1.0 if n <= 1 else i / (n - 1)
            row.set_opacity(_TL_MIN_OPACITY + (1.0 - _TL_MIN_OPACITY) * fade)


class SubtitleOverlay(QFrame):
    """字幕（tvOS 风）：无框半透明圆角块，纯文字。

    与旧接口兼容：append_text / clear_text / set_status / closed。
    定位由 StageContainer.resizeEvent 完成。
    """

    closed = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("subtitleOverlay")
        self.setFixedHeight(theme.SUBTITLE_HEIGHT)
        self.setStyleSheet(
            "QFrame#subtitleOverlay {"
            f"  background: {theme.MATERIAL_LT};"
            "  border: none;"
            f"  border-radius: {theme.RADIUS}px;"
            "}"
        )

        layout = QHBoxLayout(self)
        layout.setContentsMargins(18, 8, 10, 8)
        layout.setSpacing(8)

        self._text = QTextEdit()
        self._text.setReadOnly(True)
        self._text.setFrameStyle(QFrame.Shape.NoFrame)
        self._text.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._text.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._text.setStyleSheet(
            "QTextEdit { background: transparent; border: none;"
            f"  color: {theme.TEXT_HI}; font-size: 14px; }}"
        )
        layout.addWidget(self._text, stretch=1)

        close_btn = QPushButton("✕")
        close_btn.setFixedSize(20, 20)
        close_btn.setStyleSheet(
            "QPushButton { background: transparent; border: none;"
            f"  color: {theme.TEXT_LO}; font-size: 12px; }}"
            f"QPushButton:hover {{ color: {theme.TEXT_HI}; }}"
        )
        close_btn.clicked.connect(self.hide)
        close_btn.clicked.connect(self.closed.emit)
        layout.addWidget(close_btn, alignment=Qt.AlignmentFlag.AlignTop)

    def append_text(self, delta: str) -> None:
        cursor = self._text.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(delta)
        scrollbar = self._text.verticalScrollBar()
        if scrollbar:
            scrollbar.setValue(scrollbar.maximum())

    def clear_text(self) -> None:
        self._text.clear()

    def set_status(self, text: str) -> None:
        self._text.setPlaceholderText(text or "")


class MiniDock(QFrame):
    """右下角迷你 Dock：竖排图标胶囊（Mac Dock 隐喻）。

    顶部工具箱按钮唤出 ToolboxDrawer；下方为 app 启动器项
    （44×44 图标钮 + 运行状态点，占位期点击无动作，状态点暴露于
    self.dots 供后续接 Matrix appstore start/stop）。
    定位由 StageContainer.resizeEvent 完成。
    """

    toolbox_requested = Signal()
    input_requested = Signal()

    ENTRIES = (
        ("⚫", "五子棋", "games/gomoku"),
        ("👁", "ai-eyes", "perception/ai_eyes"),
    )

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("miniDock")
        self.setStyleSheet(
            "QFrame#miniDock {"
            f"  background: {theme.MATERIAL};"
            f"  border: 1px solid {theme.HAIRLINE};"
            f"  border-radius: {theme.RADIUS}px;"
            "}"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 10, 8, 10)
        layout.setSpacing(10)

        toolbox_btn = self._icon_button("🧰", "工具箱（素材导入）")
        toolbox_btn.clicked.connect(self.toolbox_requested.emit)
        layout.addWidget(toolbox_btn, alignment=Qt.AlignmentFlag.AlignHCenter)

        input_btn = self._icon_button("⌨", "文本输入（Cmd+K）")
        input_btn.clicked.connect(self.input_requested.emit)
        layout.addWidget(input_btn, alignment=Qt.AlignmentFlag.AlignHCenter)

        divider = QFrame()
        divider.setFixedHeight(1)
        divider.setStyleSheet(f"background: {theme.HAIRLINE}; border: none;")
        layout.addWidget(divider)

        self.dots: dict[str, QLabel] = {}
        for icon, name, fullname in self.ENTRIES:
            layout.addLayout(self._dock_item(icon, name, fullname))

        self.adjustSize()

    @staticmethod
    def _icon_button(icon: str, tooltip: str) -> QPushButton:
        btn = QPushButton(icon)
        btn.setFixedSize(44, 44)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setToolTip(tooltip)
        btn.setStyleSheet(
            "QPushButton {"
            "  background: rgba(255, 255, 255, 0.06); border: none;"
            "  border-radius: 10px; font-size: 20px;"
            "}"
            "QPushButton:hover { background: rgba(255, 255, 255, 0.12); }"
        )
        return btn

    def _dock_item(self, icon: str, name: str, fullname: str) -> QVBoxLayout:
        item = QVBoxLayout()
        item.setSpacing(4)

        btn = self._icon_button(icon, f"{name}（{fullname}）")
        item.addWidget(btn, alignment=Qt.AlignmentFlag.AlignHCenter)

        dot = QLabel()
        dot.setFixedSize(4, 4)
        dot.setStyleSheet(
            f"background: {theme.IDLE_DOT}; border-radius: 2px; border: none;"
        )
        self.dots[fullname] = dot
        item.addWidget(dot, alignment=Qt.AlignmentFlag.AlignHCenter)
        return item

    def set_running(self, fullname: str, running: bool) -> None:
        dot = self.dots.get(fullname)
        if dot is None:
            return
        color = theme.GOOD if running else theme.IDLE_DOT
        dot.setStyleSheet(f"background: {color}; border-radius: 2px; border: none;")
