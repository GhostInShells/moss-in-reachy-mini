"""Main window — macOS-style frameless with traffic lights and QR setup."""
from datetime import datetime
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPainter, QColor, QPixmap
from PySide6.QtWidgets import (
    QHBoxLayout, QLabel, QMainWindow, QPushButton,
    QSplitter, QVBoxLayout, QWidget, QSizePolicy,
)
from PySide6.QtSvgWidgets import QSvgWidget
from compose_view import ComposeView
from inbox_view import InboxListView
from input_bar import InputBar
from mail_view import MailBodyView
from PySide6.QtGui import QShortcut, QKeySequence
from theme import (
    BG, TEXT_HI, TEXT_LO, RADIUS, TITLE_BAR_HEIGHT, STATUS_BAR_HEIGHT,
    MIN_WIDTH, MIN_HEIGHT, FONT_SM, FONT_MD, ACCENT, stylesheet,
)


class MacTrafficLight(QWidget):
    closed = Signal()
    minimized = Signal()
    zoomed = Signal()
    DOT_SIZE = 12
    SPACING = 8
    LEFT_PAD = 14

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(72, TITLE_BAR_HEIGHT)
        self._hovered = -1

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        colors = [
            (QColor("#ff5f57"), QColor("#ff3b30")),
            (QColor("#febc2e"), QColor("#f0a30a")),
            (QColor("#28c840"), QColor("#24b23a")),
        ]
        symbols = ["✕", "−", "+"]
        y = (self.height() - self.DOT_SIZE) // 2
        for i in range(3):
            x = self.LEFT_PAD + i * (self.DOT_SIZE + self.SPACING)
            r = self.DOT_SIZE // 2
            cx, cy = x + r, y + r
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(colors[i][1] if self._hovered == i else colors[i][0])
            p.drawEllipse(cx - r, cy - r, self.DOT_SIZE, self.DOT_SIZE)
            if self._hovered == i:
                p.setPen(QColor(0, 0, 0, 120))
                font = p.font(); font.setPixelSize(10); font.setBold(True); p.setFont(font)
                sym = symbols[i]
                p.drawText(cx - p.fontMetrics().horizontalAdvance(sym) // 2,
                           cy + p.fontMetrics().height() // 3, sym)

    def mousePressEvent(self, event):
        idx = self._dot_at(event.pos())
        if idx == 0: self.closed.emit()
        elif idx == 1: self.minimized.emit()
        elif idx == 2: self.zoomed.emit()

    def mouseMoveEvent(self, event):
        self._hovered = self._dot_at(event.pos()); self.update()

    def leaveEvent(self, event):
        self._hovered = -1; self.update()

    def _dot_at(self, pos) -> int:
        y = (self.height() - self.DOT_SIZE) // 2
        for i in range(3):
            x = self.LEFT_PAD + i * (self.DOT_SIZE + self.SPACING)
            dx = pos.x() - (x + self.DOT_SIZE // 2)
            dy = pos.y() - (y + self.DOT_SIZE // 2)
            if dx * dx + dy * dy <= (self.DOT_SIZE // 2 + 2) ** 2: return i
        return -1


class TitleBar(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(TITLE_BAR_HEIGHT)
        self._dragging = False
        self._drag_pos = None
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 8, 0)
        layout.setSpacing(4)
        self.traffic = MacTrafficLight(self)
        self.traffic.closed.connect(lambda: self.window().close())
        self.traffic.minimized.connect(lambda: self.window().showMinimized())
        self.traffic.zoomed.connect(self._toggle_zoom)
        layout.addWidget(self.traffic)
        self._accounts_label = QLabel("")
        self._accounts_label.setObjectName("mutedLabel")
        layout.addWidget(self._accounts_label)
        layout.addStretch()

    def set_accounts_text(self, text: str) -> None:
        self._accounts_label.setText(text)

    def _toggle_zoom(self):
        win = self.window()
        if win.isFullScreen(): win.showNormal()
        else: win.showFullScreen()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True; self._drag_pos = event.globalPosition().toPoint()
    def mouseMoveEvent(self, event):
        if self._dragging and self._drag_pos:
            delta = event.globalPosition().toPoint() - self._drag_pos
            self.window().move(self.window().pos() + delta)
            self._drag_pos = event.globalPosition().toPoint()
    def mouseReleaseEvent(self, event):
        self._dragging = False; self._drag_pos = None
    def mouseDoubleClickEvent(self, event):
        self._toggle_zoom()


class StatusBar(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(STATUS_BAR_HEIGHT)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 4, 16, 4)
        self._refresh_label = QLabel("")
        self._refresh_label.setObjectName("mutedLabel")
        layout.addWidget(self._refresh_label)
        layout.addStretch()
        # "加账号" opens the QR setup on phone — context hint
        self._setup_hint = QLabel("扫码添加账号 →")
        self._setup_hint.setObjectName("mutedLabel")
        layout.addWidget(self._setup_hint)

    def set_last_poll(self, ts: str) -> None:
        self._refresh_label.setText(f"上次刷新: {ts}")


class EmailWindow(QMainWindow):
    setup_clicked = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("emailWindow")
        self.setWindowTitle("收件箱 — MOSS")
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setMinimumSize(MIN_WIDTH, MIN_HEIGHT)
        self.resize(960, 640)
        self.setWindowState(Qt.WindowState.WindowFullScreen)
        self.setStyleSheet(stylesheet())

        central = QWidget()
        central.setObjectName("emailRoot")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(0)

        inner = QWidget()
        inner.setObjectName("emailInner")
        inner.setStyleSheet(f"QWidget#emailInner {{ background: {BG}; border-radius: {RADIUS}px; }}")
        inner_layout = QVBoxLayout(inner)
        inner_layout.setContentsMargins(0, 0, 0, 0)
        inner_layout.setSpacing(0)

        self.title_bar = TitleBar(self)
        inner_layout.addWidget(self.title_bar)

        # Splitter: inbox | mail body
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setHandleWidth(1)
        self.inbox_view = InboxListView()
        self.splitter.addWidget(self.inbox_view)
        self.mail_view = MailBodyView()
        self.compose_view = ComposeView()  # type: ignore  # added below

        from PySide6.QtWidgets import QStackedWidget
        self._right_stack = QStackedWidget()
        self._right_stack.addWidget(self.mail_view)     # index 0
        self._right_stack.addWidget(self.compose_view)   # index 1
        self.splitter.addWidget(self._right_stack)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 2)
        self.splitter.setSizes([300, 600])
        inner_layout.addWidget(self.splitter, stretch=1)

        # QR code area (shown when no accounts)
        self._qr_widget = QSvgWidget()
        self._qr_widget.setFixedSize(280, 280)
        self._qr_widget.setVisible(False)
        qr_container = QWidget()
        qr_layout = QVBoxLayout(qr_container)
        qr_layout.setContentsMargins(0, 0, 0, 0)
        qr_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        qr_label = QLabel("扫码配置邮箱")
        qr_label.setStyleSheet(f"color: {TEXT_HI}; font-size: {FONT_MD}px; font-weight: 600;")
        qr_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        qr_layout.addStretch()
        qr_layout.addWidget(qr_label)
        qr_layout.addSpacing(12)
        qr_layout.addWidget(self._qr_widget, alignment=Qt.AlignmentFlag.AlignCenter)
        qr_layout.addStretch()
        self._qr_container = qr_container
        self._qr_container.setVisible(False)
        inner_layout.addWidget(self._qr_container, stretch=1)

        self.status_bar = StatusBar(self)
        inner_layout.addWidget(self.status_bar)

        # Input bar (Cmd+K to toggle) — overlay at bottom of inner
        self.input_bar = InputBar(inner)
        self.input_bar.setParent(inner)

        root.addWidget(inner)
        self.inbox_view.mail_selected.connect(self.mail_view.show_mail)

        # Cmd+K opens input bar
        QShortcut(QKeySequence("Ctrl+K"), self, self.input_bar.toggle)
        QShortcut(QKeySequence("Meta+K"), self, self.input_bar.toggle)

    def set_qr(self, svg_data_uri: str) -> None:
        """Show QR code (inline SVG data URI — URL-encoded, not base64)."""
        from urllib.parse import unquote
        payload = svg_data_uri.split(",", 1)[1] if "," in svg_data_uri else svg_data_uri
        svg = unquote(payload.strip())
        self._qr_widget.load(svg.encode())
        self._qr_widget.setVisible(True)
        self._qr_container.setVisible(True)
        self.splitter.setVisible(False)

    def hide_qr(self) -> None:
        self._qr_widget.setVisible(False)
        self._qr_container.setVisible(False)
        self.splitter.setVisible(True)
        self.mail_view.clear()  # show welcome placeholder

    def update_accounts(self, addresses: list[str], qr_uri: str = "") -> None:
        n = len(addresses)
        self.title_bar.set_accounts_text(f"{n} 个账号" if n else "未配置")
        if n > 0:
            self.hide_qr()
        elif qr_uri:
            self.set_qr(qr_uri)

    def show_compose(self, to: str = "", subject: str = "", body: str = "") -> None:
        # Fresh compose: clear first time, then only update non-empty fields
        fresh = self._right_stack.currentIndex() != 1
        self._right_stack.setCurrentIndex(1)
        if fresh:
            self.compose_view.clear()
        self.compose_view.fill(to=to, subject=subject, body=body)

    def show_mail_panel(self) -> None:
        self._right_stack.setCurrentIndex(0)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Position input bar at bottom center
        if hasattr(self, 'input_bar'):
            bw = min(600, self.width() - 40)
            self.input_bar.setGeometry(
                (self.width() - bw) // 2,
                self.height() - 60,
                bw,
                44,
            )

    def set_last_poll(self, ts: str = None) -> None:
        if ts is None:
            ts = datetime.now().strftime("%H:%M:%S")
        self.status_bar.set_last_poll(ts)
