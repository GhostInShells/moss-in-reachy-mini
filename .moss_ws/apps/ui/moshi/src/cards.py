"""席位的可视化载体。

TEXT 席位的正文由舞台上的 FlowTimeline 半透明浮层承载（regions.py）。
VISION 席位 → PiPCard：画中画小浮窗，悬浮于舞台右上角，
直嵌 vision_debug_server 的 MJPEG 流（identity app 同款接法）。
"""

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QColor
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import QLabel, QVBoxLayout, QFrame, QWidget

from . import theme
from .panel_spec import StreamSlot

VISION_BASE = "http://127.0.0.1:8088"
_PROBE_MS = 2000

_STREAM_HTML = """<!DOCTYPE html><html><head><style>
html, body { margin: 0; height: 100%; background: transparent; overflow: hidden; }
img { display: block; width: 100%; height: 100%;
      object-fit: cover; border-radius: __RADIUS__px; }
</style></head><body><img src="__STREAM__"></body></html>"""


class PiPCard(QFrame):
    """画中画视觉小窗：无边框圆角材质，悬浮于舞台右上角。

    定位由 StageContainer.resizeEvent 完成。
    自带 /present 就绪探测：vision_debug_server 在线即嵌入 /stream 亮起，
    离线回暗态——不依赖 matrix，独立预览下同样生效。
    """

    def __init__(self, slot: StreamSlot, parent: QWidget | None = None):
        super().__init__(parent)
        self.slot = slot
        self._active = False
        self.setFixedSize(theme.PIP_WIDTH, theme.PIP_WIDTH * 9 // 16)
        self.setObjectName(f"pip_{slot.id.replace('-', '_')}")
        self._apply_style(dim=True)

        self._view = QWebEngineView(self)
        self._view.setGeometry(0, 0, self.width(), self.height())
        self._view.page().setBackgroundColor(QColor(0, 0, 0, 0))
        self._view.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._view.hide()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)

        self._hint = QLabel("待接入")
        self._hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._hint.setStyleSheet(theme.body_qss(size=11, color=theme.TEXT_LO))
        layout.addWidget(self._hint, stretch=1)

        name = QLabel(slot.title)
        name.setStyleSheet(theme.mono_qss(size=9, color=theme.TEXT_LO))
        layout.addWidget(name, alignment=Qt.AlignmentFlag.AlignLeft)

        self.setToolTip(f"{slot.title}（{VISION_BASE}/stream）")

        self._probing = False
        self._net = QNetworkAccessManager(self)
        self._net.finished.connect(self._on_probe_response)
        self._probe_timer = QTimer(self)
        self._probe_timer.setInterval(_PROBE_MS)
        self._probe_timer.timeout.connect(self._probe)
        self._probe_timer.start()
        QTimer.singleShot(0, self._probe)

        # 视觉流未就绪前整枚隐藏：不展示「待接入」占位小窗
        self.hide()

    def _apply_style(self, dim: bool) -> None:
        bg = "rgba(20, 20, 24, 0.55)" if dim else theme.MATERIAL
        self.setStyleSheet(
            f"QFrame#{self.objectName()} {{"
            f"  background: {bg};"
            f"  border: 1px solid {theme.HAIRLINE};"
            f"  border-radius: {theme.RADIUS}px;"
            f"}}"
        )

    # ---- 就绪探测（identity 同款：探 /present 拿到应答即就绪）----

    def _probe(self) -> None:
        if self._probing:
            return
        self._probing = True
        self._net.get(QNetworkRequest(QUrl(f"{VISION_BASE}/present")))

    def _on_probe_response(self, reply: QNetworkReply) -> None:
        self._probing = False
        ok = reply.error() == QNetworkReply.NetworkError.NoError
        reply.deleteLater()
        if ok and not self._active:
            self.activate()
        elif not ok and self._active:
            self.deactivate()

    def activate(self) -> None:
        if self._active:
            return
        self._active = True
        self._apply_style(dim=False)
        self._hint.setText("")
        html = _STREAM_HTML.replace("__RADIUS__", str(theme.RADIUS)).replace(
            "__STREAM__", f"{VISION_BASE}/stream"
        )
        self._view.setHtml(html)
        self._view.show()
        self.show()

    def deactivate(self) -> None:
        if not self._active:
            return
        self._active = False
        # about:blank 断开 MJPEG 长连接，避免死连接挂在后台
        self._view.setUrl(QUrl("about:blank"))
        self._view.hide()
        self._apply_style(dim=True)
        self._hint.setText("待接入")
        self.hide()
