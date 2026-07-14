"""席位的可视化载体。

TEXT 席位的正文由舞台上的 FlowTimeline 半透明浮层承载（regions.py）。
VISION 席位 → PiPCard：画中画小浮窗，悬浮于舞台右上角。
"""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QVBoxLayout, QFrame, QWidget

from . import theme
from .panel_spec import StreamSlot


class PiPCard(QFrame):
    """画中画视觉小窗：无边框圆角材质，悬浮于舞台右上角。

    定位由 StageContainer.resizeEvent 完成。待接入呈暗态。
    """

    def __init__(self, slot: StreamSlot, parent: QWidget | None = None):
        super().__init__(parent)
        self.slot = slot
        self._active = False
        self.setFixedSize(theme.PIP_WIDTH, theme.PIP_WIDTH * 9 // 16)
        self.setObjectName(f"pip_{slot.id.replace('-', '_')}")
        self._apply_style(dim=True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)

        self._hint = QLabel("待接入")
        self._hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._hint.setStyleSheet(theme.body_qss(size=11, color=theme.TEXT_LO))
        layout.addWidget(self._hint, stretch=1)

        name = QLabel(slot.title)
        name.setStyleSheet(theme.mono_qss(size=9, color=theme.TEXT_LO))
        layout.addWidget(name, alignment=Qt.AlignmentFlag.AlignLeft)

        self.setToolTip(f"{slot.title}（{slot.topic or 'topic 待绑定'}）")

    def _apply_style(self, dim: bool) -> None:
        bg = "rgba(20, 20, 24, 0.55)" if dim else theme.MATERIAL
        self.setStyleSheet(
            f"QFrame#{self.objectName()} {{"
            f"  background: {bg};"
            f"  border: 1px solid {theme.HAIRLINE};"
            f"  border-radius: {theme.RADIUS}px;"
            f"}}"
        )

    def set_frame(self, image) -> None:
        """TopicFeed 喂入口（占位）。后续：QImage → QPixmap 渲染，10–15fps 上限。"""
        self.activate()

    def activate(self) -> None:
        if self._active:
            return
        self._active = True
        self._apply_style(dim=False)
        self._hint.setText("")
