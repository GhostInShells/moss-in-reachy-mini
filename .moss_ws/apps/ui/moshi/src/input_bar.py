"""文本输入条 — 底部悬浮胶囊（Spotlight 隐喻）。

默认隐藏，Cmd+K / ShellButtons ⌘K 唤出；回车发射 submitted 并清空（保持
打开连续输入），Esc 收起。定位由 StageContainer.resizeEvent 完成。
"""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QLineEdit, QWidget

from . import theme

BAR_HEIGHT = 44


class _EscLineEdit(QLineEdit):
    escaped = Signal()

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt override)
        if event.key() == Qt.Key.Key_Escape:
            self.escaped.emit()
            return
        super().keyPressEvent(event)


class InputBar(QFrame):
    """文本输入胶囊：⌨ 图标 + 单行输入。"""

    submitted = Signal(str)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("inputBar")
        self.setFixedHeight(BAR_HEIGHT)
        self.setStyleSheet(
            "QFrame#inputBar {"
            f"  background: {theme.MATERIAL};"
            f"  border: 1px solid {theme.HAIRLINE};"
            f"  border-radius: {BAR_HEIGHT // 2}px;"
            "}"
        )

        layout = QHBoxLayout(self)
        layout.setContentsMargins(18, 0, 18, 0)
        layout.setSpacing(10)

        icon = QLabel("⌨")
        icon.setStyleSheet(theme.body_qss(size=14, color=theme.TEXT_LO))
        layout.addWidget(icon)

        self._edit = _EscLineEdit()
        self._edit.setPlaceholderText("跟 Rose 说点什么…")
        self._edit.setStyleSheet(
            "QLineEdit { background: transparent; border: none;"
            f"  color: {theme.TEXT_HI}; font-size: 13px; }}"
        )
        self._edit.returnPressed.connect(self._submit)
        self._edit.escaped.connect(self.close_bar)
        layout.addWidget(self._edit, stretch=1)

        self.hide()

    def _submit(self) -> None:
        text = self._edit.text().strip()
        if not text:
            return
        self._edit.clear()
        self.submitted.emit(text)

    def open_bar(self) -> None:
        self.show()
        self.raise_()
        self._edit.setFocus()

    def close_bar(self) -> None:
        self.hide()

    def toggle(self) -> None:
        if self.isVisible():
            self.close_bar()
        else:
            self.open_bar()
