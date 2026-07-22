"""Cmd+K text input bar — Spotlight-style capsule, sends to Ghost via Matrix."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QLineEdit, QWidget

from theme import BG_CARD, TEXT_HI, TEXT_MID, TEXT_LO

BAR_HEIGHT = 44


class _EscLineEdit(QLineEdit):
    escaped = Signal()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.escaped.emit()
            return
        super().keyPressEvent(event)


class InputBar(QFrame):
    submitted = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("inputBar")
        self.setFixedHeight(BAR_HEIGHT)
        self.setStyleSheet(
            "QFrame#inputBar {"
            f"  background: {BG_CARD};"
            f"  border: 1px solid rgba(180,188,235,0.12);"
            f"  border-radius: {BAR_HEIGHT // 2}px;"
            "}"
        )
        layout = QHBoxLayout(self)
        layout.setContentsMargins(18, 0, 18, 0)
        layout.setSpacing(10)

        icon = QLabel("⌘")
        icon.setStyleSheet(f"color: {TEXT_LO}; font-size: 13px;")
        layout.addWidget(icon)

        self._edit = _EscLineEdit()
        self._edit.setPlaceholderText("跟 Echo 说点什么…")
        self._edit.setStyleSheet(
            "QLineEdit { background: transparent; border: none;"
            f"  color: {TEXT_HI}; font-size: 13px; }}"
        )
        self._edit.returnPressed.connect(self._submit)
        self._edit.escaped.connect(self.close_bar)
        layout.addWidget(self._edit, stretch=1)

        self.hide()

    def _submit(self):
        text = self._edit.text().strip()
        if not text:
            return
        self._edit.clear()
        self.submitted.emit(text)

    def open_bar(self):
        self.show()
        self.raise_()
        self._edit.setFocus()

    def close_bar(self):
        self.hide()

    def toggle(self):
        if self.isVisible():
            self.close_bar()
        else:
            self.open_bar()
