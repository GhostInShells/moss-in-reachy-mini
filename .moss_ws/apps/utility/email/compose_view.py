"""Compose view — embedded in right panel for preview before sending."""

from PySide6.QtWidgets import (
    QHBoxLayout, QLabel, QPlainTextEdit, QPushButton,
    QVBoxLayout, QWidget, QLineEdit, QComboBox,
)

from theme import BG, TEXT_HI, TEXT_MID, RADIUS_INNER


class ComposeView(QWidget):
    """Inline compose form in the right panel."""

    def __init__(self, accounts: list[str] = None, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 12)
        layout.setSpacing(10)

        title = QLabel("✎ 写邮件")
        title.setStyleSheet("font-size: 17px; font-weight: 700;")
        layout.addWidget(title)

        # From
        layout.addWidget(QLabel("发件人"))
        self._from_cb = QComboBox()
        if accounts:
            self._from_cb.addItems(accounts)
        layout.addWidget(self._from_cb)

        # To
        layout.addWidget(QLabel("收件人"))
        self._to_edit = QLineEdit()
        self._to_edit.setPlaceholderText("you@example.com")
        layout.addWidget(self._to_edit)

        # Subject
        layout.addWidget(QLabel("主题"))
        self._subject_edit = QLineEdit()
        self._subject_edit.setPlaceholderText("邮件主题")
        layout.addWidget(self._subject_edit)

        # Body
        layout.addWidget(QLabel("正文"))
        self._body_edit = QPlainTextEdit()
        self._body_edit.setPlaceholderText("写点什么...")
        layout.addWidget(self._body_edit, stretch=1)

    def set_accounts(self, accounts: list[str]) -> None:
        current = self._from_cb.currentText()
        self._from_cb.clear()
        self._from_cb.addItems(accounts)
        if current in accounts:
            self._from_cb.setCurrentText(current)

    def fill(self, to: str = "", subject: str = "", body: str = "") -> None:
        if to:
            self._to_edit.setText(to)
        if subject:
            self._subject_edit.setText(subject)
        if body:
            self._body_edit.setPlainText(body)

    def values(self) -> tuple[str, str, str, str]:
        return (
            self._from_cb.currentText(),
            self._to_edit.text().strip(),
            self._subject_edit.text().strip(),
            self._body_edit.toPlainText().strip(),
        )

    def clear(self) -> None:
        self._to_edit.clear()
        self._subject_edit.clear()
        self._body_edit.clear()
