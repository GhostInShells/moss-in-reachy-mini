"""Mail body view with inline reply editor (QQ Mail style)."""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QHBoxLayout, QLabel, QPlainTextEdit, QPushButton,
    QTextBrowser, QVBoxLayout, QWidget,
)

from theme import TEXT_LO


class MailBodyView(QWidget):
    """Show email body + inline reply area below."""

    send_reply = Signal(dict, str)  # (original_mail, reply_body)

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 12)
        layout.setSpacing(6)

        self._sender_label = QLabel("")
        self._sender_label.setObjectName("senderLabel")
        layout.addWidget(self._sender_label)
        self._subject_label = QLabel("")
        self._subject_label.setObjectName("subjectLabel")
        self._subject_label.setWordWrap(True)
        layout.addWidget(self._subject_label)
        self._date_label = QLabel("")
        self._date_label.setObjectName("dateLabel")
        layout.addWidget(self._date_label)

        sep = QLabel("")
        sep.setFixedHeight(1)
        sep.setStyleSheet("background: rgba(180,188,235,0.10);")
        layout.addWidget(sep)
        layout.addSpacing(6)

        self._body = QTextBrowser()
        self._body.setOpenExternalLinks(False)
        layout.addWidget(self._body, stretch=1)

        # ── Inline reply area ──
        sep2 = QLabel("")
        sep2.setFixedHeight(1)
        sep2.setStyleSheet("background: rgba(180,188,235,0.10);")
        layout.addWidget(sep2)

        self._reply_label = QLabel("回复")
        self._reply_label.setStyleSheet("font-size: 13px; font-weight: 600;")
        layout.addWidget(self._reply_label)

        self._reply_edit = QPlainTextEdit()
        self._reply_edit.setPlaceholderText("输入回复内容...")
        self._reply_edit.setMaximumHeight(120)
        layout.addWidget(self._reply_edit)

        # Button row
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        fwd = QPushButton("转发")
        fwd.setObjectName("secondaryBtn")
        fwd.clicked.connect(self._on_forward)
        btn_row.addWidget(fwd)
        send_btn = QPushButton("发送回复")
        send_btn.clicked.connect(self._on_send_reply)
        btn_row.addWidget(send_btn)
        layout.addLayout(btn_row)

        self._current_mail: dict | None = None
        self._reply_visible = False
        self._set_reply_visible(False)

    def _set_reply_visible(self, visible: bool):
        self._reply_visible = visible
        self._reply_label.setVisible(visible)
        self._reply_edit.setVisible(visible)

    def show_mail(self, mail: dict) -> None:
        self._current_mail = mail
        self._sender_label.setText(
            f"发件人: {mail.get('sender', '?')} <{mail.get('sender_addr', '')}>"
        )
        self._subject_label.setText(mail.get("subject", "(无主题)"))
        self._date_label.setText(mail.get("date", ""))
        self._body.setPlainText(mail.get("body", "") or mail.get("snippet", ""))
        self._set_reply_visible(True)
        self._reply_edit.clear()

    show_full = show_mail  # alias for channel

    def clear(self) -> None:
        self._current_mail = None
        self._sender_label.setText("")
        self._subject_label.setText("选择一封邮件查看")
        self._subject_label.setStyleSheet(f"color: {TEXT_LO};")
        self._date_label.setText("")
        self._body.clear()
        self._set_reply_visible(False)

    def _on_send_reply(self):
        if not self._current_mail:
            return
        body = self._reply_edit.toPlainText().strip()
        if not body:
            return
        self.send_reply.emit(self._current_mail, body)
        self._reply_edit.clear()

    def _on_forward(self):
        pass  # Future: forward functionality
