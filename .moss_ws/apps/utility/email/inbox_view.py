"""Inbox list — QListView + custom delegate."""

from datetime import datetime

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont, QStandardItemModel, QStandardItem
from PySide6.QtWidgets import QListView, QStyledItemDelegate, QStyle

from theme import (
    BG, BG_HOVER, BG_SELECTED, TEXT_HI, TEXT_MID, TEXT_LO, UNREAD_DOT, FONT_SM, FONT_MD,
)


class InboxItemDelegate(QStyledItemDelegate):
    def paint(self, painter, option, index):
        painter.save()
        if option.state & QStyle.StateFlag.State_Selected:
            painter.fillRect(option.rect, BG_SELECTED)
        elif option.state & QStyle.StateFlag.State_MouseOver:
            painter.fillRect(option.rect, BG_HOVER)
        else:
            painter.fillRect(option.rect, BG)

        data = index.data(Qt.ItemDataRole.UserRole)
        if not data:
            painter.restore()
            return

        r = option.rect.adjusted(12, 6, -12, -6)
        unread = data.get("unread", False)

        if unread:
            painter.setBrush(UNREAD_DOT)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(r.x(), r.y() + 8, 8, 8)
            r.setX(r.x() + 16)

        font = QFont()
        font.setPixelSize(FONT_MD)
        if unread:
            font.setBold(True)
        painter.setFont(font)
        painter.setPen(TEXT_HI)
        sender = data.get("sender", "?")
        sender_w = painter.fontMetrics().horizontalAdvance(sender + "  ")
        painter.drawText(r.x(), r.y() + FONT_MD, sender)

        subject = data.get("subject", "")
        painter.setPen(TEXT_MID)
        font.setBold(False)
        painter.setFont(font)
        avail_w = r.width() - sender_w
        painter.drawText(r.x() + sender_w, r.y() + FONT_MD, avail_w, FONT_MD + 4,
                         Qt.TextFlag.TextSingleLine, subject)

        font.setPixelSize(FONT_SM)
        painter.setFont(font)
        snippet = data.get("snippet", "")
        painter.setPen(TEXT_LO)
        painter.drawText(r.x(), r.y() + FONT_MD + 18, r.width(), FONT_SM + 4,
                         Qt.TextFlag.TextSingleLine, snippet)

        date_str = data.get("date", "")
        try:
            dt = datetime.fromisoformat(date_str)
            date_str = dt.astimezone().strftime("%m-%d %H:%M")
        except Exception:
            pass
        painter.setPen(TEXT_LO)
        date_w = painter.fontMetrics().horizontalAdvance(date_str)
        painter.drawText(r.right() - date_w, r.y() + FONT_MD, date_str)
        painter.restore()

    def sizeHint(self, option, index):
        from PySide6.QtCore import QSize
        return QSize(option.rect.width(), 60)


class InboxListView(QListView):
    mail_selected = Signal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._model = QStandardItemModel(self)
        self.setModel(self._model)
        self.setItemDelegate(InboxItemDelegate(self))
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QListView.ScrollMode.ScrollPerPixel)
        self.selectionModel().currentChanged.connect(self._on_selection)

        # Placeholder shown while list is empty (loading)
        from PySide6.QtWidgets import QLabel
        self._placeholder = QLabel("加载中...", self)
        self._placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._placeholder.setStyleSheet(f"color: {TEXT_LO}; font-size: 14px;")
        self._placeholder.setGeometry(0, 0, self.width(), 60)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, '_placeholder'):
            self._placeholder.setGeometry(0, 0, self.width(), 60)

    def set_inbox(self, mails: list[dict]) -> None:
        self._model.clear()
        for m in mails:
            item = QStandardItem()
            item.setData(m, Qt.ItemDataRole.UserRole)
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            self._model.appendRow(item)
        self._placeholder.setVisible(len(mails) == 0)

    def append_new(self, mails: list[dict]) -> None:
        for m in reversed(mails):
            item = QStandardItem()
            item.setData(m, Qt.ItemDataRole.UserRole)
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            self._model.insertRow(0, item)

    def _on_selection(self, current, _prev):
        if not current.isValid():
            return
        data = current.data(Qt.ItemDataRole.UserRole)
        if data:
            self.mail_selected.emit(data)

