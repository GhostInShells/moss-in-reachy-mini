"""右侧悬浮身份名册面板 —— Apple 式无框，色调对齐 moshi 主题。

RosterPanel：浮在舞台右侧的身份卡片列表，展示在场/离场状态。
只做渲染，数据由 main.py 轮询喂入。声纹录入不在此范围。
"""

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QFrame, QGraphicsOpacityEffect, QHBoxLayout, QLabel,
    QScrollArea, QVBoxLayout, QWidget,
)

from . import theme

# -- 面板常量 --
_ROSTER_WIDTH = 280
_CARD_RADIUS = 12
_THUMB_SIZE = 44
_THUMB_GAP = 6
_ABSENT_OPACITY = 0.45


class _PersonCard(QFrame):
    """单张身份卡片：姓名 + 声纹标记 + 人脸缩略图行 + 在场辉光。"""

    def __init__(self, person: dict, parent: QWidget | None = None):
        super().__init__(parent)
        self._pid = person.get("person_id", "")
        self._name = person.get("name", self._pid)
        self.setObjectName("rosterCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)

        # 顶行：在场点 + 姓名 + 声纹标记
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(8)

        self._present_dot = QLabel()
        self._present_dot.setFixedSize(8, 8)
        self._present_dot.setAlignment(Qt.AlignmentFlag.AlignCenter)
        top.addWidget(self._present_dot, alignment=Qt.AlignmentFlag.AlignVCenter)

        name_lbl = QLabel(self._name)
        name_lbl.setStyleSheet(
            f"color: {theme.TEXT_HI}; font-size: 15px; font-weight: 600;"
            "background: transparent; border: none;"
        )
        top.addWidget(name_lbl)
        top.addStretch()

        has_voice = person.get("has_voice", False)
        badge = QLabel("声纹" if has_voice else "未录声纹")
        badge.setStyleSheet(
            f"color: {theme.GOOD if has_voice else theme.TEXT_LO};"
            "font-size: 10px; font-weight: 500;"
            "background: transparent; border: none;"
        )
        top.addWidget(badge)
        layout.addLayout(top)

        # 人脸缩略图行
        faces = person.get("faces", []) or []
        if faces:
            thumbs = QHBoxLayout()
            thumbs.setContentsMargins(0, 0, 0, 0)
            thumbs.setSpacing(_THUMB_GAP)
            for path in faces:
                thumb = QLabel()
                thumb.setFixedSize(_THUMB_SIZE, _THUMB_SIZE)
                thumb.setScaledContents(True)
                thumb.setStyleSheet(
                    "QLabel {"
                    "  border: none;"
                    f"  border-radius: {_CARD_RADIUS - 4}px;"
                    f"  background: {theme.BG};"
                    "}"
                )
                pix = QPixmap(path)
                if not pix.isNull():
                    thumb.setPixmap(pix)
                thumbs.addWidget(thumb)
            thumbs.addStretch()
            layout.addLayout(thumbs)

        # 整体透明度效果用于 absent 态
        self._fx = QGraphicsOpacityEffect(self)
        self._fx.setOpacity(1.0)
        self.setGraphicsEffect(self._fx)

        self.set_present(False)

    def set_present(self, on: bool) -> None:
        if on:
            self._present_dot.setStyleSheet(
                f"QLabel {{ background: {theme.GOOD}; border: none; border-radius: 4px; }}"
            )
            self._fx.setOpacity(1.0)
            self.setStyleSheet(
                "QFrame#rosterCard {"
                f"  background: {theme.MATERIAL_LT};"
                "  border: none;"
                f"  border-radius: {_CARD_RADIUS}px;"
                "}"
            )
        else:
            self._present_dot.setStyleSheet(
                f"QLabel {{ background: {theme.IDLE_DOT}; border: none; border-radius: 4px; }}"
            )
            self._fx.setOpacity(_ABSENT_OPACITY)
            self.setStyleSheet(
                "QFrame#rosterCard {"
                f"  background: {theme.MATERIAL_LT};"
                "  border: none;"
                f"  border-radius: {_CARD_RADIUS}px;"
                "}"
            )


class RosterPanel(QWidget):
    """右侧悬浮身份名册。无框无背景盒，卡片即是全部内容。

    上半：标题行 + 统计；下半：scrollable 人物卡片列表。
    由外部通过 refresh() / update_presence() 喂数据。
    """

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedWidth(_ROSTER_WIDTH)
        self.hide()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        # 标题行
        header = QHBoxLayout()
        header.setContentsMargins(4, 0, 4, 0)
        title = QLabel("在场身份")
        title.setStyleSheet(
            f"color: {theme.TEXT_HI}; font-size: 14px; font-weight: 600;"
            "background: transparent; border: none;"
        )
        header.addWidget(title)
        header.addStretch()
        self._stats = QLabel("")
        self._stats.setStyleSheet(theme.mono_qss(size=10, color=theme.TEXT_LO))
        header.addWidget(self._stats)
        layout.addLayout(header)

        # 滚动卡片区
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet(
            "QScrollArea { background: transparent; border: none; }"
            "QScrollArea > QWidget > QWidget { background: transparent; }"
        )
        self._card_wrap = QWidget()
        self._card_wrap.setStyleSheet("background: transparent;")
        self._card_layout = QVBoxLayout(self._card_wrap)
        self._card_layout.setContentsMargins(0, 0, 0, 0)
        self._card_layout.setSpacing(8)
        self._card_layout.addStretch()
        scroll.setWidget(self._card_wrap)
        layout.addWidget(scroll, stretch=1)

        self._cards: dict[str, _PersonCard] = {}
        self._present_keys: set = set()
        self._vision_ready = False

    # -- 公开 API -------------------------------------------------------------

    def refresh(self, people: list[dict]) -> None:
        """全量刷新名册。people: [{person_id, name, has_voice, faces[]}]。"""
        if not people:
            self.hide()
            return

        new_ids = {p.get("person_id", "") for p in people}
        old_ids = set(self._cards.keys())

        for pid in old_ids - new_ids:
            card = self._cards.pop(pid)
            self._card_layout.removeWidget(card)
            card.deleteLater()

        for p in people:
            pid = p.get("person_id", "")
            in_set = pid in self._present_keys
            if pid in self._cards:
                self._cards[pid].set_present(self._vision_ready and in_set)
            else:
                card = _PersonCard(p)
                card.set_present(self._vision_ready and in_set)
                self._card_layout.insertWidget(self._card_layout.count() - 1, card)
                self._cards[pid] = card

        self._cards = {pid: self._cards[pid] for pid in new_ids if pid in self._cards}
        self._update_stats()
        if self._vision_ready:
            self.show()

    def update_presence(self, present_keys: set, strangers: int, ready: bool) -> None:
        """更新在场状态。present_keys: {person_id, ...}。"""
        self._present_keys = present_keys
        self._vision_ready = ready
        for pid, card in self._cards.items():
            card.set_present(ready and pid in present_keys)
        self._update_stats()
        if ready and self._cards:
            self.show()
        else:
            self.hide()

    def _update_stats(self) -> None:
        n_present = sum(1 for c in self._cards.values()
                        if c._present_dot.styleSheet() and theme.GOOD in c._present_dot.styleSheet())
        n_total = len(self._cards)
        if self._vision_ready:
            self._stats.setText(f"{n_present} 在场 · {n_total} 已录")
        else:
            self._stats.setText(f"{n_total} 已录")
