"""布局区域 — 舞台浮层（Apple 式无框）。

TrafficLights：左上角悬浮窗控三灯（关闭/最小化/全屏）。
FlowTimeline：左下角剧本风格时间线——Ghost/人/环境的对话流按时间序排列，
每条为标签条 + 居中正文，无框无盒，如舞台上的台词投影。
AppRail：右缘 app 状态铭文。
StateGlyph：右下角 course 状态铭文（四态 + 当前 course），RailDivider 淡线隔开 app 名录。
ShellButtons：右下角壳层功能钮。
"""

import html
import re
import time

from PySide6.QtCore import QPropertyAnimation, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFontMetrics, QPainter
from PySide6.QtWidgets import (
    QGraphicsOpacityEffect, QHBoxLayout, QLabel, QPushButton,
    QVBoxLayout, QWidget,
)

from . import theme
from .panel_spec import SlotKind, StreamSlot, slots_of


class TrafficLights(QWidget):
    """左上角悬浮窗控三灯（红黄绿），无框窗口的关闭/最小化/全屏。"""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        close_btn = self._dot("#FF5F57", "#FF7B73")
        close_btn.setToolTip("关闭")
        close_btn.clicked.connect(lambda: self.window().close())
        layout.addWidget(close_btn)
        min_btn = self._dot("#FEBC2E", "#FFD059")
        min_btn.setToolTip("最小化")
        min_btn.clicked.connect(lambda: self.window().showMinimized())
        layout.addWidget(min_btn)
        full_btn = self._dot("#28C840", "#5FD675")
        full_btn.setToolTip("全屏 / 还原")
        full_btn.clicked.connect(self._toggle_fullscreen)
        layout.addWidget(full_btn)

        self.adjustSize()

    def _toggle_fullscreen(self) -> None:
        win = self.window()
        if win.isFullScreen():
            win.showNormal()
        else:
            win.showFullScreen()

    @staticmethod
    def _dot(color: str, hover: str) -> QPushButton:
        btn = QPushButton()
        btn.setFixedSize(12, 12)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setStyleSheet(
            f"QPushButton {{ background: {color}; border: none; border-radius: 6px; }}"
            f"QPushButton:hover {{ background: {hover}; }}"
        )
        return btn


_TL_MAX_ENTRIES = 24
_TL_FLUSH_MS = 50
_TL_MIN_OPACITY = 0.10
_AMBIENT_MERGE_WINDOW = 5.0  # 同源 ambient 在此窗口内聚合成一条，多行展示

_SCRIPT_LABELS = {"logos": "GHOST", "talk": "你", "ambient": "背景"}
_SRC_RE = re.compile(r"^\[([^\]]+)\]\s*")


class _LabelBar(QWidget):
    """剧本标签条：极淡细线 + 大写标签 + 极淡细线，居中。"""

    def __init__(self, text: str, color: str, parent: QWidget | None = None):
        super().__init__(parent)
        self._text = text
        self._color = QColor(color)
        self.setFixedHeight(12)

    def set_label(self, text: str) -> None:
        self._text = text
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt override)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = p.font()
        font.setPixelSize(9)
        p.setFont(font)
        fm = QFontMetrics(font)
        text_w = fm.horizontalAdvance(self._text)
        y = self.height() // 2

        lc = QColor(self._color)
        lc.setAlpha(50)
        p.setPen(lc)

        gap = 10
        left_end = int((self.width() - text_w) / 2 - gap)
        right_start = int((self.width() + text_w) / 2 + gap)
        if left_end > 4:
            p.drawLine(4, y, left_end, y)
        if right_start < self.width() - 4:
            p.drawLine(right_start, y, self.width() - 4, y)

        tc = QColor(self._color)
        tc.setAlpha(90)
        p.setPen(tc)
        p.drawText(0, 0, self.width(), self.height(),
                   Qt.AlignmentFlag.AlignCenter, self._text)


class _ScriptEntry(QWidget):
    """剧本风格的一条：标签条 + 居中正文。

    高度计算：label_bar 固定 15px + spacing 8px + content 自适高度。
    内容 QLabel 开 word wrap，高度由当前宽度决定。
    """

    _LABEL_H = 12
    _GAP = 6

    def __init__(self, slot: StreamSlot, parent: QWidget | None = None):
        super().__init__(parent)
        self.slot = slot
        self._buffer = ""

        label = _SCRIPT_LABELS.get(slot.id, slot.title.upper())
        self._label_bar = _LabelBar(label, slot.accent, self)

        size = {"logos": 14, "talk": 12}.get(slot.id, 11)
        color = theme.TEXT_LO if slot.id == "ambient" else theme.TEXT_MID
        self._content = QLabel(self)
        self._content.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._content.setWordWrap(True)
        self._content.setTextFormat(Qt.TextFormat.PlainText)
        self._content.setStyleSheet(
            f"color: {color}; font-size: {size}px;"
            "background: transparent; border: none;"
        )

        self._effect = QGraphicsOpacityEffect(self)
        self._effect.setOpacity(1.0)
        self.setGraphicsEffect(self._effect)

    def content_height_for_width(self, width: int) -> int:
        return self._content.heightForWidth(width)

    def height_for_width(self, width: int) -> int:
        return self._LABEL_H + self._GAP + self.content_height_for_width(width)

    def layout_children(self, width: int) -> None:
        """给定宽度后摆放子件：label 贴顶，content 接在下方。"""
        self._label_bar.setGeometry(0, 0, width, self._LABEL_H)
        ch = self.content_height_for_width(width)
        self._content.setGeometry(0, self._LABEL_H + self._GAP, width, ch)

    def set_text(self, text: str) -> None:
        self._buffer = text
        self._content.setText(text)

    def append_text(self, text: str) -> None:
        self._buffer += text
        self._content.setText(self._buffer)

    def append_line(self, text: str) -> None:
        self._buffer += "\n" + text
        self._content.setText(self._buffer)

    def set_opacity(self, value: float) -> None:
        self._effect.setOpacity(value)


class FlowTimeline(QWidget):
    """舞台左下角的剧本风格时间线。

    Ghost／人／环境三轮对话按时间序排列，每条为标签条 + 居中正文。
    离散话语（talk）每条独立；ambient 同源 5s 窗口内聚合成一条多行；
    连续流（logos）同条追加。
    最新条目贴底、老条目向上渐隐（溢出顶部自然裁剪）。
    鼠标穿透，不挡舞台交互。
    定位由 StageContainer._layout_overlays 完成。
    """

    _SPACING = 16

    def __init__(self, slots: tuple[StreamSlot, ...], parent: QWidget | None = None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._slots = {s.id: s for s in slots_of(slots, SlotKind.TEXT)}
        self._entries: list[_ScriptEntry] = []
        self._pending: dict[str, list[str]] = {}

        self._last_ambient_ts = 0.0
        self._last_ambient_source = ""

        self._flush_timer = QTimer(self)
        self._flush_timer.setSingleShot(True)
        self._flush_timer.setInterval(_TL_FLUSH_MS)
        self._flush_timer.timeout.connect(self._flush)

    def append_text(self, slot_id: str, delta: str) -> None:
        """喂入入口。50ms 合并节流，logos 连续流同条追加，talk 每条独立，
        ambient 同源 5s 窗口内聚合。"""
        if slot_id not in self._slots or not delta:
            return
        self._pending.setdefault(slot_id, []).append(delta)
        if not self._flush_timer.isActive():
            self._flush_timer.start()

    def _flush(self) -> None:
        now = time.monotonic()
        for slot_id, chunks in self._pending.items():
            text = "".join(chunks)
            if slot_id == "ambient":
                m = _SRC_RE.match(text)
                source = m.group(1) if m else ""
                body = text[m.end():] if m else text
                if (
                    self._entries
                    and self._entries[-1].slot.id == "ambient"
                    and source == self._last_ambient_source
                    and (now - self._last_ambient_ts) < _AMBIENT_MERGE_WINDOW
                ):
                    self._entries[-1].append_line(body)
                else:
                    entry = _ScriptEntry(self._slots[slot_id], self)
                    if source:
                        entry._label_bar.set_label(f"背景 · {source}")
                    entry.set_text(body)
                    entry.show()
                    self._entries.append(entry)
                self._last_ambient_ts = now
                self._last_ambient_source = source
            elif slot_id == "talk":
                entry = _ScriptEntry(self._slots[slot_id], self)
                entry.set_text(text)
                entry.show()
                self._entries.append(entry)
            elif self._entries and self._entries[-1].slot.id == slot_id:
                self._entries[-1].append_text(text)
            else:
                entry = _ScriptEntry(self._slots[slot_id], self)
                entry.set_text(text)
                entry.show()
                self._entries.append(entry)
        self._pending.clear()

        self._cull()
        self._relayout()
        self._apply_fade()

    def _cull(self) -> None:
        while len(self._entries) > _TL_MAX_ENTRIES:
            old = self._entries.pop(0)
            old.setParent(None)
            old.deleteLater()

    def _relayout(self) -> None:
        """从底向上摆放条目。顶部溢出条目在父件边界自然裁剪。"""
        w = self.width()
        y = self.height()
        for entry in reversed(self._entries):
            h = entry.height_for_width(w)
            y -= h
            entry.setGeometry(0, y, w, h)
            entry.layout_children(w)
            entry.setVisible(y + h > 0)
            y -= self._SPACING

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        super().resizeEvent(event)
        self._relayout()

    def _apply_fade(self) -> None:
        n = len(self._entries)
        for i, entry in enumerate(self._entries):
            if n <= 2:
                entry.set_opacity(1.0)
            else:
                fade = i / (n - 1)
                entry.set_opacity(_TL_MIN_OPACITY + (1.0 - _TL_MIN_OPACITY) * fade)


class StateGlyph(QLabel):
    """右下角 course 状态铭文：中文态名（挂载内容时缀标题）+ 状态点，AppRail 同款行式。

    人面观测点，与 AI 侧 <states> 块 /【当前 course】行同源——人机两侧看同一事实。
    出现即有信息量：默认态（态名与内容双空）整枚隐藏，进 course 状态才现身；
    默认态挂着内容时只显标题不显态名。纯展示不可点（状态切换只走口令），
    无框无盒，鼠标穿透。定位由 StageContainer 完成（AppRail 上方右对齐），
    显隐与内容变宽经 changed 触发重定位。
    """

    changed = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setTextFormat(Qt.TextFormat.RichText)
        self.setStyleSheet(theme.mono_qss(size=11, color=theme.TEXT_MID))
        self.hide()  # 首次 set_state 前不占位（channel 尚未就绪）

    def set_state(self, label: str, content_title: str = "") -> None:
        if not label and not content_title:
            self.hide()
            self.changed.emit()
            return
        if label and content_title:
            body = (
                f"{html.escape(label)}&nbsp;·&nbsp;"
                f'<span style="color: {theme.TEXT_LO};">{html.escape(content_title)}</span>'
            )
        else:
            body = html.escape(label or content_title)
        self.setText(f'{body}&nbsp;&nbsp;<span style="color: {theme.GOOD};">●</span>')
        self.adjustSize()
        self.show()
        self.changed.emit()


class RailDivider(QLabel):
    """状态铭文与 app 名录之间的淡分割线，右对齐短标注明下方是什么。

    顶缘 1px 淡线 + 「apps」小字——线是边界，字是下段的名字。
    宽度由 StageContainer 按上下两段取宽对齐。
    """

    def __init__(self, parent: QWidget | None = None):
        super().__init__("apps", parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom)
        self.setStyleSheet(theme.mono_qss(size=8, color=theme.TEXT_LO, tracking=2))
        self.setFixedHeight(16)
        self.hide()

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt override)
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setPen(QColor(255, 255, 255, 18))
        painter.drawLine(0, 0, self.width(), 0)


class AppRail(QWidget):
    """右缘 app 状态铭文：状态点 + 小号 mono 短名，无框无盒（去框化拍板）。

    只呈现「活着的器官」——main.py 轮询过滤后只喂运行中的 app，
    新条目渐现。纯展示不可点：最终形态无键鼠，信息直接可见不靠 tooltip。
    定位由 StageContainer 完成，条目增减后经 items_changed 触发重定位。
    """

    items_changed = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(7)
        self._items: list = []

    def set_items(self, items: list) -> None:
        """全量重建（条目少、变化不频繁）。items: list[DockItem]。"""
        if items == self._items:
            return
        known = {it.fullname for it in self._items}
        self._items = list(items)

        layout = self.layout()
        while (child := layout.takeAt(0)) is not None:
            if (w := child.widget()) is not None:
                w.setParent(None)
                w.deleteLater()

        for it in items:
            row = self._row(it)
            layout.addWidget(row, alignment=Qt.AlignmentFlag.AlignRight)
            # show 默认走延迟事件,layout 在子件可见前按空尺寸计算,
            # 下面的 adjustSize 会拿到不含新条目的旧高度 —— 显式立即显示
            row.show()
            if it.fullname not in known:
                self._fade_in(row)

        layout.activate()
        self.adjustSize()
        self.items_changed.emit()

    @staticmethod
    def _row(item) -> QLabel:
        dot = theme.GOOD if item.running else theme.IDLE_DOT
        text = theme.TEXT_MID if item.running else theme.TEXT_LO
        row = QLabel(
            f'{html.escape(item.label)}&nbsp;&nbsp;<span style="color: {dot};">●</span>'
        )
        row.setTextFormat(Qt.TextFormat.RichText)
        row.setStyleSheet(theme.mono_qss(size=11, color=text))
        return row

    @staticmethod
    def _fade_in(row: QWidget) -> None:
        effect = QGraphicsOpacityEffect(row)
        row.setGraphicsEffect(effect)
        anim = QPropertyAnimation(effect, b"opacity", row)
        anim.setDuration(600)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.start(QPropertyAnimation.DeletionPolicy.DeleteWhenStopped)


class ShellButtons(QWidget):
    """右下角壳层功能钮：素材导入 / 文本输入。

    调试期鼠标交互，与纯展示的 AppRail 气质不同，独立贴角落。
    去框化：文字字形（+ / ⌘K），默认暗色，hover 才亮。
    """

    toolbox_requested = Signal()
    input_requested = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        for glyph, tooltip, signal in (
            ("+", "素材导入", self.toolbox_requested),
            ("⌘K", "文本输入", self.input_requested),
        ):
            btn = QPushButton(glyph)
            btn.setFixedHeight(26)
            btn.setMinimumWidth(26)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(tooltip)
            btn.setStyleSheet(
                "QPushButton {"
                f"  color: {theme.TEXT_LO}; background: transparent; border: none;"
                f"  border-radius: 13px; font-family: {theme.FONT_MONO};"
                "  font-size: 12px; padding: 0 6px;"
                "}"
                "QPushButton:hover {"
                f"  color: {theme.TEXT_HI};"
                "  background: rgba(255, 255, 255, 0.08);"
                "}"
            )
            btn.clicked.connect(signal.emit)
            layout.addWidget(btn)
        self.adjustSize()
