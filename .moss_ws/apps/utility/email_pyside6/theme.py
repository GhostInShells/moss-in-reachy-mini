"""Dark theme constants + global QSS stylesheet."""

BG = "#0b0d20"
BG_CARD = "#111328"
BG_HOVER = "#1a1e3a"
BG_SELECTED = "#1e2456"
TEXT_HI = "#e8eaff"
TEXT_MID = "#b4bceb"
TEXT_LO = "#6b7294"
ACCENT = "#5865f2"
ACCENT_GOOD = "#30d158"
ACCENT_BAD = "#ff453a"
UNREAD_DOT = "#5f8bff"
RADIUS = 18
RADIUS_INNER = 12
TITLE_BAR_HEIGHT = 40
STATUS_BAR_HEIGHT = 36
MIN_WIDTH = 820
MIN_HEIGHT = 560
FONT_SM = 12
FONT_MD = 13
FONT_LG = 15
FONT_XL = 18


def stylesheet() -> str:
    return f"""
    QMainWindow#emailWindow {{ background: transparent; }}
    QWidget#emailRoot {{ background: transparent; }}
    QWidget#emailInner {{ background: {BG}; border-radius: {RADIUS}px; }}
    QLabel {{ color: {TEXT_HI}; font-size: {FONT_MD}px; }}
    QListView {{ background: {BG}; border: none; outline: none; font-size: {FONT_MD}px; color: {TEXT_HI}; }}
    QListView::item {{ padding: 8px 12px; border-bottom: 1px solid rgba(180,188,235,0.06); background: {BG}; }}
    QListView::item:hover {{ background: {BG_HOVER}; }}
    QListView::item:selected {{ background: {BG_SELECTED}; }}
    QSplitter::handle {{ background: rgba(180,188,235,0.08); width: 1px; }}
    QPushButton {{ background: {ACCENT}; color: #fff; border: none; border-radius: 8px; padding: 6px 16px; font-size: {FONT_SM}px; }}
    QPushButton:hover {{ background: #6b75f5; }}
    QPushButton#secondaryBtn {{ background: rgba(255,255,255,0.06); color: {TEXT_MID}; }}
    QPushButton#secondaryBtn:hover {{ background: rgba(255,255,255,0.10); color: {TEXT_HI}; }}
    QTextBrowser {{ background: {BG}; border: none; color: {TEXT_MID}; font-size: {FONT_MD}px; }}
    QLineEdit, QTextEdit, QPlainTextEdit {{ background: rgba(255,255,255,0.05); border: 1px solid rgba(200,207,248,0.18); border-radius: {RADIUS_INNER}px; color: {TEXT_HI}; font-size: {FONT_MD}px; padding: 8px 12px; }}
    QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus {{ border-color: {ACCENT}; }}
    QComboBox {{ background: rgba(255,255,255,0.05); border: 1px solid rgba(200,207,248,0.18); border-radius: 8px; color: {TEXT_HI}; padding: 6px 12px; }}
    QComboBox::drop-down {{ border: none; }}
    QLabel#senderLabel {{ color: {TEXT_HI}; font-size: {FONT_MD}px; font-weight: 600; }}
    QLabel#subjectLabel {{ color: {TEXT_HI}; font-size: {FONT_LG}px; font-weight: 700; }}
    QLabel#dateLabel {{ color: {TEXT_LO}; font-size: {FONT_SM}px; }}
    QLabel#mutedLabel {{ color: {TEXT_LO}; font-size: {FONT_SM}px; }}
    """

