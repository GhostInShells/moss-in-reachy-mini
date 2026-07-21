"""席位机制 — 状态流卡片的声明式席位表。

设计思想：状态卡片是**固定席位 + Topic 绑定**。席位表在启动时定死，
会话期间不增不减；每个席位声明自己的内容形态（kind），落位由形态
自动决定（TEXT → 顶部意识带，VISION → 右侧感知列），区域对席位
数量零假设，等分自适应、不滚动。

具体绑定哪些 Topic 尚未确定（topic 字段留空 = 占位席，卡片呈
"待接入"暗态）。后续 Topic 定型后改为从 runtime/configs/panel.yaml
加载，本文件的 DEFAULT_SLOTS 仅作缺省。
"""

from dataclasses import dataclass
from enum import Enum

from . import theme


class SlotKind(str, Enum):
    TEXT = "text"      # 文本流：大脑/听觉转写等 → 意识带
    VISION = "vision"  # 视频帧流：视觉等 → 感知列


@dataclass(frozen=True)
class StreamSlot:
    id: str
    title: str
    kind: SlotKind
    accent: str = theme.ACCENT_BLUE
    topic: str = ""  # 绑定的 Topic key；空 = 待接入占位


# 席位表：只保留已绑定/规划中的席位，新流出现时再加席
DEFAULT_SLOTS: tuple[StreamSlot, ...] = (
    StreamSlot(id="logos", title="Logos", kind=SlotKind.TEXT,
               accent=theme.ACCENT_BLUE, topic="logos"),
    StreamSlot(id="talk", title="Talk", kind=SlotKind.TEXT,
               accent=theme.ACCENT_TEAL, topic="hearing"),
    StreamSlot(id="ambient", title="Ambient", kind=SlotKind.TEXT,
               accent=theme.ACCENT_TEAL_LO, topic="hearing"),
    StreamSlot(id="vision", title="Vision", kind=SlotKind.VISION,
               accent=theme.ACCENT_ORANGE),
)


def slots_of(slots: tuple[StreamSlot, ...], kind: SlotKind) -> list[StreamSlot]:
    """按形态筛选席位（落位规则的唯一实现）。"""
    return [s for s in slots if s.kind == kind]
