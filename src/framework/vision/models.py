from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Literal
import numpy as np
from PIL import Image
from ghoshell_moss import Base64Image
from numpy.typing import NDArray


@dataclass
class Position:
    """人脸位置信息。

    身份字段分离（visual-track-foundation）：
    - ``track_id``: 与姓名无关的稳定视觉实体（"track_<n>"），下游一律用它建关联。
    - ``display_label``: 给人看的显示名（"visitor_3" | "Alice"）。
    - ``strong_identity_name``: 强身份匹配结果（"Alice" | None）。
    兼容期 ``name`` / ``is_recognized`` 作为上述字段的别名保留，逐步迁移。
    """
    bbox: np.ndarray
    center: NDArray[np.float32]
    roll: float = 0.0
    confidence: float = 1.0
    embedding: Optional[NDArray[np.float32]] = None
    track_id: Optional[str] = None
    person_id: Optional[str] = None
    display_label: Optional[str] = None
    strong_identity_name: Optional[str] = None
    is_strong_identity: bool = False
    # 旧字段（兼容期）：构造时由 display_label / is_strong_identity 派生
    name: Optional[str] = None
    is_recognized: bool = False

    def __post_init__(self):
        # display_label 与 name 互为别名（display_label 为显示真值）
        if self.display_label is None and self.name is not None:
            self.display_label = self.name
        if self.name is None:
            self.name = self.display_label
        # 强身份三字段 reconcile：strong_identity_name / is_strong_identity / is_recognized
        if self.strong_identity_name is not None:
            self.is_strong_identity = True
            self.is_recognized = True
        elif self.is_strong_identity:
            self.is_recognized = True
            if self.name is not None:
                self.strong_identity_name = self.name
        elif self.is_recognized and self.name is not None:
            # 旧调用方只传 is_recognized=True + name
            self.is_strong_identity = True
            self.strong_identity_name = self.name


@dataclass
class KnownFace:
    """已知人脸信息"""
    name: str
    embedding: NDArray[np.float32]
    metadata: Dict[str, Any] = field(default_factory=dict)
    sample_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            'name': self.name,
            'embedding': self.embedding.tolist(),
            'metadata': self.metadata,
            'sample_count': self.sample_count
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'KnownFace':
        return cls(
            name=data['name'],
            embedding=np.array(data['embedding'], dtype=np.float32),
            metadata=data.get('metadata', {}),
            sample_count=data.get('sample_count', 0)
        )


@dataclass
class Perception:
    """感知快照。Perceiver 每轮推理产出一个不可变快照。"""
    image: NDArray[np.uint8]       # RGB 格式
    positions: List[Position]
    timestamp: float
    version: int

    def to_base64_image(self) -> Base64Image:
        img_pil = Image.fromarray(self.image)
        img_pil = img_pil.resize((512, 512))
        return Base64Image.from_pil_image(img_pil)


@dataclass(frozen=True)
class VisualTrack:
    """视觉 track 的 tracker 级快照（含生命周期状态），供需要 track 生死的服务查询。

    ``position`` 是该 track 最后一次可见时的帧级快照（bbox/center/identity 等）；
    即使本帧 ``temporarily_lost`` 没有新检测，仍保留上次的 position。生命周期字段
    （first_seen/last_seen/state）是 tracker 级、跨帧持久的，Position 表达不了。
    见 visual-track-foundation data-contracts.md。
    """
    track_id: str
    position: Position
    first_seen_at: float
    last_seen_at: float
    state: Literal["visible", "temporarily_lost"]


@dataclass(frozen=True)
class VisualTrackEvent:
    """track 生命周期事实事件。是内部原始事实，不蕴含打招呼/寻找/记住等行为决策。

    与 ``PresenceEvent`` 的区别：后者是带阈值防抖的行为层信号；本事件是 tracker
    每个 tick 的裸事实，无防抖。``track_identity_matched`` 尤其重要——track_id 不变、
    仅获得强身份，快照 diff 无法察觉，必须靠事件表达。
    """
    type: Literal[
        "track_started",
        "track_identity_matched",
        "track_temporarily_lost",
        "track_reappeared",
        "track_ended",
    ]
    track_id: str
    timestamp: float
    strong_identity_name: Optional[str] = None


def get_position_by_track_name(positions: List[Position], track_name: str) -> Position | None:
    if not track_name:
        return None
    for p in positions:
        if p.name == track_name:
            return p
    return None


def get_position_by_track_id(positions: List[Position], track_id: str) -> Position | None:
    """按稳定 track_id 查找 Position。新代码应优先使用本函数。"""
    if not track_id:
        return None
    for p in positions:
        if p.track_id == track_id:
            return p
    return None


def get_closest_position(positions: List[Position]) -> Optional[Position]:
    if not positions:
        return None
    if len(positions) == 1:
        return positions[0]
    sorted_positions = sorted(
        positions,
        key=lambda p: (p.bbox[2] - p.bbox[0]) * (p.bbox[3] - p.bbox[1]),
        reverse=True
    )
    return sorted_positions[0]
