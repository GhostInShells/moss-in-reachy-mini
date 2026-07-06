from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Literal
import numpy as np
from PIL import Image
from ghoshell_moss import Base64Image
from numpy.typing import NDArray

from framework.vision.gesture_backend import HandGesture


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
    hands: List[HandGesture] = field(default_factory=list)  # 本帧检测到的手(原图像素框),调试可视化用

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


def get_position_by_person_id(positions: List[Position], person_id: str) -> Position | None:
    """按身份主键 person_id 查找 Position。track_id 会随 track 死亡/重建而变，
    person_id 跨 track 持久——用于目标 track_id 失配时按身份重新解析 live track。"""
    if not person_id:
        return None
    for p in positions:
        if p.person_id == person_id:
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


def associate_hand_to_track(
    hand_bbox: np.ndarray,
    positions: List[Position],
    *,
    max_dx_face_w: float = 1.5,
    band_above_face_h: float = 1.0,
    band_below_face_h: float = 3.0,
    size_ratio_bounds: tuple[float, float] = (0.25, 4.0),
) -> Optional[str]:
    """把一只手(像素框)归属到最合适的人脸 track,返回其 ``track_id`` 或 None。

    纯像素几何,无状态:手中心须落在某张脸的横向邻域(``|dx| ≤ max_dx_face_w·face_w``)
    与纵向条带(脸上方 ``band_above_face_h·face_h`` 到脸下方 ``band_below_face_h·face_h``)
    内,且手/脸面积比在 ``size_ratio_bounds`` 内(滤掉离得近但明显不成比例的错配)。
    满足门限的候选里按横向偏移 ``|dx|/face_w`` 取最小代价者。``hand_bbox`` 与
    ``Position.bbox`` 同为原图像素 ``[x1,y1,x2,y2]``。
    """
    if not positions:
        return None
    hx1, hy1, hx2, hy2 = (float(v) for v in hand_bbox[:4])
    hand_cx = (hx1 + hx2) / 2.0
    hand_cy = (hy1 + hy2) / 2.0
    hand_area = max(hx2 - hx1, 0.0) * max(hy2 - hy1, 0.0)

    best_track: Optional[str] = None
    best_cost = float("inf")
    lo, hi = size_ratio_bounds
    for p in positions:
        if p.track_id is None:
            continue
        fx1, fy1, fx2, fy2 = (float(v) for v in p.bbox[:4])
        fw = fx2 - fx1
        fh = fy2 - fy1
        if fw <= 0 or fh <= 0:
            continue
        face_cx = (fx1 + fx2) / 2.0
        dx = abs(hand_cx - face_cx)
        if dx > max_dx_face_w * fw:
            continue
        if hand_cy < fy1 - band_above_face_h * fh:
            continue
        if hand_cy > fy2 + band_below_face_h * fh:
            continue
        face_area = fw * fh
        if face_area > 0 and hand_area > 0:
            ratio = hand_area / face_area
            if ratio < lo or ratio > hi:
                continue
        cost = dx / fw
        if cost < best_cost:
            best_cost = cost
            best_track = p.track_id
    return best_track
