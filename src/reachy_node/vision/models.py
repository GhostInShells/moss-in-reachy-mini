from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Literal
import numpy as np
from PIL import Image
from ghoshell_moss import Base64Image
from numpy.typing import NDArray


@dataclass
class HandGesture:
    """Hand gesture detection result (in original-image pixel coordinates)."""
    name: str
    bbox: NDArray[np.float32]  # [x1, y1, x2, y2]
    confidence: float = 1.0
    score: float = 0.0

    def __post_init__(self):
        if self.score == 0.0:
            self.score = self.confidence


@dataclass
class Position:
    """Face position information.

    Identity fields are separated (visual-track-foundation):
    - ``face_id``: anonymous face identifier assigned by vision_infer (e.g. "face_0001"), stable across frames.
    - ``display_label``: human-facing display name ("visitor_3" | "Alice").
    - ``strong_identity_name``: strong identity match result ("Alice" | None).
    During the compatibility period, ``name`` / ``is_recognized`` are kept as aliases
    of the fields above and will be migrated gradually.
    """
    bbox: np.ndarray
    center: NDArray[np.float32]
    roll: float = 0.0
    confidence: float = 1.0
    face_id: Optional[str] = None
    person_id: Optional[str] = None
    display_label: Optional[str] = None
    strong_identity_name: Optional[str] = None
    is_strong_identity: bool = False
    # Legacy fields (compatibility period): derived from display_label / is_strong_identity during construction
    name: Optional[str] = None
    is_recognized: bool = False

    def __post_init__(self):
        # display_label and name are aliases of each other (display_label is the display source of truth)
        if self.display_label is None and self.name is not None:
            self.display_label = self.name
        if self.name is None:
            self.name = self.display_label
        # Reconcile the three strong-identity fields: strong_identity_name / is_strong_identity / is_recognized
        if self.strong_identity_name is not None:
            self.is_strong_identity = True
            self.is_recognized = True
        elif self.is_strong_identity:
            self.is_recognized = True
            if self.name is not None:
                self.strong_identity_name = self.name
        elif self.is_recognized and self.name is not None:
            # Legacy callers only pass is_recognized=True + name
            self.is_strong_identity = True
            self.strong_identity_name = self.name


@dataclass
class KnownFace:
    """Known face information"""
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
    """Perception snapshot. Perceiver produces one immutable snapshot per inference round."""
    image: NDArray[np.uint8]       # RGB format
    positions: List[Position]
    timestamp: float
    version: int
    hands: List[HandGesture] = field(default_factory=list)  # Hands detected in this frame (original-image pixel boxes), for debug visualization

    def to_base64_image(self) -> Base64Image:
        img_pil = Image.fromarray(self.image)
        img_pil = img_pil.resize((512, 512))
        return Base64Image.from_pil_image(img_pil)


@dataclass(frozen=True)
class VisualTrack:
    """Tracking-level snapshot of a visual face (including lifecycle state).

    ``position`` is the frame-level snapshot from the last time the face was visible
    (bbox/center/identity, etc.); even if this frame is ``temporarily_lost`` with no
    new detection, the previous position is retained.
    """
    face_id: str
    position: Position
    first_seen_at: float
    last_seen_at: float
    state: Literal["visible", "temporarily_lost"]


@dataclass(frozen=True)
class VisualTrackEvent:
    """Lifecycle fact event for a face.

    ``face_identity_matched`` — face_id stays the same and only gains a strong identity,
    which a snapshot diff cannot detect, so it must be expressed as an event.
    """
    type: Literal[
        "face_started",
        "face_identity_matched",
        "face_temporarily_lost",
        "face_reappeared",
        "face_ended",
    ]
    face_id: str
    timestamp: float
    strong_identity_name: Optional[str] = None


def get_position_by_track_name(positions: List[Position], track_name: str) -> Position | None:
    if not track_name:
        return None
    for p in positions:
        if p.name == track_name:
            return p
    return None


def get_position_by_face_id(positions: List[Position], face_id: str) -> Position | None:
    """Find a Position by face_id."""
    if not face_id:
        return None
    for p in positions:
        if p.face_id == face_id:
            return p
    return None


def get_position_by_person_id(positions: List[Position], person_id: str) -> Position | None:
    """Find a Position by the identity primary key person_id. face_id changes as a face
    leaves/re-enters, while person_id persists across sessions—used to re-resolve a live
    face by identity when the target face_id no longer matches."""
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


def associate_hand_to_face(
    hand_bbox: np.ndarray,
    positions: List[Position],
    *,
    max_dx_face_w: float = 1.5,
    band_above_face_h: float = 1.0,
    band_below_face_h: float = 3.0,
    size_ratio_bounds: tuple[float, float] = (0.25, 4.0),
) -> Optional[str]:
    """Attribute a hand gesture to the most suitable face, returning its ``face_id`` or None."""
    if not positions:
        return None
    hx1, hy1, hx2, hy2 = (float(v) for v in hand_bbox[:4])
    hand_cx = (hx1 + hx2) / 2.0
    hand_cy = (hy1 + hy2) / 2.0
    hand_area = max(hx2 - hx1, 0.0) * max(hy2 - hy1, 0.0)

    best_fid: Optional[str] = None
    best_cost = float("inf")
    lo, hi = size_ratio_bounds
    for p in positions:
        if p.face_id is None:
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
            best_fid = p.face_id
    return best_fid
