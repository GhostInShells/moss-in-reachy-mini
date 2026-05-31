from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
import numpy as np
from PIL import Image
from ghoshell_moss import Base64Image
from numpy.typing import NDArray


@dataclass
class Position:
    """人脸位置信息"""
    bbox: np.ndarray
    center: NDArray[np.float32]
    roll: float = 0.0
    confidence: float = 1.0
    name: Optional[str] = None
    embedding: Optional[NDArray[np.float32]] = None
    is_recognized: bool = False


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
    """感知快照。FacePerceiver 每轮推理产出一个不可变快照。"""
    image: NDArray[np.uint8]       # RGB 格式
    positions: List[Position]
    timestamp: float
    version: int

    def to_base64_image(self) -> Base64Image:
        img_pil = Image.fromarray(self.image)
        img_pil = img_pil.resize((512, 512))
        return Base64Image.from_pil_image(img_pil)


def get_position_by_track_name(positions: List[Position], track_name: str) -> Position | None:
    if not track_name:
        return None
    for p in positions:
        if p.name == track_name:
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
