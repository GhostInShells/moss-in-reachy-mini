"""视觉关闭时的空实现(Null Object)。

当 MOSS_VISION_MODELS_ENABLED=0 时,不构造真实的 Perceiver/FaceRecognizer,
而是注入这里的空对象。所有方法 no-op、查询返回空,让 state/component 无需散落
None 判断即可优雅降级。
"""

from typing import List, Optional

import numpy as np
from numpy.typing import NDArray

from framework.identity import Recognizer
from framework.vision.base import BasePerceiver
from framework.vision.models import Perception, VisualTrack, VisualTrackEvent
from framework.vision.presence_detector import PresenceEvent


class NullFaceRecognizer(Recognizer):
    """空识别器:无任何已知人脸,enroll no-op、match 永远 None。"""

    modality = "face"

    def enroll(self, person_id: str, sample: NDArray[np.float32]) -> None:
        return None

    def match(self, sample: NDArray[np.float32]) -> Optional[str]:
        return None


class NullPerceiver(BasePerceiver):
    """空视觉感知:不开线程、不取帧,永远没有感知结果与事件。"""

    def __init__(self):
        self.recognizer = NullFaceRecognizer()

    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None

    def get_latest(self) -> Optional[Perception]:
        return None

    def drain_events(self) -> List[PresenceEvent]:
        return []

    def get_tracks(self) -> List[VisualTrack]:
        return []

    def drain_track_events(self) -> List[VisualTrackEvent]:
        return []

    def enter_motion(self) -> None:
        return None

    def exit_motion(self) -> None:
        return None

    def extract_embedding(self, face_img: NDArray[np.uint8]) -> Optional[NDArray[np.float32]]:
        return None
