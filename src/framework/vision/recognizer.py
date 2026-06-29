import json
import logging
import threading
from typing import Dict, Optional, Tuple, Any, List

import numpy as np
from ghoshell_moss.contracts import Storage
from numpy.typing import NDArray

from framework.vision.base import BaseFaceRecognizer
from framework.vision.models import KnownFace

logger = logging.getLogger(__name__)


class FaceRecognizer(BaseFaceRecognizer):
    """已知人脸库，Lock 保护并发读写。不持有 InsightFace 实例。"""

    def __init__(
        self,
        recognition_threshold: float = 0.45,
        known_faces_storage: Optional[Storage] = None,
        known_faces_filename: str = "known_faces.json",
    ):
        self.recognition_threshold = recognition_threshold
        self.known_faces_storage = known_faces_storage

        self._lock = threading.Lock()
        self.known_faces: Dict[str, KnownFace] = {}
        self.known_faces_filename = known_faces_filename
        self.load()

    def match(self, embedding: NDArray[np.float32]) -> Tuple[Optional[str], float]:
        """Lock 内遍历 known_faces，返回 (name, score)。"""
        if not self.known_faces:
            return None, 0.0

        best_match = None
        best_score = 0.0

        with self._lock:
            for name, known_face in self.known_faces.items():
                similarity = self._cosine_similarity(embedding, known_face.embedding)
                logger.debug(f"match {name} with similarity {similarity:.3f}")
                if similarity > best_score and similarity >= self.recognition_threshold:
                    best_score = similarity
                    best_match = name

        return best_match, best_score

    def add(
        self,
        name: str,
        embedding: NDArray[np.float32],
        metadata: Optional[Dict[str, Any]] = None,
        save: bool = True,
    ) -> None:
        """Lock 内写入 + 自动持久化。"""
        with self._lock:
            if name in self.known_faces:
                existing = self.known_faces[name]
                total_samples = existing.sample_count + 1
                existing.embedding = (existing.embedding * existing.sample_count + embedding) / total_samples
                existing.sample_count = total_samples
                if metadata:
                    existing.metadata.update(metadata)
                logger.info(f"Updated known face '{name}' (samples: {total_samples})")
            else:
                self.known_faces[name] = KnownFace(
                    name=name,
                    embedding=embedding,
                    metadata=metadata or {},
                    sample_count=1
                )
                logger.info(f"Added new known face '{name}'")

        if save:
            self.save()

    def remove(self, name: str, save: bool = True) -> bool:
        with self._lock:
            if name in self.known_faces:
                del self.known_faces[name]
                logger.info(f"Removed known face '{name}'")
            else:
                return False

        if save:
            self.save()
        return True

    def rename(self, old_name: str, new_name: str, save: bool = True) -> bool:
        with self._lock:
            if old_name not in self.known_faces:
                return False
            if new_name in self.known_faces:
                raise ValueError(f"'{new_name}'已存在，请换一个名字")
            face = self.known_faces.pop(old_name)
            face.name = new_name
            self.known_faces[new_name] = face
            logger.info(f"Renamed known face '{old_name}' -> '{new_name}'")

        if save:
            self.save()
        return True

    def get_names(self) -> List[str]:
        with self._lock:
            return list(self.known_faces.keys())

    def load(self) -> None:
        """从存储加载已知人脸数据库。"""
        if not self.known_faces_storage:
            return
        if not self.known_faces_storage.exists(self.known_faces_filename):
            return
        try:
            json_bytes = self.known_faces_storage.get(self.known_faces_filename)
            data = json.loads(json_bytes)

            self.known_faces.clear()
            for name, face_data in data.get('known_faces', {}).items():
                self.known_faces[name] = KnownFace.from_dict(face_data)

            self.recognition_threshold = data.get('recognition_threshold', self.recognition_threshold)
            logger.info(f"Loaded {len(self.known_faces)} known faces")
        except Exception as e:
            logger.error(f"Failed to load known faces: {e}")
            raise

    def save(self) -> None:
        if not self.known_faces_storage:
            return
        try:
            with self._lock:
                data = {
                    'known_faces': {name: face.to_dict() for name, face in self.known_faces.items()},
                    'recognition_threshold': self.recognition_threshold
                }
            json_bytes = json.dumps(data, indent=4)
            self.known_faces_storage.put(self.known_faces_filename, json_bytes.encode())
            logger.info(f"Saved {len(self.known_faces)} known faces")
        except Exception as e:
            logger.error(f"Failed to save known faces: {e}")
            raise

    def _cosine_similarity(self, a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
        dot_product = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(dot_product / (norm_a * norm_b))
