import json
import logging
import threading
from typing import Dict, Optional, List

import numpy as np
from ghoshell_moss.contracts import Storage
from numpy.typing import NDArray

from framework.identity import Recognizer
from framework.identity.registry import PersonRegistry

logger = logging.getLogger(__name__)


class FaceRecognizer(Recognizer):
    """人脸识别器，按 person_id 存取 embedding。实现 identity.Recognizer 协议。

    每个人的 embedding 落在 ``identity/{pid}/embeddings/{backend}.json``，启动时
    遍历 ``persons.jsonl``(enabled)加载。同一 pid 多次 enroll 走增量平均。
    """

    modality = "face"

    def __init__(
        self,
        identity_storage: Storage,
        registry: PersonRegistry,
        backend_filename: str = "known_faces.json",
        recognition_threshold: float = 0.45,
    ):
        self._root = identity_storage
        self._registry = registry
        self._backend_filename = backend_filename
        self.recognition_threshold = recognition_threshold

        self._lock = threading.Lock()
        # person_id -> {"embedding": NDArray, "sample_count": int}
        self._embeddings: Dict[str, Dict] = {}
        self.load()

    def _embeddings_storage(self, person_id: str) -> Storage:
        return self._root.sub_storage(person_id).sub_storage("embeddings")

    def enroll(self, person_id: str, sample: NDArray[np.float32]) -> None:
        """录入一个样本到 person_id；同人增量平均。落 embeddings/{backend}.json。"""
        with self._lock:
            entry = self._embeddings.get(person_id)
            if entry is None:
                self._embeddings[person_id] = {
                    "embedding": np.asarray(sample, dtype=np.float32),
                    "sample_count": 1,
                }
                logger.info(f"Enrolled new face for person '{person_id}'")
            else:
                total = entry["sample_count"] + 1
                entry["embedding"] = (entry["embedding"] * entry["sample_count"] + sample) / total
                entry["sample_count"] = total
                logger.info(f"Updated face for person '{person_id}' (samples: {total})")

        self._save_person(person_id)

    def match(self, sample: NDArray[np.float32]) -> Optional[str]:
        """命中返回 person_id，否则 None。"""
        if not self._embeddings:
            return None

        best_pid: Optional[str] = None
        best_score = 0.0
        with self._lock:
            for pid, entry in self._embeddings.items():
                score = self._cosine_similarity(sample, entry["embedding"])
                logger.debug(f"match {pid} with similarity {score:.3f}")
                if score > best_score and score >= self.recognition_threshold:
                    best_score = score
                    best_pid = pid
        return best_pid

    def merge(self, loser_person_id: str, winner_person_id: str) -> None:
        """把 loser 的人脸特征折进 winner(撞名合并)。

        winner 没样本则直接接管 loser 的;都有则按 sample_count 加权平均。完事把
        loser 移出内存(不再被 match 命中),但**不删 loser 盘上的文件**——loser 由
        上层软删,生物数据留盘可恢复。只动当前 backend 的 embedding。
        """
        with self._lock:
            loser = self._embeddings.get(loser_person_id)
            if loser is None:
                return
            winner = self._embeddings.get(winner_person_id)
            if winner is None:
                self._embeddings[winner_person_id] = {
                    "embedding": loser["embedding"].copy(),
                    "sample_count": loser["sample_count"],
                }
            else:
                total = winner["sample_count"] + loser["sample_count"]
                winner["embedding"] = (
                    winner["embedding"] * winner["sample_count"]
                    + loser["embedding"] * loser["sample_count"]
                ) / total
                winner["sample_count"] = total
            self._embeddings.pop(loser_person_id, None)
        self._save_person(winner_person_id)
        logger.info("merged face %s into %s", loser_person_id, winner_person_id)

    def remove(self, person_id: str) -> bool:
        """从内存移除并删除 embeddings 文件。注意：软删请走 registry.set_enabled。"""
        with self._lock:
            existed = person_id in self._embeddings
            self._embeddings.pop(person_id, None)
        storage = self._embeddings_storage(person_id)
        if storage.exists(self._backend_filename):
            storage.remove(self._backend_filename)
        return existed

    def get_person_ids(self) -> List[str]:
        with self._lock:
            return list(self._embeddings.keys())

    def load(self) -> None:
        """遍历 registry(enabled)逐个读 embeddings/{backend}.json，缺则跳过。"""
        self._embeddings.clear()
        for ref in self._registry.list(enabled_only=True):
            storage = self._embeddings_storage(ref.person_id)
            if not storage.exists(self._backend_filename):
                continue
            try:
                data = json.loads(storage.get(self._backend_filename))
                self._embeddings[ref.person_id] = {
                    "embedding": np.array(data["embedding"], dtype=np.float32),
                    "sample_count": data.get("sample_count", 1),
                }
            except Exception as e:
                logger.error(f"Failed to load embedding for '{ref.person_id}': {e}")
        logger.info(f"Loaded {len(self._embeddings)} face embeddings ({self._backend_filename})")

    def _save_person(self, person_id: str) -> None:
        with self._lock:
            entry = self._embeddings.get(person_id)
            if entry is None:
                return
            data = {
                "embedding": entry["embedding"].tolist(),
                "sample_count": entry["sample_count"],
            }
        storage = self._embeddings_storage(person_id)
        storage.put(self._backend_filename, json.dumps(data, indent=4).encode())
        logger.info(f"Saved face embedding for '{person_id}' ({self._backend_filename})")

    def _cosine_similarity(self, a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))
