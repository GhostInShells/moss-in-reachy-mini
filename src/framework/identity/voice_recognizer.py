"""VoiceRecognizer：按 person_id 存取声纹 embedding。实现 identity.Recognizer 协议。

与 ``framework.vision.recognizer.FaceRecognizer`` 对称——同一 person_id 命名空间，
人脸认出 ``chen_a3f8``、声纹也认出 ``chen_a3f8``。差别只有维度(ECAPA 192)与默认文件名
(``voice_ecapa.json``)。声纹离线录入(``scripts.enroll_voice``)写盘，运行时 listener 只读。

**多质心存储**：每个 enroll 样本独立保存，比对取 max(逐样本, 均值质心)。此前的
增量平均把不同语气/距离/麦克风的样本抵消成模糊质心，真机单句得分波动大
(0.31~0.81)；分开存后"任一注册条件命中即认出"，且天然支持一人多通道
(近讲/远场)样本。旧格式(单 ``embedding`` 字段)读入时视为一个样本，向后兼容。

**不依赖 torch/speechbrain**：纯 numpy + identity，``import`` 不会拉起重依赖。
embedding 已 L2 归一化，余弦=点积，沿用 cosine 实现保持健壮。
"""

import json
import logging
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np
from ghoshell_moss.contracts import Storage
from numpy.typing import NDArray

from framework.identity import Recognizer
from framework.identity.registry import PersonRegistry

logger = logging.getLogger(__name__)


class VoiceRecognizer(Recognizer):
    """声纹识别器，按 person_id 存取 embedding(每样本一条，比对取 max)。

    每个人的样本落在 ``identity/{pid}/embeddings/{backend}.json``，启动时
    遍历 ``persons.jsonl``(enabled)加载。
    """

    modality = "voice"

    def __init__(
        self,
        identity_storage: Storage,
        registry: PersonRegistry,
        backend_filename: str = "voice_ecapa.json",
        recognition_threshold: float = 0.40,
    ):
        self._root = identity_storage
        self._registry = registry
        self._backend_filename = backend_filename
        self.recognition_threshold = recognition_threshold

        self._lock = threading.Lock()
        # person_id -> [embedding, ...]
        self._embeddings: Dict[str, List[NDArray[np.float32]]] = {}
        self.load()

    def _embeddings_storage(self, person_id: str) -> Storage:
        return self._root.sub_storage(person_id).sub_storage("embeddings")

    def enroll(self, person_id: str, sample: NDArray[np.float32]) -> None:
        """录入一个样本到 person_id；每样本独立保存。落 embeddings/{backend}.json。"""
        with self._lock:
            samples = self._embeddings.setdefault(person_id, [])
            samples.append(np.asarray(sample, dtype=np.float32))
            count = len(samples)
        logger.info(f"Enrolled voice sample for person '{person_id}' (samples: {count})")
        self._save_person(person_id)

    def match_score(self, sample: NDArray[np.float32]) -> Tuple[Optional[str], float]:
        """返回最近的 (person_id, 原始余弦)，**不做阈值判定**。

        每人取 max(逐样本余弦, 均值质心余弦)：同条件样本均值降噪更稳(旧行为)，
        跨通道/条件样本靠逐样本命中——两头不吃亏，严格不低于旧的单均值比对。
        给 VoiceprintRepository 适配器用：阈值由 SpeakerIndex 的 VERIFY_THRESHOLD
        统一把关，避免双重门限。无任何样本返回 ``(None, 0.0)``。
        """
        if not self._embeddings:
            return None, 0.0
        best_pid: Optional[str] = None
        best_score = -1.0
        with self._lock:
            for pid, samples in self._embeddings.items():
                candidates = list(samples)
                if len(samples) > 1:
                    candidates.append(np.mean(np.stack(samples), axis=0))
                for emb in candidates:
                    score = self._cosine_similarity(sample, emb)
                    if score > best_score:
                        best_score = score
                        best_pid = pid
        return best_pid, max(best_score, 0.0)

    def match(self, sample: NDArray[np.float32]) -> Optional[str]:
        """命中返回 person_id，否则 None(本地阈值 recognition_threshold)。"""
        pid, score = self.match_score(sample)
        if pid is not None and score >= self.recognition_threshold:
            return pid
        return None

    def merge(self, loser_person_id: str, winner_person_id: str) -> None:
        """把 loser 的声纹样本并进 winner(撞名合并)。语义同 FaceRecognizer。"""
        with self._lock:
            loser = self._embeddings.pop(loser_person_id, None)
            if loser is None:
                return
            self._embeddings.setdefault(winner_person_id, []).extend(loser)
        self._save_person(winner_person_id)
        logger.info("merged voice %s into %s", loser_person_id, winner_person_id)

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

    def get_embedding(self, person_id: str) -> Optional[NDArray[np.float32]]:
        """返回该人样本的均值(供展示/列表用；比对走 match_score 的 max)。"""
        with self._lock:
            samples = self._embeddings.get(person_id)
            if not samples:
                return None
            return np.mean(np.stack(samples), axis=0).astype(np.float32)

    def load(self) -> None:
        """遍历 registry(enabled)逐个读 embeddings/{backend}.json，缺则跳过。

        新格式 ``{"embeddings": [[...], ...]}``；旧格式单 ``embedding`` 视为一个样本。
        """
        self._embeddings.clear()
        total = 0
        for ref in self._registry.list(enabled_only=True):
            storage = self._embeddings_storage(ref.person_id)
            if not storage.exists(self._backend_filename):
                continue
            try:
                data = json.loads(storage.get(self._backend_filename))
                if "embeddings" in data:
                    raw = data["embeddings"]
                else:  # 旧格式: 增量平均后的单质心
                    raw = [data["embedding"]]
                self._embeddings[ref.person_id] = [
                    np.array(vec, dtype=np.float32) for vec in raw
                ]
                total += len(raw)
            except Exception as e:
                logger.error(f"Failed to load voice embedding for '{ref.person_id}': {e}")
        logger.info(
            f"Loaded {len(self._embeddings)} voice persons / {total} samples "
            f"({self._backend_filename})"
        )

    def _save_person(self, person_id: str) -> None:
        with self._lock:
            samples = self._embeddings.get(person_id)
            if not samples:
                return
            data = {
                "embeddings": [emb.tolist() for emb in samples],
                "sample_count": len(samples),
            }
        storage = self._embeddings_storage(person_id)
        storage.put(self._backend_filename, json.dumps(data, indent=4).encode())
        logger.info(f"Saved voice embeddings for '{person_id}' ({self._backend_filename})")

    def _cosine_similarity(self, a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))
