"""session 内的说话人索引。

不持久化，每次 encounter 重建。两件事：
1. **匿名聚类(diarization)**：把同一人的多段语音归到同一个 cluster。
2. **识别(identification)**：和已登记声纹库比，命中则给出 person 身份与姓名。

阈值来自 Phase 0 真实音校准(见 design/phase0_benchmark/REPORT_real_trim.md)：
合成音给出的 0.48 偏乐观，真人音上 cluster 阈值落在 ~0.30。展会现场仍需再校准。

embedding 约定 **L2 归一化**，余弦相似度 = 点积。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from framework.speaker.contracts import SpeakerAttribution
from framework.speaker.voiceprint_repo import (
    NullVoiceprintRepository,
    VoiceprintRepository,
)

logger = logging.getLogger("moss")

# Phase 0 真实音校准值。
CLUSTER_THRESHOLD = 0.30  # 同 session 聚类:相似度高于此判为同一人
VERIFY_THRESHOLD = 0.40  # 识别已登记者:更严一档


@dataclass
class _Cluster:
    """一个匿名说话人 cluster：质心为成员 embedding 的(归一化)均值。"""

    cluster_id: str
    centroid: NDArray[np.float32]
    count: int


class SpeakerIndex:
    """session 内说话人索引。线程不安全，假定单消费者按 utterance 顺序调用。"""

    def __init__(
        self,
        session_id: str,
        repo: VoiceprintRepository | None = None,
        *,
        cluster_threshold: float = CLUSTER_THRESHOLD,
        verify_threshold: float = VERIFY_THRESHOLD,
    ) -> None:
        self._session_id = session_id
        self._repo = repo or NullVoiceprintRepository()
        self._cluster_threshold = cluster_threshold
        self._verify_threshold = verify_threshold
        self._clusters: dict[str, _Cluster] = {}
        self._next_idx = 0

    def match(self, embedding: NDArray[np.float32]) -> SpeakerAttribution:
        """归属一段 utterance 的 embedding。

        先做匿名聚类(总会落到某个 cluster)，再尝试识别已登记者；命中已登记则
        speaker_id 用 ``person:<id>`` 并带姓名，否则保持匿名 cluster。
        """
        emb = _l2_normalize(embedding)

        cluster_id, cluster_score = self._assign_cluster(emb)

        person_id, name, score = self._repo.match(emb)
        logger.info(
            "Voiceprint verify: pid=%s name=%s score=%.3f thr=%.2f (cluster=%s/%.3f)",
            person_id, name, score, self._verify_threshold, cluster_id, cluster_score,
        )
        if person_id is not None and score > self._verify_threshold:
            return SpeakerAttribution(
                speaker_id=f"person:{person_id}",
                speaker_name=name or "",
                score=score,
                is_known=True,
            )

        return SpeakerAttribution(
            speaker_id=cluster_id,
            speaker_name="",
            score=cluster_score,
            is_known=False,
        )

    def add_cluster(self, embedding: NDArray[np.float32]) -> str:
        """新建一个 cluster 并返回其 id。"""
        cluster_id = f"cluster:{self._session_id}:{self._next_idx:02d}"
        self._next_idx += 1
        self._clusters[cluster_id] = _Cluster(
            cluster_id=cluster_id,
            centroid=_l2_normalize(embedding),
            count=1,
        )
        return cluster_id

    def merge_clusters(self, keep_id: str, drop_id: str) -> None:
        """用户确认两个 cluster 是同一人时合并(drop 并入 keep)。"""
        if keep_id not in self._clusters or drop_id not in self._clusters:
            return
        keep = self._clusters[keep_id]
        drop = self._clusters[drop_id]
        total = keep.count + drop.count
        merged = (keep.centroid * keep.count + drop.centroid * drop.count) / total
        keep.centroid = _l2_normalize(merged)
        keep.count = total
        del self._clusters[drop_id]

    def _assign_cluster(self, emb: NDArray[np.float32]) -> tuple[str, float]:
        """找最近 cluster；够近则并入并更新质心，否则新建。"""
        best_id, best_score = self._nearest_cluster(emb)
        if best_id is None or best_score <= self._cluster_threshold:
            return self.add_cluster(emb), 1.0 if best_id is None else best_score
        self._update_cluster(best_id, emb)
        return best_id, best_score

    def _nearest_cluster(
        self, emb: NDArray[np.float32]
    ) -> tuple[str | None, float]:
        best_id: str | None = None
        best_score = -1.0
        for cluster in self._clusters.values():
            score = float(np.dot(emb, cluster.centroid))
            if score > best_score:
                best_score, best_id = score, cluster.cluster_id
        return best_id, best_score

    def _update_cluster(self, cluster_id: str, emb: NDArray[np.float32]) -> None:
        cluster = self._clusters[cluster_id]
        total = cluster.count + 1
        centroid = (cluster.centroid * cluster.count + emb) / total
        cluster.centroid = _l2_normalize(centroid)
        cluster.count = total


def _l2_normalize(vec: NDArray[np.float32]) -> NDArray[np.float32]:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return arr
    return arr / norm
