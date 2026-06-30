"""已登记声纹库。

Phase 1 默认用 ``NullVoiceprintRepository``(不登记长期声纹，一切只形成匿名
cluster)。``InMemoryVoiceprintRepository`` 提供可用的比对实现，供测试与
session 内临时登记；完整的登记/删除/持久化闭环留到 Phase 2。

embedding 约定为 **L2 归一化** 向量，故余弦相似度 = 点积。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
from numpy.typing import NDArray

from framework.speaker.recognizer import VoiceRecognizer


@dataclass
class VoiceprintProfile:
    """一个已登记者的声纹档案。"""

    person_id: str
    display_name: str
    embedding: NDArray[np.float32]
    metadata: dict[str, Any] = field(default_factory=dict)


class VoiceprintRepository(ABC):
    """已登记声纹的比对与管理接口。"""

    @abstractmethod
    def match(
        self, embedding: NDArray[np.float32]
    ) -> tuple[Optional[str], Optional[str], float]:
        """与库内档案比余弦相似度，返回最佳 (person_id, display_name, score)。

        无任何档案时返回 ``(None, None, 0.0)``。是否达标(VERIFY_THRESHOLD)由
        调用方判定，这里只返回最近的一个。
        """
        ...

    @abstractmethod
    def enroll(self, profile: VoiceprintProfile) -> None:
        """登记/更新一个声纹档案(需用户明确同意，Phase 2 完善)。"""
        ...

    @abstractmethod
    def remove(self, person_id: str) -> bool:
        """删除某人声纹；删除后只能再形成匿名 cluster。"""
        ...

    @abstractmethod
    def list_profiles(self) -> list[VoiceprintProfile]:
        """列出全部已登记档案。"""
        ...


class NullVoiceprintRepository(VoiceprintRepository):
    """空实现：永不匹配、不接受登记。Phase 1 默认。"""

    def match(
        self, embedding: NDArray[np.float32]
    ) -> tuple[Optional[str], Optional[str], float]:
        return None, None, 0.0

    def enroll(self, profile: VoiceprintProfile) -> None:
        return

    def remove(self, person_id: str) -> bool:
        return False

    def list_profiles(self) -> list[VoiceprintProfile]:
        return []


class InMemoryVoiceprintRepository(VoiceprintRepository):
    """内存实现:可比对、可临时登记，不持久化。供测试与 session 内使用。"""

    def __init__(self) -> None:
        self._profiles: dict[str, VoiceprintProfile] = {}

    def match(
        self, embedding: NDArray[np.float32]
    ) -> tuple[Optional[str], Optional[str], float]:
        if not self._profiles:
            return None, None, 0.0
        query = _l2_normalize(embedding)
        best_id: Optional[str] = None
        best_name: Optional[str] = None
        best_score = -1.0
        for profile in self._profiles.values():
            score = float(np.dot(query, _l2_normalize(profile.embedding)))
            if score > best_score:
                best_score, best_id, best_name = score, profile.person_id, profile.display_name
        return best_id, best_name, best_score

    def enroll(self, profile: VoiceprintProfile) -> None:
        self._profiles[profile.person_id] = profile

    def remove(self, person_id: str) -> bool:
        return self._profiles.pop(person_id, None) is not None

    def list_profiles(self) -> list[VoiceprintProfile]:
        return list(self._profiles.values())


def _l2_normalize(vec: NDArray[np.float32]) -> NDArray[np.float32]:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return arr
    return arr / norm


class RecognizerVoiceprintRepository(VoiceprintRepository):
    """把 unified-identity 的 ``VoiceRecognizer`` 适配成 ``VoiceprintRepository``。

    持久声纹由离线脚本(``scripts.enroll_voice``)写进 ``identity/{pid}/embeddings/``，
    listener 运行时只读:``match`` 出 ``(person_id, name, raw_score)``，是否达标由
    ``SpeakerIndex`` 的 VERIFY_THRESHOLD 把关(这里不 gating)。``name_resolver`` 注入
    ``IdentityService.resolve_name``——disabled 的人返回 None,自然不会被命名。
    """

    def __init__(
        self,
        recognizer: VoiceRecognizer,
        name_resolver: Callable[[str], Optional[str]],
    ) -> None:
        self._recognizer = recognizer
        self._name_resolver = name_resolver

    def match(
        self, embedding: NDArray[np.float32]
    ) -> tuple[Optional[str], Optional[str], float]:
        person_id, score = self._recognizer.match_score(embedding)
        if person_id is None:
            return None, None, 0.0
        return person_id, self._name_resolver(person_id), score

    def enroll(self, profile: VoiceprintProfile) -> None:
        self._recognizer.enroll(profile.person_id, profile.embedding)

    def remove(self, person_id: str) -> bool:
        return self._recognizer.remove(person_id)

    def list_profiles(self) -> list[VoiceprintProfile]:
        profiles: list[VoiceprintProfile] = []
        for pid in self._recognizer.get_person_ids():
            emb = self._recognizer.get_embedding(pid)
            if emb is None:
                continue
            profiles.append(
                VoiceprintProfile(
                    person_id=pid,
                    display_name=self._name_resolver(pid) or "",
                    embedding=emb,
                )
            )
        return profiles
