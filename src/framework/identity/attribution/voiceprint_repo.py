"""已登记声纹库。

embedding 约定为 **L2 归一化** 向量，故余弦相似度 = 点积。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray


@dataclass
class VoiceprintProfile:
    """一个已登记者的声纹档案。"""

    person_id: str
    embedding: NDArray[np.float32]
    metadata: dict[str, Any] = field(default_factory=dict)


class VoiceprintRepository(ABC):
    """已登记声纹的比对与管理接口。"""

    @abstractmethod
    def match(
        self, embedding: NDArray[np.float32]
    ) -> tuple[Optional[str], float]:
        """与库内档案比余弦相似度，返回最佳 (person_id, score)。

        无任何档案时返回 ``(None, 0.0)``。是否达标(VERIFY_THRESHOLD)由
        调用方判定，这里只返回最近的一个。display_name 由消费方自行解析。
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
    ) -> tuple[Optional[str], float]:
        return None, 0.0

    def enroll(self, profile: VoiceprintProfile) -> None:
        return

    def remove(self, person_id: str) -> bool:
        return False

    def list_profiles(self) -> list[VoiceprintProfile]:
        return []
