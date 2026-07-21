"""identity 单测的 test doubles 与 fixtures。

不碰文件系统、不加载人脸模型:内存版 Storage + 可控 Recognizer。
"""

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pytest
from numpy.typing import NDArray
from ghoshell_moss.contracts.workspace import Storage

from framework.identity import IdentityService, PersonRegistry, ProfileStore, Recognizer


class MemStorage(Storage):
    """dict 撑持的内存 Storage。继承协议 → 白嫖 read_model / write_model。

    所有 sub_storage 共享同一个 dict,用 prefix 区分目录,故跨层级读写自洽。
    """

    def __init__(self, files: Optional[Dict[str, bytes]] = None, prefix: str = "") -> None:
        self._files: Dict[str, bytes] = files if files is not None else {}
        self._prefix = prefix

    def _key(self, file_path) -> str:
        p = str(file_path)
        return f"{self._prefix}/{p}" if self._prefix else p

    def abspath(self) -> Path:
        return Path("/mem") / self._prefix

    def sub_storage(self, relative_path) -> "Storage":
        rp = str(relative_path)
        prefix = f"{self._prefix}/{rp}" if self._prefix else rp
        return MemStorage(self._files, prefix)

    def get(self, file_path) -> bytes:
        return self._files[self._key(file_path)]

    def put(self, file_path, content: bytes) -> None:
        self._files[self._key(file_path)] = content

    def append(self, file_path, content: bytes) -> None:
        key = self._key(file_path)
        self._files[key] = self._files.get(key, b"") + content

    def exists(self, file_path) -> bool:
        key = self._key(file_path)
        return key in self._files or any(k.startswith(key + "/") for k in self._files)

    def remove(self, file_path) -> None:
        self._files.pop(self._key(file_path), None)


class FakeRecognizer(Recognizer):
    """可控识别器——不加载任何模型。按 person_id 存最后一次 enroll 的样本。"""

    def __init__(self, modality: str = "face") -> None:
        self.modality = modality
        self.enrolled: Dict[str, NDArray[np.float32]] = {}
        self._match_result: Optional[str] = None

    def enroll(self, person_id: str, sample: NDArray[np.float32]) -> None:
        self.enrolled[person_id] = sample

    def match(self, sample: NDArray[np.float32]) -> Optional[str]:
        return self._match_result

    def merge(self, loser_person_id: str, winner_person_id: str) -> None:
        sample = self.enrolled.pop(loser_person_id, None)
        if sample is not None and winner_person_id not in self.enrolled:
            self.enrolled[winner_person_id] = sample

    def set_match(self, person_id: Optional[str]) -> None:
        self._match_result = person_id


@pytest.fixture
def storage() -> MemStorage:
    """identity 根 storage(内存)。"""
    return MemStorage()


@pytest.fixture
def profile_store(storage: MemStorage) -> ProfileStore:
    return ProfileStore(storage)


@pytest.fixture
def registry(storage: MemStorage) -> PersonRegistry:
    return PersonRegistry(storage)


@pytest.fixture
def face_recognizer() -> FakeRecognizer:
    return FakeRecognizer(modality="face")


@pytest.fixture
def voice_recognizer() -> FakeRecognizer:
    return FakeRecognizer(modality="voice")


@pytest.fixture
def service(
    profile_store: ProfileStore,
    face_recognizer: FakeRecognizer,
    registry: PersonRegistry,
) -> IdentityService:
    return IdentityService(profile_store, registry=registry, face_recognizer=face_recognizer)


@pytest.fixture
def embedding() -> NDArray[np.float32]:
    return np.ones(512, dtype=np.float32)
