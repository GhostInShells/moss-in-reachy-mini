"""FaceRecognizer(framework.vision)按 person_id 存取 + 经 registry 加载的行为。

用 identity 单测的内存 Storage,不加载任何人脸模型——只验 enroll/match/load 不变量。
"""

import numpy as np
import pytest

from framework.identity.registry import PersonRef, PersonRegistry
from framework.vision.recognizer import FaceRecognizer


@pytest.fixture
def recognizer(storage, registry: PersonRegistry) -> FaceRecognizer:
    return FaceRecognizer(identity_storage=storage, registry=registry, backend_filename="known_faces.json")


def _emb(seed: float) -> np.ndarray:
    v = np.full(512, seed, dtype=np.float32)
    return v


def test_enroll_then_match(recognizer: FaceRecognizer):
    recognizer.enroll("chen_a3f8", _emb(1.0))
    assert recognizer.match(_emb(1.0)) == "chen_a3f8"


def test_match_below_threshold_returns_none(recognizer: FaceRecognizer):
    recognizer.enroll("chen_a3f8", np.array([1.0, 0.0] + [0.0] * 510, dtype=np.float32))
    # 正交向量 cosine=0 < 0.45 阈值
    assert recognizer.match(np.array([0.0, 1.0] + [0.0] * 510, dtype=np.float32)) is None


def test_enroll_is_incremental_average(recognizer: FaceRecognizer):
    recognizer.enroll("p", _emb(1.0))
    recognizer.enroll("p", _emb(3.0))
    # 两次平均 → 2.0,但仍与同方向向量强匹配
    assert recognizer.match(_emb(2.0)) == "p"
    assert recognizer.get_person_ids() == ["p"]


def test_load_reads_enabled_only(storage, registry: PersonRegistry):
    registry.add(PersonRef(person_id="on_1"))
    registry.add(PersonRef(person_id="off_1", enabled=False))
    r1 = FaceRecognizer(identity_storage=storage, registry=registry, backend_filename="known_faces.json")
    r1.enroll("on_1", _emb(1.0))
    r1.enroll("off_1", _emb(2.0))
    # 新建实例只加载 enabled 的人
    r2 = FaceRecognizer(identity_storage=storage, registry=registry, backend_filename="known_faces.json")
    assert r2.match(_emb(1.0)) == "on_1"
    assert "off_1" not in r2.get_person_ids()


def test_backend_isolation(storage, registry: PersonRegistry):
    registry.add(PersonRef(person_id="p"))
    face = FaceRecognizer(identity_storage=storage, registry=registry, backend_filename="known_faces.json")
    yolo = FaceRecognizer(identity_storage=storage, registry=registry, backend_filename="known_faces_yolo.json")
    face.enroll("p", _emb(1.0))
    # yolo backend 没有 p 的样本文件 → 不同实例互不串
    yolo2 = FaceRecognizer(identity_storage=storage, registry=registry, backend_filename="known_faces_yolo.json")
    assert yolo2.match(_emb(1.0)) is None


def test_remove_drops_in_memory_and_file(recognizer: FaceRecognizer, storage):
    recognizer.enroll("p", _emb(1.0))
    assert recognizer.remove("p") is True
    assert recognizer.match(_emb(1.0)) is None
    assert not storage.sub_storage("p").sub_storage("embeddings").exists("known_faces.json")
