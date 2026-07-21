"""VoiceprintStore 按 person_id 存取 + 经 registry 加载的行为。

纯 numpy、不加载 torch，验证多质心存储、兼容旧格式、跨实例持久化。
"""

import json

import numpy as np
import pytest
from numpy.typing import NDArray

from framework.identity.attribution.voiceprint_repo import VoiceprintProfile
from framework.identity.attribution.voiceprint_store import VoiceprintStore
from framework.identity.registry import PersonRef, PersonRegistry


def _emb(seed: float, dim: int = 192) -> NDArray[np.float32]:
    return np.full(dim, seed, dtype=np.float32)


@pytest.fixture
def store(storage, registry: PersonRegistry) -> VoiceprintStore:
    return VoiceprintStore(identity_storage=storage, registry=registry)


def test_enroll_then_match(store: VoiceprintStore):
    store.enroll(VoiceprintProfile(person_id="chen_a3f8", embedding=_emb(1.0)))
    pid, score = store.match(_emb(1.0))
    assert pid == "chen_a3f8"
    assert score == pytest.approx(1.0, abs=1e-5)


def test_match_score_does_not_gate(store: VoiceprintStore):
    store.enroll(VoiceprintProfile(
        person_id="p",
        embedding=np.array([1.0, 0.0] + [0.0] * 190, dtype=np.float32),
    ))
    pid, score = store.match(np.array([0.0, 1.0] + [0.0] * 190, dtype=np.float32))
    assert pid == "p"
    assert score == pytest.approx(0.0, abs=1e-6)


def test_match_score_empty(store: VoiceprintStore):
    pid, score = store.match(_emb(0.5))
    assert pid is None
    assert score == 0.0


def test_enroll_accumulates_samples(store: VoiceprintStore):
    store.enroll(VoiceprintProfile(person_id="p", embedding=np.array([1.0, 0.0] + [0.0] * 190, dtype=np.float32)))
    store.enroll(VoiceprintProfile(person_id="p", embedding=np.array([0.0, 1.0] + [0.0] * 190, dtype=np.float32)))
    assert len(store._embeddings["p"]) == 2


def test_multi_sample_match_takes_max(store: VoiceprintStore):
    # 同人两个正交样本(如近讲/远场两通道):任一方向命中即认出，不被平均抵消。
    a = np.array([1.0, 0.0] + [0.0] * 190, dtype=np.float32)
    b = np.array([0.0, 1.0] + [0.0] * 190, dtype=np.float32)
    store.enroll(VoiceprintProfile(person_id="p", embedding=a))
    store.enroll(VoiceprintProfile(person_id="p", embedding=b))
    _, score = store.match(b)
    assert score == pytest.approx(1.0, abs=1e-6)


def test_legacy_single_embedding_format_loads(storage, registry: PersonRegistry):
    # 旧格式(增量平均单质心)读入视为一个样本，向后兼容。
    registry.add(PersonRef(person_id="old"))
    emb_storage = storage.sub_storage("old").sub_storage("embeddings")
    emb_storage.put(
        "voice_ecapa.json",
        json.dumps({"embedding": _emb(1.0).tolist(), "sample_count": 6}).encode(),
    )
    r = VoiceprintStore(identity_storage=storage, registry=registry)
    pid, score = r.match(_emb(1.0))
    assert pid == "old"
    assert score == pytest.approx(1.0, abs=1e-5)


def test_load_reads_enabled_only(storage, registry: PersonRegistry):
    registry.add(PersonRef(person_id="on_1"))
    registry.add(PersonRef(person_id="off_1", enabled=False))
    r1 = VoiceprintStore(identity_storage=storage, registry=registry)
    r1.enroll(VoiceprintProfile(person_id="on_1", embedding=_emb(1.0)))
    r1.enroll(VoiceprintProfile(person_id="off_1", embedding=_emb(2.0)))
    r2 = VoiceprintStore(identity_storage=storage, registry=registry)
    assert r2.match(_emb(1.0))[0] == "on_1"
    assert "off_1" not in r2.get_person_ids()


def test_backend_isolation_from_face(storage, registry: PersonRegistry):
    # 声纹落 voice_ecapa.json，与人脸 known_faces.json 不同文件，互不串。
    registry.add(PersonRef(person_id="p"))
    voice = VoiceprintStore(identity_storage=storage, registry=registry)
    voice.enroll(VoiceprintProfile(person_id="p", embedding=_emb(1.0)))
    assert storage.sub_storage("p").sub_storage("embeddings").exists("voice_ecapa.json")
    assert not storage.sub_storage("p").sub_storage("embeddings").exists("known_faces.json")


def test_remove_drops_in_memory_and_file(store: VoiceprintStore, storage):
    store.enroll(VoiceprintProfile(person_id="p", embedding=_emb(1.0)))
    assert store.remove("p") is True
    assert store.match(_emb(1.0)) == (None, 0.0)
    assert not storage.sub_storage("p").sub_storage("embeddings").exists("voice_ecapa.json")


def test_get_embedding(store: VoiceprintStore):
    store.enroll(VoiceprintProfile(person_id="p", embedding=_emb(2.0)))
    emb = store.get_embedding("p")
    assert emb is not None and np.allclose(emb, _emb(2.0))
    assert store.get_embedding("missing") is None
