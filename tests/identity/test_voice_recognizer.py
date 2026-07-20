"""VoiceRecognizer(framework.speaker)按 person_id 存取 + 经 registry 加载的行为。

镜像 test_face_recognizer，用 identity 单测的内存 Storage,不加载 ECAPA/torch——
只验 enroll/match/match_score/load 不变量。声纹维度 192(人脸 512)。
"""

import numpy as np
import pytest

from framework.identity.registry import PersonRef, PersonRegistry
from framework.identity.voice_recognizer import VoiceRecognizer


@pytest.fixture
def recognizer(storage, registry: PersonRegistry) -> VoiceRecognizer:
    return VoiceRecognizer(identity_storage=storage, registry=registry)


def _emb(seed: float) -> np.ndarray:
    return np.full(192, seed, dtype=np.float32)


def test_enroll_then_match(recognizer: VoiceRecognizer):
    recognizer.enroll("chen_a3f8", _emb(1.0))
    assert recognizer.match(_emb(1.0)) == "chen_a3f8"


def test_match_below_threshold_returns_none(recognizer: VoiceRecognizer):
    recognizer.enroll("chen_a3f8", np.array([1.0, 0.0] + [0.0] * 190, dtype=np.float32))
    # 正交向量 cosine=0 < 0.40 阈值
    assert recognizer.match(np.array([0.0, 1.0] + [0.0] * 190, dtype=np.float32)) is None


def test_match_score_does_not_gate(recognizer: VoiceRecognizer):
    # match_score 返回最近的 pid + 原始余弦，即便低于阈值也返回(交给 SpeakerIndex 把关)
    recognizer.enroll("p", np.array([1.0, 0.0] + [0.0] * 190, dtype=np.float32))
    pid, score = recognizer.match_score(np.array([0.0, 1.0] + [0.0] * 190, dtype=np.float32))
    assert pid == "p"
    assert score == pytest.approx(0.0, abs=1e-6)


def test_match_score_empty(recognizer: VoiceRecognizer):
    assert recognizer.match_score(_emb(1.0)) == (None, 0.0)


def test_enroll_accumulates_samples(recognizer: VoiceRecognizer):
    recognizer.enroll("p", _emb(1.0))
    recognizer.enroll("p", _emb(3.0))
    assert recognizer.match(_emb(2.0)) == "p"
    assert recognizer.get_person_ids() == ["p"]


def test_multi_sample_match_takes_max(recognizer: VoiceRecognizer):
    # 同人两个正交样本(如近讲/远场两通道):任一方向命中即认出，不被平均抵消。
    a = np.array([1.0, 0.0] + [0.0] * 190, dtype=np.float32)
    b = np.array([0.0, 1.0] + [0.0] * 190, dtype=np.float32)
    recognizer.enroll("p", a)
    recognizer.enroll("p", b)
    assert recognizer.match(a) == "p"
    assert recognizer.match(b) == "p"
    _, score = recognizer.match_score(b)
    assert score == pytest.approx(1.0, abs=1e-6)


def test_legacy_single_embedding_format_loads(storage, registry: PersonRegistry):
    # 旧格式(增量平均单质心)读入视为一个样本，向后兼容。
    import json

    registry.add(PersonRef(person_id="old"))
    emb_storage = storage.sub_storage("old").sub_storage("embeddings")
    emb_storage.put(
        "voice_ecapa.json",
        json.dumps({"embedding": _emb(1.0).tolist(), "sample_count": 6}).encode(),
    )
    r = VoiceRecognizer(identity_storage=storage, registry=registry)
    assert r.match(_emb(1.0)) == "old"
    # 再 enroll 落盘转为新格式
    r.enroll("old", np.array([1.0, 0.0] + [0.0] * 190, dtype=np.float32))
    data = json.loads(emb_storage.get("voice_ecapa.json"))
    assert "embeddings" in data and data["sample_count"] == 2


def test_load_reads_enabled_only(storage, registry: PersonRegistry):
    registry.add(PersonRef(person_id="on_1"))
    registry.add(PersonRef(person_id="off_1", enabled=False))
    r1 = VoiceRecognizer(identity_storage=storage, registry=registry)
    r1.enroll("on_1", _emb(1.0))
    r1.enroll("off_1", _emb(2.0))
    r2 = VoiceRecognizer(identity_storage=storage, registry=registry)
    assert r2.match(_emb(1.0)) == "on_1"
    assert "off_1" not in r2.get_person_ids()


def test_backend_isolation_from_face(storage, registry: PersonRegistry):
    # 声纹落 voice_ecapa.json，与人脸 known_faces.json 不同文件，互不串。
    registry.add(PersonRef(person_id="p"))
    voice = VoiceRecognizer(identity_storage=storage, registry=registry)
    voice.enroll("p", _emb(1.0))
    assert storage.sub_storage("p").sub_storage("embeddings").exists("voice_ecapa.json")
    assert not storage.sub_storage("p").sub_storage("embeddings").exists("known_faces.json")


def test_remove_drops_in_memory_and_file(recognizer: VoiceRecognizer, storage):
    recognizer.enroll("p", _emb(1.0))
    assert recognizer.remove("p") is True
    assert recognizer.match(_emb(1.0)) is None
    assert not storage.sub_storage("p").sub_storage("embeddings").exists("voice_ecapa.json")


def test_get_embedding(recognizer: VoiceRecognizer):
    recognizer.enroll("p", _emb(2.0))
    emb = recognizer.get_embedding("p")
    assert emb is not None and np.allclose(emb, _emb(2.0))
    assert recognizer.get_embedding("missing") is None
