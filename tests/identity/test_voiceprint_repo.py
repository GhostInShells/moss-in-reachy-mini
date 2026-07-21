"""VoiceprintStore: 按 person_id 存取 embedding + 比对。

验证 match 返回 (person_id, score) 不 gating、空库返回 (None, 0.0)。
不加载 torch。
"""

import numpy as np
import pytest

from framework.identity.attribution.voiceprint_repo import VoiceprintProfile
from framework.identity.attribution.voiceprint_store import VoiceprintStore
from framework.identity.registry import PersonRef, PersonRegistry


def _emb(seed: float) -> np.ndarray:
    return np.full(192, seed, dtype=np.float32)


@pytest.fixture
def store(storage, registry: PersonRegistry) -> VoiceprintStore:
    return VoiceprintStore(identity_storage=storage, registry=registry)


def test_match_empty_returns_none(store: VoiceprintStore):
    pid, score = store.match(_emb(1.0))
    assert pid is None
    assert score == 0.0


def test_match_returns_pid_and_score(store: VoiceprintStore):
    store.enroll(VoiceprintProfile(person_id="chen_a3f8", embedding=_emb(1.0)))
    pid, score = store.match(_emb(1.0))
    assert pid == "chen_a3f8"
    assert score == pytest.approx(1.0, abs=1e-5)


def test_match_does_not_gate_low_score(store: VoiceprintStore):
    store.enroll(VoiceprintProfile(
        person_id="p",
        embedding=np.array([1.0, 0.0] + [0.0] * 190, dtype=np.float32),
    ))
    pid, score = store.match(np.array([0.0, 1.0] + [0.0] * 190, dtype=np.float32))
    assert pid == "p"
    assert score == pytest.approx(0.0, abs=1e-6)


def test_enroll_and_remove_roundtrip(store: VoiceprintStore):
    store.enroll(VoiceprintProfile(person_id="p", embedding=_emb(1.0)))
    assert store.match(_emb(1.0))[0] == "p"
    assert store.remove("p") is True
    assert store.match(_emb(1.0)) == (None, 0.0)


def test_list_profiles(store: VoiceprintStore):
    store.enroll(VoiceprintProfile(person_id="p", embedding=_emb(1.0)))
    profiles = store.list_profiles()
    assert len(profiles) == 1
    assert profiles[0].person_id == "p"


def test_match_score_multi_sample_takes_max(store: VoiceprintStore):
    # 两样本在不同方向: 测试向量靠近第二个, 得分应高
    store.enroll(VoiceprintProfile(
        person_id="p",
        embedding=np.array([1.0, 0.0] + [0.0] * 190, dtype=np.float32),
    ))
    store.enroll(VoiceprintProfile(
        person_id="p",
        embedding=np.array([0.0, 1.0] + [0.0] * 190, dtype=np.float32),
    ))
    _, score = store.match(np.array([0.0, 1.0] + [0.0] * 190, dtype=np.float32))
    assert score == pytest.approx(1.0, abs=1e-5)
