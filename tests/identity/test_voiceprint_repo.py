"""RecognizerVoiceprintRepository:把 VoiceRecognizer 适配成 VoiceprintRepository。

验证 match 返回 (person_id, name, raw_score) 不 gating、无库返回 (None, None, 0.0)，
name 经注入的 resolver 解析。不加载 torch。
"""

import numpy as np
import pytest

from framework.identity.registry import PersonRef, PersonRegistry
from framework.identity import VoiceRecognizer
from framework.hearing.recognize.attribution.voiceprint_repo import (
    RecognizerVoiceprintRepository,
    VoiceprintProfile,
)


def _emb(seed: float) -> np.ndarray:
    return np.full(192, seed, dtype=np.float32)


@pytest.fixture
def recognizer(storage, registry: PersonRegistry) -> VoiceRecognizer:
    return VoiceRecognizer(identity_storage=storage, registry=registry)


def _repo(recognizer: VoiceRecognizer, names: dict) -> RecognizerVoiceprintRepository:
    return RecognizerVoiceprintRepository(recognizer, lambda pid: names.get(pid))


def test_match_empty_returns_none(recognizer: VoiceRecognizer):
    repo = _repo(recognizer, {})
    assert repo.match(_emb(1.0)) == (None, None, 0.0)


def test_match_returns_pid_name_score(recognizer: VoiceRecognizer):
    recognizer.enroll("chen_a3f8", _emb(1.0))
    repo = _repo(recognizer, {"chen_a3f8": "陈老师"})
    pid, name, score = repo.match(_emb(1.0))
    assert pid == "chen_a3f8"
    assert name == "陈老师"
    assert score == pytest.approx(1.0, abs=1e-5)


def test_match_does_not_gate_low_score(recognizer: VoiceRecognizer):
    # 正交向量 cosine≈0，适配器仍返回最近 pid + 原始分(阈值由 SpeakerIndex 把关)
    recognizer.enroll("p", np.array([1.0, 0.0] + [0.0] * 190, dtype=np.float32))
    repo = _repo(recognizer, {"p": "P"})
    pid, name, score = repo.match(np.array([0.0, 1.0] + [0.0] * 190, dtype=np.float32))
    assert pid == "p"
    assert score == pytest.approx(0.0, abs=1e-6)


def test_match_name_none_when_resolver_returns_none(recognizer: VoiceRecognizer):
    # disabled 的人 resolve_name 返回 None — 适配器照样给 pid，但 name 为 None
    recognizer.enroll("p", _emb(1.0))
    repo = _repo(recognizer, {})
    pid, name, _ = repo.match(_emb(1.0))
    assert pid == "p"
    assert name is None


def test_enroll_and_remove_roundtrip(recognizer: VoiceRecognizer):
    repo = _repo(recognizer, {"p": "P"})
    repo.enroll(VoiceprintProfile(person_id="p", display_name="P", embedding=_emb(1.0)))
    assert repo.match(_emb(1.0))[0] == "p"
    assert repo.remove("p") is True
    assert repo.match(_emb(1.0)) == (None, None, 0.0)


def test_list_profiles(recognizer: VoiceRecognizer):
    recognizer.enroll("p", _emb(1.0))
    repo = _repo(recognizer, {"p": "陈"})
    profiles = repo.list_profiles()
    assert len(profiles) == 1
    assert profiles[0].person_id == "p"
    assert profiles[0].display_name == "陈"
