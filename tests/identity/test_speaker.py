"""speaker 模块单测。

纯 numpy、快、离线:聚类/识别/服务用向量与 FakeBackend 直接驱动,覆盖
FEATURE.md 的 Acceptance #1-#6 对应的核心逻辑。真实 ECAPA 模型的延迟/区分度
验证由 design/phase0_benchmark/benchmark.py 负责,不在单测里加载大模型。
"""
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from framework.identity.attribution import UtteranceAudio
from framework.identity.attribution import (
    MIN_VOICED_SEC,
    NullEmbeddingBackend,
    NullVoiceprintRepository,
    SpeakerEmbeddingBackend,
    VoiceprintSpeakerAttributor,
    SpeakerIndex,
    VoiceprintProfile,
    trim_to_voiced,
)
from framework.identity.attribution.voiceprint_store import VoiceprintStore
from framework.identity.registry import PersonRef, PersonRegistry

SR = 16000
_RNG = np.random.default_rng(0)

# 四维正交基当作"不同说话人"的方向:同人加小噪声余弦≈1,异人正交余弦≈0。
SPK_A = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
SPK_B = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)


def _make_store(storage, registry: PersonRegistry, person_id: str, name: str) -> VoiceprintStore:
    """创建一个已登记一人的 VoiceprintStore。"""
    store = VoiceprintStore(identity_storage=storage, registry=registry)
    store.enroll(VoiceprintProfile(person_id=person_id, embedding=SPK_A.copy()))
    registry.add(PersonRef(person_id=person_id))
    return store


def jitter(vec: NDArray[np.float32], eps: float = 0.01) -> NDArray[np.float32]:
    return (vec + _RNG.normal(0, eps, size=vec.shape)).astype(np.float32)


# =====================================================================
# trim_to_voiced —— 静音/能量门(Acceptance #5 基础)
# =====================================================================
class TestTrimToVoiced:
    def test_pure_silence_yields_nothing(self):
        span, sec = trim_to_voiced(np.zeros(SR, dtype=np.float32), SR)
        assert span.size == 0
        assert sec == 0.0

    def test_empty_input(self):
        span, sec = trim_to_voiced(np.zeros(0, dtype=np.float32), SR)
        assert span.size == 0
        assert sec == 0.0

    def test_trims_leading_trailing_silence(self):
        # 0.5s 静音 + 1.0s 有声 + 0.5s 静音
        sig = np.zeros(2 * SR, dtype=np.float32)
        sig[SR // 2 : SR // 2 + SR] = 0.5
        span, sec = trim_to_voiced(sig, SR)
        assert 0.9 < sec < 1.15  # 约 1s 有声
        assert span.size < sig.size


# =====================================================================
# SpeakerIndex —— 聚类(#1 #2)+ 识别(#3 #4)+ 合并
# =====================================================================
class TestSpeakerIndexClustering:
    def test_same_speaker_same_cluster(self):
        idx = SpeakerIndex("s1", NullVoiceprintRepository())
        a1 = idx.match(jitter(SPK_A))
        a2 = idx.match(jitter(SPK_A))
        a3 = idx.match(jitter(SPK_A))
        assert a1.speaker_id == a2.speaker_id == a3.speaker_id
        assert a1.speaker_id.startswith("cluster:s1:")
        assert not a1.is_known

    def test_two_speakers_stay_separate(self):
        idx = SpeakerIndex("s1", NullVoiceprintRepository())
        a = idx.match(jitter(SPK_A))
        b = idx.match(jitter(SPK_B))
        a2 = idx.match(jitter(SPK_A))
        b2 = idx.match(jitter(SPK_B))
        assert a.speaker_id == a2.speaker_id
        assert b.speaker_id == b2.speaker_id
        assert a.speaker_id != b.speaker_id


class TestSpeakerIndexIdentification:
    def test_enrolled_speaker_gets_person_identity(self, storage, registry):
        store = _make_store(storage, registry, "alice", "Alice")
        idx = SpeakerIndex("s1", store, name_resolver=lambda pid: "Alice" if pid == "alice" else None)
        r = idx.match(jitter(SPK_A, 0.001))
        assert r.is_known
        assert r.speaker_id == "person:alice"
        assert r.speaker_name == "Alice"
        assert r.score > 0.4

    def test_unenrolled_speaker_stays_anonymous(self, storage, registry):
        store = _make_store(storage, registry, "alice", "Alice")
        idx = SpeakerIndex("s1", store, name_resolver=lambda pid: "Alice" if pid == "alice" else None)
        r = idx.match(jitter(SPK_B))  # B 未登记
        assert not r.is_known
        assert r.speaker_name == ""
        assert r.speaker_id.startswith("cluster:s1:")


def _mix(target_cos: float) -> NDArray[np.float32]:
    """与 SPK_A 余弦恰为 target_cos 的单位向量(B 方向补正交分量)。"""
    vec = target_cos * SPK_A + np.sqrt(1 - target_cos**2) * SPK_B
    return vec.astype(np.float32)


class TestClusterInheritance:
    """cluster 身份继承: 高分句(≥promote)绑定 cluster, 后续低分句继承。"""

    _name_fn = lambda self, pid: "Alice" if pid == "alice" else None

    def _store(self, storage, registry) -> VoiceprintStore:
        return _make_store(storage, registry, "alice", "Alice")

    def test_low_score_inherits_after_promote(self, storage, registry):
        idx = SpeakerIndex("s1", self._store(storage, registry), name_resolver=self._name_fn)
        hi = idx.match(_mix(0.9))  # ≥0.50 → 验证命中并绑定 cluster
        assert hi.is_known and hi.speaker_id == "person:alice"
        # 0.35 < verify 0.40, 但与首句同 cluster(互相余弦 ~0.72) → 继承
        lo = idx.match(_mix(0.35))
        assert lo.is_known
        assert lo.speaker_id == "person:alice"
        assert lo.speaker_name == "Alice"

    def test_mid_score_does_not_promote(self, storage, registry):
        idx = SpeakerIndex("s1", self._store(storage, registry), name_resolver=self._name_fn)
        mid = idx.match(_mix(0.45))  # 过 verify 但 < promote 0.50 → 不绑定
        assert mid.is_known
        lo = idx.match(_mix(0.30))  # 同 cluster 低分句 → 无绑定可继承, 保持匿名
        assert not lo.is_known
        assert lo.speaker_id.startswith("cluster:s1:")

    def test_unbound_cluster_unaffected(self, storage, registry):
        idx = SpeakerIndex("s1", self._store(storage, registry), name_resolver=self._name_fn)
        r = idx.match(jitter(SPK_B))  # 未登记者, 无任何绑定
        assert not r.is_known

    def test_merge_propagates_binding(self, storage, registry):
        idx = SpeakerIndex("s1", self._store(storage, registry), name_resolver=self._name_fn)
        bound = idx.match(_mix(0.9))
        assert bound.is_known
        bound_cluster = list(idx._clusters)[0]
        other = idx.add_cluster(SPK_B.copy())
        idx.merge_clusters(other, bound_cluster)  # 绑定随 drop 并入 keep
        lo = idx.match(jitter(SPK_B))  # 落进合并后 cluster 的低分句
        assert lo.is_known
        assert lo.speaker_id == "person:alice"


class TestSpeakerIndexMerge:
    def test_merge_collapses_two_clusters(self):
        idx = SpeakerIndex("s1")
        c0 = idx.add_cluster(SPK_A.copy())
        c1 = idx.add_cluster(SPK_B.copy())
        assert c0 != c1
        idx.merge_clusters(c0, c1)
        # c1 已并入 c0:再喂 B 应落回 c0,不再生成 c1。
        assert idx.match(jitter(SPK_B)).speaker_id == c0

    def test_merge_unknown_id_is_noop(self):
        idx = SpeakerIndex("s1")
        c0 = idx.add_cluster(SPK_A.copy())
        idx.merge_clusters(c0, "cluster:s1:99")  # 不存在
        assert idx.match(jitter(SPK_A)).speaker_id == c0


# =====================================================================
# VoiceprintSpeakerAttributor —— 端到端薄聚合 + unknown 门(#5)
# =====================================================================
class FakeBackend(SpeakerEmbeddingBackend):
    """把 utterance 首样本值映射到一个固定方向当"说话人"。过短返回 None。"""

    @property
    def dim(self) -> int:
        return 4

    def embed(self, utterance: UtteranceAudio) -> Optional[NDArray[np.float32]]:
        if utterance.duration < MIN_VOICED_SEC:
            return None
        tag = int(round(float(utterance.pcm[0]) * 10)) % 4
        return np.eye(4, dtype=np.float32)[tag]


def _utt(tag: int, dur: float = 1.0) -> UtteranceAudio:
    pcm = np.full(int(dur * SR), tag / 10.0, dtype=np.float32)
    return UtteranceAudio(pcm, SR)


class TestService:
    def test_null_backend_is_unknown(self):
        svc = VoiceprintSpeakerAttributor(NullEmbeddingBackend())
        attr = svc.attribute(_utt(0))
        assert attr.is_unknown
        assert attr.speaker_id == "unknown"

    def test_short_utterance_is_unknown(self):
        svc = VoiceprintSpeakerAttributor(FakeBackend(), session_id="s1")
        attr = svc.attribute(_utt(0, dur=0.1))  # < MIN_VOICED_SEC
        assert attr.is_unknown

    def test_end_to_end_clustering(self):
        svc = VoiceprintSpeakerAttributor(FakeBackend(), session_id="s1")
        a1 = svc.attribute(_utt(0))
        a2 = svc.attribute(_utt(0))
        b = svc.attribute(_utt(1))
        assert a1.speaker_id == a2.speaker_id
        assert b.speaker_id != a1.speaker_id
        assert a1.speaker_id.startswith("cluster:s1:")

    def test_reset_session_changes_id(self):
        svc = VoiceprintSpeakerAttributor(FakeBackend(), session_id="s1")
        assert svc.session_id == "s1"
        svc.reset_session("s2")
        assert svc.session_id == "s2"
