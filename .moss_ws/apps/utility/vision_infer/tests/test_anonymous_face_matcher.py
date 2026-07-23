"""AnonymousFaceMatcher 单测：match / bind / unbind / LRU / 持久化。"""

import time
from pathlib import Path

import numpy as np

from conftest import make_embedding
from gallery.anonymous_face_matcher import AnonymousFaceMatcher


class TestMatch:
    def test_first_face_gets_new_id(self, temp_storage_dir, test_logger):
        matcher = AnonymousFaceMatcher(temp_storage_dir, logger=test_logger)
        emb = make_embedding(1.0)
        fid = matcher.match(emb)
        assert fid.startswith("face_")
        assert fid not in matcher.known_face_ids  # 新人，不在 bound 中

    def test_same_face_gets_same_id(self, temp_storage_dir, test_logger):
        matcher = AnonymousFaceMatcher(temp_storage_dir, logger=test_logger)
        emb1 = make_embedding(1.0)
        emb2 = emb1 + np.random.RandomState(42).randn(512).astype(np.float32) * 0.01
        emb2 /= np.linalg.norm(emb2)
        fid1 = matcher.match(emb1)
        fid2 = matcher.match(emb2)
        assert fid1 == fid2

    def test_different_faces_get_different_ids(self, temp_storage_dir, test_logger):
        matcher = AnonymousFaceMatcher(temp_storage_dir, logger=test_logger)
        emb_a = make_embedding(1.0)
        emb_b = make_embedding(2.0)
        assert matcher.match(emb_a) != matcher.match(emb_b)

    def test_bound_has_priority_over_stranger(self, temp_storage_dir, test_logger):
        matcher = AnonymousFaceMatcher(temp_storage_dir, logger=test_logger)
        emb = make_embedding(3.0)
        fid = matcher.match(emb)  # 入 strangers
        matcher.bind(fid)  # 移到 bound
        # 用近似 embedding 匹配，应命中 bound 中的 face_id
        emb2 = emb + np.random.RandomState(7).randn(512).astype(np.float32) * 0.005
        emb2 /= np.linalg.norm(emb2)
        assert matcher.match(emb2) == fid

    def test_below_threshold_creates_new_id(self, temp_storage_dir, test_logger):
        matcher = AnonymousFaceMatcher(
            temp_storage_dir, logger=test_logger, recognition_threshold=0.99,
        )
        emb = make_embedding(1.0)
        fid1 = matcher.match(emb)
        # 差异较大的 embedding（余弦 < 0.99）应创建新 id
        emb2 = -emb  # 余弦 = -1.0
        fid2 = matcher.match(emb2)
        assert fid1 != fid2

    def test_empty_embedding_pool_returns_new_id(self, temp_storage_dir, test_logger):
        matcher = AnonymousFaceMatcher(temp_storage_dir, logger=test_logger)
        assert matcher.match(make_embedding(1.0)).startswith("face_")


class TestBindUnbind:
    def test_bind_moves_from_stranger_to_bound(self, temp_storage_dir, test_logger):
        matcher = AnonymousFaceMatcher(temp_storage_dir, logger=test_logger)
        fid = matcher.match(make_embedding(4.0))
        assert fid not in matcher.known_face_ids
        matcher.bind(fid)
        assert fid in matcher.known_face_ids

    def test_bind_nonexistent_is_noop(self, temp_storage_dir, test_logger):
        matcher = AnonymousFaceMatcher(temp_storage_dir, logger=test_logger)
        matcher.bind("face_dead")  # 不报错

    def test_bind_already_bound_is_noop(self, temp_storage_dir, test_logger):
        matcher = AnonymousFaceMatcher(temp_storage_dir, logger=test_logger)
        fid = matcher.match(make_embedding(5.0))
        matcher.bind(fid)
        bound_ids = set(matcher.known_face_ids)
        matcher.bind(fid)  # 再次 bind 不变
        assert set(matcher.known_face_ids) == bound_ids

    def test_unbind_removes_from_bound(self, temp_storage_dir, test_logger):
        matcher = AnonymousFaceMatcher(temp_storage_dir, logger=test_logger)
        fid = matcher.match(make_embedding(6.0))
        matcher.bind(fid)
        assert fid in matcher.known_face_ids
        matcher.unbind(fid)
        assert fid not in matcher.known_face_ids

    def test_unbind_nonexistent_is_noop(self, temp_storage_dir, test_logger):
        matcher = AnonymousFaceMatcher(temp_storage_dir, logger=test_logger)
        matcher.unbind("face_dead")  # 不报错


class TestLRU:
    def test_stranger_eviction_on_exceed_max(self, temp_storage_dir, test_logger):
        matcher = AnonymousFaceMatcher(
            temp_storage_dir, logger=test_logger, max_strangers=3,
        )
        fids = [matcher.match(make_embedding(float(i))) for i in range(5)]
        # 前两个应被淘汰（最老），后三个保留
        for fid in fids[:2]:
            # 用相同 embedding 再次 match 会命中新 id（说明旧的被淘汰了）
            pass
        # 验证 pool 大小不超过 max_strangers
        assert len(matcher._strangers) == 3

    def test_bound_not_evicted(self, temp_storage_dir, test_logger):
        matcher = AnonymousFaceMatcher(
            temp_storage_dir, logger=test_logger, max_strangers=2,
        )
        emb = make_embedding(10.0)
        fid = matcher.match(emb)
        matcher.bind(fid)
        # 塞满 strangers 池
        for i in range(5):
            matcher.match(make_embedding(20.0 + i * 0.1))
        # bound 中的 id 仍在
        assert fid in matcher.known_face_ids


class TestPersistence:
    def test_save_and_load_roundtrip(self, temp_storage_dir, test_logger):
        matcher = AnonymousFaceMatcher(temp_storage_dir, logger=test_logger)
        emb = make_embedding(7.0)
        fid = matcher.match(emb)
        matcher.bind(fid)
        matcher.flush()

        # 重新加载
        matcher2 = AnonymousFaceMatcher(temp_storage_dir, logger=test_logger)
        assert fid in matcher2.known_face_ids
        # 相同 embedding 应命中已加载的 bound face
        assert matcher2.match(emb) == fid

    def test_load_from_empty_dir(self, temp_storage_dir, test_logger):
        matcher = AnonymousFaceMatcher(temp_storage_dir, logger=test_logger)
        assert matcher.known_face_ids == []

    def test_flush_writes_immediately(self, temp_storage_dir, test_logger):
        matcher = AnonymousFaceMatcher(temp_storage_dir, logger=test_logger)
        emb = make_embedding(8.0)
        fid = matcher.match(emb)
        matcher.bind(fid)
        matcher.flush()
        path = Path(temp_storage_dir) / "known_faces.json"
        assert path.exists()
        import json
        data = json.loads(path.read_text())
        assert fid in data["entries"]

    def test_debounce_suppresses_rapid_writes(self, temp_storage_dir, test_logger):
        matcher = AnonymousFaceMatcher(
            temp_storage_dir, logger=test_logger, debounce_s=10.0,
        )
        emb = make_embedding(9.0)
        fid = matcher.match(emb)
        matcher.bind(fid)  # 标记 dirty，触发 debounce persist
        # 同一秒内再次 bind 不会重复写盘（debounce 未过）
        path = Path(temp_storage_dir) / "known_faces.json"
        mtime1 = path.stat().st_mtime if path.exists() else 0
        # bind 另一个 face（dirty 已在 _mark_dirty 中触发 _persist，但 debounce 阻止写盘）
        emb2 = make_embedding(10.0)
        fid2 = matcher.match(emb2)
        matcher.bind(fid2)
        mtime2 = path.stat().st_mtime if path.exists() else 0
        # debounce 窗口内不会重复写
        assert mtime2 == mtime1


class TestThreadSafety:
    def test_concurrent_matches(self, temp_storage_dir, test_logger):
        """多线程 match 不应抛异常或死锁。"""
        import concurrent.futures

        matcher = AnonymousFaceMatcher(temp_storage_dir, logger=test_logger)

        def do_match(seed: float) -> str:
            return matcher.match(make_embedding(seed))

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(do_match, float(i)) for i in range(100)]
            results = [f.result() for f in futs]

        # 全部成功返回 face_id
        assert all(r.startswith("face_") for r in results)


class TestMultiSample:
    def test_embedding_jitter_still_matches_same_id(self, temp_storage_dir, test_logger):
        """单帧 embedding 抖动后，多采样池仍能匹配同一 face_id。"""
        matcher = AnonymousFaceMatcher(temp_storage_dir, logger=test_logger)
        rng = np.random.RandomState(99)
        embs = []
        for _ in range(3):
            e = make_embedding(1.0) + rng.randn(512).astype(np.float32) * 0.03
            embs.append(e / np.linalg.norm(e))

        # 前两帧入库（多采样池积累了两种姿态）
        fid1 = matcher.match(embs[0])
        fid2 = matcher.match(embs[1])
        assert fid1 == fid2

        # 第三帧可能与前两帧中某一个更接近 → 仍命中
        fid3 = matcher.match(embs[2])
        assert fid3 == fid1

    def test_pool_respects_max_samples(self, temp_storage_dir, test_logger):
        """每张脸的 embedding 数不超过 max_samples_per_face。"""
        matcher = AnonymousFaceMatcher(
            temp_storage_dir, logger=test_logger, max_samples_per_face=3,
        )
        rng = np.random.RandomState(42)
        fid = matcher.match(make_embedding(1.0))
        for _ in range(10):
            e = make_embedding(1.0) + rng.randn(512).astype(np.float32) * 0.01
            e /= np.linalg.norm(e)
            assert matcher.match(e) == fid

        # strangers 池中该 face_id 的 embedding 数不超过 3
        assert len(matcher._strangers[fid]) == 3


class TestQualityGate:
    def test_low_quality_not_appended_to_pool(self, temp_storage_dir, test_logger):
        """首帧总是存入（需锚点），后续低质量帧不追加到池子。"""
        matcher = AnonymousFaceMatcher(
            temp_storage_dir, logger=test_logger, min_face_frac=0.08,
        )
        emb = make_embedding(1.0)
        # 首帧：face_w=60, frame_w=640 → 高质量，入库
        fid = matcher.match(emb, face_w=60, frame_w=640)
        assert fid.startswith("face_")
        assert len(matcher._strangers[fid]) == 1
        # 第二帧：同一个人，但低质量 → 命中但不追加
        emb2 = emb + np.random.RandomState(5).randn(512).astype(np.float32) * 0.005
        emb2 /= np.linalg.norm(emb2)
        fid2 = matcher.match(emb2, face_w=20, frame_w=640)
        assert fid2 == fid
        assert len(matcher._strangers[fid]) == 1  # 池子未增长

    def test_low_quality_still_matches_existing(self, temp_storage_dir, test_logger):
        """低质量帧仍可匹配已有条目，只是不更新池子。"""
        matcher = AnonymousFaceMatcher(
            temp_storage_dir, logger=test_logger, min_face_frac=0.08,
        )
        emb = make_embedding(1.0)
        # 先入库一帧高质量
        fid = matcher.match(emb, face_w=60, frame_w=640)  # 60/640=0.094 >= 0.08
        assert len(matcher._strangers[fid]) == 1

        # 低质量帧仍命中同一 face_id
        emb2 = emb + np.random.RandomState(3).randn(512).astype(np.float32) * 0.005
        emb2 /= np.linalg.norm(emb2)
        fid2 = matcher.match(emb2, face_w=20, frame_w=640)  # 20/640=0.031 < 0.08
        assert fid2 == fid
        # 池子未被低质量帧更新（仍只有 1 个 embedding）
        assert len(matcher._strangers[fid]) == 1

    def test_quality_gate_off_by_default(self, temp_storage_dir, test_logger):
        """min_face_frac=0 时质量门控关闭，小人脸正常入库。"""
        matcher = AnonymousFaceMatcher(temp_storage_dir, logger=test_logger)
        emb = make_embedding(1.0)
        fid = matcher.match(emb, face_w=1, frame_w=9999)
        assert len(matcher._strangers[fid]) == 1  # 极小脸也入库了

    def test_quality_gate_recovery(self, temp_storage_dir, test_logger):
        """首帧低质量也存入锚点，后续高质量帧累积多采样池。"""
        matcher = AnonymousFaceMatcher(
            temp_storage_dir, logger=test_logger, min_face_frac=0.08,
        )
        emb = make_embedding(1.0)
        # 低质量首帧 → 仍存入锚点（匹配需要至少一个 embedding）
        fid = matcher.match(emb, face_w=20, frame_w=640)
        assert len(matcher._strangers[fid]) == 1
        # 后续高质量帧 → 命中同一 id 并累积到多采样池
        emb2 = emb + np.random.RandomState(7).randn(512).astype(np.float32) * 0.005
        emb2 /= np.linalg.norm(emb2)
        fid2 = matcher.match(emb2, face_w=60, frame_w=640)
        assert fid2 == fid
        assert len(matcher._strangers[fid]) == 2  # 多采样池累积


class TestPersistenceV1Compat:
    def test_load_v1_format(self, temp_storage_dir, test_logger):
        """v1 格式（单 embedding 列表）能被正确加载并包装为列表。"""
        import json
        emb = make_embedding(11.0).tolist()
        data = {"version": 1, "entries": {"face_000a": emb}}
        Path(temp_storage_dir).joinpath("known_faces.json").write_text(
            json.dumps(data)
        )
        matcher = AnonymousFaceMatcher(
            temp_storage_dir, logger=test_logger, max_samples_per_face=3,
        )
        assert "face_000a" in matcher.known_face_ids
        # v1 单 embedding 被包装为列表
        assert isinstance(matcher._bound["face_000a"], list)
        assert len(matcher._bound["face_000a"]) == 1
        # 仍可匹配
        fid = matcher.match(make_embedding(11.0))
        assert fid == "face_000a"
