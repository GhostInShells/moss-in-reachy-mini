"""面孔画廊：多采样 embedding 池 + 质量门控匹配 + LRU 池，零 identity 依赖。

bound: 已知脸（已绑定到 person），持久化到 known_faces.json
strangers: LRU 池（max 64），陌生人自动入池不落盘

每个 face_id 保留最近 K 个 embedding（默认 5），匹配时取最高余弦相似度，
防止单帧 embedding 抖动导致同一人被分配多个 face_id。
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from numpy.typing import NDArray

from base import FaceMatcher


class AnonymousFaceMatcher(FaceMatcher):
    """把 embedding 映射到匿名 face_id。不认识 identity 概念，只管"这张脸长什么样"。

    bound 和 strangers 共用同一个 embedding 空间做余弦匹配，匹配优先 bound。
    每个 face_id 保留最近 max_samples_per_face 个 embedding，匹配时取 max score。
    """

    def __init__(
        self,
        storage_dir: str,
        *,
        logger: logging.Logger,
        backend_filename: str = "known_faces.json",
        max_strangers: int = 64,
        max_samples_per_face: int = 5,
        recognition_threshold: float = 0.45,
        min_face_frac: float = 0.0,
        debounce_s: float = 5.0,
    ):
        self._logger = logger
        self._dir = Path(storage_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._threshold = recognition_threshold
        self._max_strangers = max_strangers
        self._max_samples = max_samples_per_face
        self._min_face_frac = min_face_frac
        self._debounce_s = debounce_s

        self._lock = threading.RLock()
        # face_id -> list of embeddings (最近 K 个)
        self._bound: Dict[str, List[NDArray[np.float32]]] = {}
        self._strangers: OrderedDict[str, List[NDArray[np.float32]]] = OrderedDict()

        self._dirty = False
        self._last_write = 0.0

        self._filename = backend_filename
        self._load()

    # -- public API --

    def match(
        self,
        embedding: NDArray[np.float32],
        *,
        face_w: float = 0,
        frame_w: float = 0,
    ) -> str:
        """返回 face_id。先查 bound 再查 strangers，都不匹配则分配新 id 入 strangers。

        face_w / frame_w 用于质量门控：低质量 embedding 只匹配不写入池子，
        防止污染。不传则跳过门控（向后兼容）。
        """
        quality_ok = self._quality_ok(face_w, frame_w)
        with self._lock:
            # 1. bound（已知脸优先）
            fid = self._best_match(embedding, self._bound)
            if fid is not None:
                if quality_ok:
                    self._add_to_pool(self._bound, fid, embedding)
                return fid

            # 2. strangers（仍在 LRU 池中的陌生人）
            fid = self._best_match(embedding, self._strangers)
            if fid is not None:
                if quality_ok:
                    self._add_to_pool(self._strangers, fid, embedding)
                return fid

            # 3. 新人（首帧总是存 embedding 作为锚点）
            return self._alloc_stranger(embedding)

    def bind(self, face_id: str) -> None:
        """把 face_id 从 strangers 移到 bound（Ghost 侧 bind_face 触发）。"""
        with self._lock:
            embs = self._strangers.pop(face_id, None)
            if embs is None:
                return
            self._bound[face_id] = embs
            self._mark_dirty()

    def unbind(self, face_id: str) -> None:
        """从 bound 中移除（Ghost 侧 unbind_face 触发）。"""
        with self._lock:
            if self._bound.pop(face_id, None) is not None:
                self._mark_dirty()

    @property
    def known_face_ids(self) -> list[str]:
        with self._lock:
            return list(self._bound.keys())

    def flush(self) -> None:
        """强制写盘（关闭前调用）。"""
        self._persist(force=True)

    # -- internal --

    def _quality_ok(self, face_w: float, frame_w: float) -> bool:
        if self._min_face_frac <= 0:
            return True
        return face_w > 0 and frame_w > 0 and (face_w / frame_w) >= self._min_face_frac

    def _alloc_stranger(self, embedding: NDArray[np.float32]) -> str:
        """调用方必须持有 _lock。"""
        fid = f"face_{uuid.uuid4().hex[:8]}"
        self._strangers[fid] = [np.asarray(embedding, dtype=np.float32)]
        while len(self._strangers) > self._max_strangers:
            self._strangers.popitem(last=False)
        return fid

    def _add_to_pool(
        self,
        pool: Dict[str, List[NDArray[np.float32]]],
        fid: str,
        embedding: NDArray[np.float32],
    ) -> None:
        emb = np.asarray(embedding, dtype=np.float32)
        embs = pool.get(fid, [])
        embs.append(emb)
        if len(embs) > self._max_samples:
            embs = embs[-self._max_samples:]
        pool[fid] = embs

    def _best_match(
        self,
        embedding: NDArray[np.float32],
        pool: Dict[str, List[NDArray[np.float32]]],
    ) -> Optional[str]:
        if not pool:
            return None
        best_fid: Optional[str] = None
        best_score = 0.0
        for fid, embs in pool.items():
            if not embs:
                continue
            # 取该 face_id 所有 embedding 的最高相似度
            scores = [_cosine_similarity(embedding, e) for e in embs]
            score = max(scores)
            if score > best_score and score >= self._threshold:
                best_score = score
                best_fid = fid
        return best_fid

    def _mark_dirty(self) -> None:
        self._dirty = True
        self._persist(force=False)

    def _persist(self, force: bool) -> None:
        """debounce 写盘：只写 bound，不写 strangers。v2 格式（list of lists）。"""
        now = time.monotonic()
        if not force and (not self._dirty or now - self._last_write < self._debounce_s):
            return
        with self._lock:
            data = {
                "version": 2,
                "entries": {
                    fid: [emb.tolist() for emb in embs]
                    for fid, embs in self._bound.items()
                },
            }
        try:
            self._dir.joinpath(self._filename).write_text(
                json.dumps(data, indent=2)
            )
            self._dirty = False
            self._last_write = time.monotonic()
            self._logger.debug("Persisted %d bound faces", len(data["entries"]))
        except Exception:
            self._logger.exception("Failed to persist known_faces.json")

    def _load(self) -> None:
        path = self._dir.joinpath(self._filename)
        if not path.exists():
            self._logger.info("No known_faces.json found, starting fresh")
            return
        try:
            data = json.loads(path.read_text())
            version = data.get("version", 1)
            entries = data.get("entries", {})
            with self._lock:
                for fid, raw in entries.items():
                    if version >= 2:
                        # v2: list of lists
                        self._bound[fid] = [
                            np.array(el, dtype=np.float32) for el in raw
                        ]
                    else:
                        # v1: single flat list → wrap
                        self._bound[fid] = [np.array(raw, dtype=np.float32)]
            self._logger.info("Loaded %d bound faces (v%d) from %s",
                              len(self._bound), version, path)
        except Exception:
            self._logger.exception("Failed to load known_faces.json")


def _cosine_similarity(a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a < 1e-8 or norm_b < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))
