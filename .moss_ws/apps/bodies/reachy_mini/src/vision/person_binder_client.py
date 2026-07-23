"""PersonBinderClient：从 Cache 读取 face_id → (person_id, name) 映射。

Ghost 侧 PersonBinder 写 Cache，app 侧本模块只读。热路径（每帧 resolve）
全在本地内存，零 RPC。
"""

from __future__ import annotations

import json
import logging
from typing import Dict, Optional, Tuple

from ghoshell_moss.contracts.cache import Cache

_BINDINGS_KEY = "identity/face_bindings"


class PersonBinderClient:
    """app 内只读的 face_id → person 映射缓存。"""

    def __init__(self, cache: Cache, logger: logging.Logger | None = None):
        self._cache = cache
        self._logger = logger or logging.getLogger(__name__)
        self._bindings: Dict[str, Tuple[str, str]] = {}

    async def load_all(self) -> None:
        raw = self._cache.get(_BINDINGS_KEY)
        if raw:
            try:
                data = json.loads(raw)
                self._bindings.clear()
                for face_id, entry in data.items():
                    self._bindings[face_id] = (entry["person_id"], entry["name"])
                self._logger.info("Loaded %d face bindings from cache", len(self._bindings))
            except Exception:
                self._logger.exception("Failed to load face bindings from cache")
        else:
            self._logger.info("No face bindings in cache")

    def refresh(self) -> bool:
        raw = self._cache.get(_BINDINGS_KEY)
        if raw is None:
            if self._bindings:
                self._bindings.clear()
                return True
            return False
        try:
            data = json.loads(raw)
            new_bindings = {
                face_id: (entry["person_id"], entry["name"])
                for face_id, entry in data.items()
            }
            if new_bindings != self._bindings:
                self._bindings = new_bindings
                return True
            return False
        except Exception:
            self._logger.exception("Failed to refresh face bindings")
            return False

    def resolve(self, face_id: str) -> Optional[Tuple[str, str]]:
        return self._bindings.get(face_id)

    def is_known(self, face_id: str) -> bool:
        return face_id in self._bindings

    @property
    def all_bindings(self) -> Dict[str, Tuple[str, str]]:
        return dict(self._bindings)
