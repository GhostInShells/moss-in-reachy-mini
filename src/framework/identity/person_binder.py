"""PersonBinder：Ghost 侧 face_id → person 绑定管理。

绑定数据存在 person profile 的 face_id 字段里，不单独维护 bindings.jsonl。
写 profile + Cache 做跨进程同步。App 侧 PersonBinderClient 只读 Cache。
"""

from __future__ import annotations

import json
import logging
import threading
from typing import Dict, Optional

from ghoshell_container import IoCContainer, Provider
from ghoshell_moss.contracts import Cache, Workspace
from ghoshell_moss.core.blueprint.session import Session

from framework.identity.person_id import make_person_id
from framework.identity.registry import PersonRef, PersonRegistry
from framework.identity.profile_store import ProfileStore
from framework.identity.models import ProfileMeta

logger = logging.getLogger(__name__)

_BINDINGS_CACHE_KEY = "identity/face_bindings"


class PersonBinder:
    """管理 face_id → (person_id, name) 的绑定关系。

    绑定是 Ghost 层的认知决策——"这张脸是谁"——不走 app RPC。
    绑定数据存 person profile.face_id + Cache，app 侧 PersonBinderClient 读 Cache。
    """

    def __init__(
        self,
        registry: PersonRegistry,
        profile_store: ProfileStore,
        cache: Cache,
    ):
        self._registry = registry
        self._profiles = profile_store
        self._cache = cache
        self._lock = threading.Lock()
        # face_id -> (person_id, name)
        self._bindings: Dict[str, tuple[str, str]] = {}
        self._load_from_registry()

    # -- public API --

    def bind(self, face_id: str, name: str, person_id: Optional[str] = None) -> str:
        """绑定一张脸到一个 person。创建或复用 person，写 profile + Cache。"""
        if not face_id or not name:
            raise ValueError("face_id and name are required")

        pid = person_id or make_person_id(name)
        with self._lock:
            self._bindings[face_id] = (pid, name)

            # 确保 person 在 registry + profile 里存在
            if self._registry.get(pid) is None:
                self._registry.add(PersonRef(person_id=pid))
            profile = self._profiles.load(pid)
            if profile is None:
                profile = self._profiles.create(pid, ProfileMeta(name=name, face=True), "")
            elif profile.meta.name != name:
                profile.meta.name = name

            # 写 face_id 到 profile
            profile.meta.face_id = face_id
            profile.meta.face = True
            self._profiles.save(profile)
            self._sync_cache()

        logger.info("Bound face_id=%s to person_id=%s name=%s", face_id, pid, name)
        return pid

    def unbind(self, face_id: str) -> bool:
        """解除绑定（person 保留，只是不再认这张脸）。"""
        with self._lock:
            entry = self._bindings.pop(face_id, None)
            if entry is None:
                return False
            pid, _name = entry
            profile = self._profiles.load(pid)
            if profile and profile.meta.face_id == face_id:
                profile.meta.face_id = None
                profile.meta.face = False
                self._profiles.save(profile)
            self._sync_cache()
        return True

    def list_bindings(self) -> Dict[str, tuple[str, str]]:
        with self._lock:
            return dict(self._bindings)

    def resolve(self, face_id: str) -> Optional[tuple[str, str]]:
        with self._lock:
            return self._bindings.get(face_id)

    # -- internal --

    def _load_from_registry(self) -> None:
        """启动时从 PersonRegistry + ProfileStore 重建绑定。"""
        try:
            for ref in self._registry.list(enabled_only=True):
                profile = self._profiles.load(ref.person_id)
                if profile and profile.meta.face_id:
                    face_id = profile.meta.face_id
                    name = profile.meta.name or ref.person_id
                    self._bindings[face_id] = (ref.person_id, name)
            logger.info("Loaded %d bindings from profiles", len(self._bindings))
            self._sync_cache()
        except Exception:
            logger.exception("Failed to load bindings from profiles")

    def _sync_cache(self) -> None:
        cache_data = {
            face_id: {"person_id": pid, "name": name}
            for face_id, (pid, name) in self._bindings.items()
        }
        self._cache.set(_BINDINGS_CACHE_KEY, json.dumps(cache_data))


class PersonBinderProvider(Provider[PersonBinder]):
    """IoC 单例：face_id → person 绑定管理。

    与 IdentityService 共享 identity 存储路径的 PersonRegistry + ProfileStore。
    """

    def singleton(self) -> bool:
        return True

    def factory(self, con: IoCContainer) -> PersonBinder:
        ws = con.force_fetch(Workspace)
        identity_storage = ws.runtime().sub_storage("identity")
        registry = PersonRegistry(identity_storage)
        profile_store = ProfileStore(identity_storage)
        session = con.force_fetch(Session)
        return PersonBinder(registry, profile_store, cache=session.cache)
