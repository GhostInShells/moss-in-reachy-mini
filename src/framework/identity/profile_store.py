"""认知层读写:identity/{person_id}/profiles/meta.md(YAML 头 + 正文)。

通过注入的 identity 根 Storage 路由(``sub_storage``),不碰裸路径。frontmatter 的
序列化由 Storage.read_model / write_model 内建处理。
"""

import threading
from datetime import date
from typing import Optional

from ghoshell_moss.contracts import Storage

from framework.identity.models import Profile, ProfileMeta

_META = "meta"  # 解析为 meta.md
_PROFILES_DIR = "profiles"


class ProfileStore:
    """一人一目录的认知读写。``identity_storage`` 是 identity 根(``runtime/identity``)。"""

    def __init__(self, identity_storage: Storage) -> None:
        self._root = identity_storage
        self._lock = threading.Lock()

    def _profiles(self, person_id: str) -> Storage:
        return self._root.sub_storage(person_id).sub_storage(_PROFILES_DIR)

    def load(self, person_id: str) -> Optional[Profile]:
        result = self._profiles(person_id).read_model(_META, ProfileMeta)
        if result is None:
            return None
        meta, body = result
        return Profile(person_id=person_id, meta=meta, body=body)

    def save(self, profile: Profile) -> None:
        profile.meta.updated = date.today().isoformat()
        with self._lock:
            self._profiles(profile.person_id).write_model(_META, profile.meta, profile.body)

    def create(self, person_id: str, meta: ProfileMeta, body: str = "") -> Profile:
        profile = Profile(person_id=person_id, meta=meta, body=body)
        self.save(profile)
        return profile

    def append_fact(self, person_id: str, fact: str) -> Optional[Profile]:
        """往正文 append 一段自由文本认知。person 不存在返回 None。"""
        fact = fact.strip()
        if not fact:
            return self.load(person_id)
        with self._lock:
            result = self._profiles(person_id).read_model(_META, ProfileMeta)
            if result is None:
                return None
            meta, body = result
            body = f"{body.rstrip()}\n\n{fact}\n" if body.strip() else f"{fact}\n"
            meta.updated = date.today().isoformat()
            self._profiles(person_id).write_model(_META, meta, body)
            return Profile(person_id=person_id, meta=meta, body=body)
