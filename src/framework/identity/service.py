"""IdentityService:把识别(recognizers)与认知(profile_store)由 person_id 连接。

- 识别层 recognizers 可插拔并列(face 第一个,voice 将来),共享 person_id 命名空间。
- 认知层 profile_store 与识别手段无关。
- 没录入的人只在 encounters 内存表临时记,track 离开即清,不落盘。
"""

import logging
import threading
from typing import Dict, List, Optional

import numpy as np
from numpy.typing import NDArray

from framework.identity.models import Encounter, Profile, ProfileMeta
from framework.identity.person_id import make_person_id
from framework.identity.profile_store import ProfileStore
from framework.identity.recognizer import Recognizer
from framework.identity.registry import PersonRef, PersonRegistry

logger = logging.getLogger(__name__)


class IdentityService:
    def __init__(
        self,
        profile_store: ProfileStore,
        recognizers: Optional[List[Recognizer]] = None,
        registry: Optional[PersonRegistry] = None,
    ) -> None:
        self._profiles = profile_store
        self._registry = registry
        self._recognizers: Dict[str, Recognizer] = {
            r.modality: r for r in (recognizers or [])
        }
        self._lock = threading.Lock()
        self._encounters: Dict[str, Encounter] = {}  # track_id -> Encounter(纯内存)
        # person_id -> name 内存缓存。Perceiver 每帧高频 resolve_name,不能每帧读盘。
        # 启动惰性构建(遍历 registry + 读各自 meta.md),enroll/rename 时增量刷新。
        self._names: Optional[Dict[str, str]] = None
        self._names_lock = threading.Lock()

    # --- 名字缓存(真相源 = meta.md,缓存供高频解析) ---

    def _name_cache(self) -> Dict[str, str]:
        if self._names is None:
            with self._names_lock:
                if self._names is None:
                    names: Dict[str, str] = {}
                    if self._registry is not None:
                        for ref in self._registry.list():
                            profile = self._profiles.load(ref.person_id)
                            if profile is not None and profile.meta.name:
                                names[ref.person_id] = profile.meta.name
                    self._names = names
        return self._names

    def _set_cached_name(self, person_id: str, name: str) -> None:
        cache = self._name_cache()
        with self._names_lock:
            cache[person_id] = name

    # --- 认知读 ---

    def load_profile(self, person_id: str) -> Optional[Profile]:
        return self._profiles.load(person_id)

    def remember_fact(self, person_id: str, fact: str) -> Optional[Profile]:
        """往某 person 的 meta.md 正文追加一段认知。"""
        return self._profiles.append_fact(person_id, fact)

    # --- 身份名字解析(真相源 = meta.md,经内存缓存) ---

    def resolve_name(self, person_id: str) -> Optional[str]:
        """person_id → 显示名。disabled 的人当作认不出,返回 None。"""
        if not person_id or self._registry is None:
            return None
        ref = self._registry.get(person_id)
        if ref is None or not ref.enabled:
            return None
        return self._name_cache().get(person_id)

    def find_by_name(self, name: str) -> Optional[str]:
        """显示名 → person_id(rename / unenroll 用名字反查)。含 disabled。"""
        if not name:
            return None
        for pid, cached in self._name_cache().items():
            if cached == name:
                return pid
        return None

    def rename(self, person_id: str, new_name: str) -> bool:
        """改显示名:仅认知层,person_id / 识别样本 / 目录都不动。写 meta.md + 刷缓存。"""
        if self._registry is None or self._registry.get(person_id) is None:
            return False
        profile = self._profiles.load(person_id)
        if profile is None:
            self._profiles.create(person_id, ProfileMeta(name=new_name), "")
        else:
            profile.meta.name = new_name
            self._profiles.save(profile)
        self._set_cached_name(person_id, new_name)
        return True

    def set_enabled(self, person_id: str, enabled: bool) -> bool:
        """软删 / 恢复:enabled=False 后识别不再加载、认知不再注入。"""
        if self._registry is None or self._registry.get(person_id) is None:
            return False
        self._registry.set_enabled(person_id, enabled)
        return True

    def list_enabled(self) -> List[tuple[str, str]]:
        """在线 person 的 (person_id, name) 列表,供 context_messages 列已知用户。"""
        if self._registry is None:
            return []
        cache = self._name_cache()
        return [
            (r.person_id, cache.get(r.person_id, ""))
            for r in self._registry.list(enabled_only=True)
        ]

    def context_messages(self, present_person_ids: List[str]) -> List[str]:
        """注入当前在场已录入人物的认知,每人一行。调用方负责把 track 解析成 person_id。"""
        lines: List[str] = []
        for person_id in present_person_ids:
            name = self.resolve_name(person_id)
            if name is None:
                continue
            profile = self._profiles.load(person_id)
            lines.append(_format_profile(name, profile))
        return lines

    # --- 对话中记住(默认轻路径) ---

    def enroll_from_track(
        self,
        track_id: str,
        name: str,
        face_embedding: NDArray[np.float32],
        person_id: Optional[str] = None,
    ) -> str:
        """给一个现成 embedding 贴名字:把临时 encounter 固化成持久 person。

        毫秒级,不切对话状态。``face_embedding`` 由调用方从存活 track 的
        ``Position.embedding`` 取得(无需重新拍照/重算特征)。
        """
        with self._lock:
            encounter = self._encounters.get(track_id)
            resolved_name = name or (encounter.name if encounter else None)
            if not resolved_name:
                raise ValueError("enroll 需要一个真实姓名")
            pid = person_id or make_person_id(resolved_name)
            seed_facts = list(encounter.facts) if encounter else []
            self._encounters.pop(track_id, None)

        face = self._recognizers.get("face")
        if face is not None:
            face.enroll(pid, face_embedding)

        if self._registry is not None and self._registry.get(pid) is None:
            self._registry.add(PersonRef(person_id=pid))
        if self._profiles.load(pid) is None:
            body = "\n".join(seed_facts)
            self._profiles.create(pid, ProfileMeta(name=resolved_name, face=True), body)
        self._set_cached_name(pid, resolved_name)
        logger.info("enrolled person_id=%s name=%s from track=%s", pid, resolved_name, track_id)
        return pid

    def enroll_person(
        self,
        name: str,
        face_embedding: NDArray[np.float32],
        person_id: Optional[str] = None,
    ) -> str:
        """按姓名录入一帧人脸(精准多图路径)。同名复用已有 person_id,多次调用走增量平均。

        与 ``enroll_from_track`` 的区别:不依赖 track / encounter,适合离线批量或
        引导式多帧录入。返回该人的 person_id。
        """
        if not name:
            raise ValueError("enroll 需要一个真实姓名")
        pid = person_id or self.find_by_name(name) or make_person_id(name)

        face = self._recognizers.get("face")
        if face is not None:
            face.enroll(pid, face_embedding)

        if self._registry is not None and self._registry.get(pid) is None:
            self._registry.add(PersonRef(person_id=pid))
        if self._profiles.load(pid) is None:
            self._profiles.create(pid, ProfileMeta(name=name, face=True), "")
        self._set_cached_name(pid, name)
        return pid

    # --- encounter 内存表(没录入的人,随 track 生死) ---

    def note_encounter_name(self, track_id: str, name: str) -> None:
        with self._lock:
            self._encounters.setdefault(track_id, Encounter(track_id=track_id)).name = name

    def note_encounter_fact(self, track_id: str, fact: str) -> None:
        fact = fact.strip()
        if not fact:
            return
        with self._lock:
            self._encounters.setdefault(track_id, Encounter(track_id=track_id)).facts.append(fact)

    def get_encounter(self, track_id: str) -> Optional[Encounter]:
        with self._lock:
            return self._encounters.get(track_id)

    def drop_encounter(self, track_id: str) -> None:
        """track 离开即清。"""
        with self._lock:
            self._encounters.pop(track_id, None)


def _format_profile(name: str, profile: Optional[Profile]) -> str:
    body = profile.body.strip() if profile is not None else ""
    return f"{name}:{body}" if body else name
