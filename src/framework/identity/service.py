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

    def add_relation(
        self, person_id: str, other_person_id: str, relation: str
    ) -> bool:
        """记一条单向关系 person_id --relation--> other_person_id。两边都须在 registry。"""
        if self._registry is None:
            return False
        if self._registry.get(person_id) is None or self._registry.get(other_person_id) is None:
            return False
        return self._profiles.add_relation(person_id, other_person_id, relation) is not None

    def merge(self, loser_person_id: str, winner_person_id: str) -> bool:
        """把 loser 合并进 winner:认知并档 + 识别样本并入 + 入边改指 + loser 软删。

        撞名去重用(rename 触发)。person_id 是冻结句柄——合并只把 loser 的数据并到
        winner,winner 的 id/目录不动;loser 软删(可恢复,生物数据留盘)。两边都须
        在 registry。winner == loser 或任一不存在则不动,返回 False。
        """
        if not loser_person_id or not winner_person_id:
            return False
        if loser_person_id == winner_person_id:
            return False
        if self._registry is None:
            return False
        if (
            self._registry.get(loser_person_id) is None
            or self._registry.get(winner_person_id) is None
        ):
            return False

        # 认知:正文拼接、loser 名进 winner 别名、关系并集
        self._profiles.merge_into(loser_person_id, winner_person_id)
        # 识别:各模态把 loser 的样本折进 winner(活跃 backend 当场生效)
        for recognizer in self._recognizers.values():
            recognizer.merge(loser_person_id, winner_person_id)
        # 入边:别人指向 loser 的关系改指 winner
        for ref in self._registry.list():
            if ref.person_id in (loser_person_id, winner_person_id):
                continue
            self._profiles.repoint_relations(ref.person_id, loser_person_id, winner_person_id)
        # loser 软删(可恢复)+ 刷名字缓存
        self._registry.set_enabled(loser_person_id, False)
        with self._names_lock:
            if self._names is not None:
                self._names.pop(loser_person_id, None)
        logger.info("merged person_id=%s into %s", loser_person_id, winner_person_id)
        return True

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
        """改显示名:仅认知层,person_id / 识别样本 / 目录都不动。写 meta.md + 刷缓存。

        若 new_name 已属于另一个**在线**的人,说明是同一个人被录了两次(典型:换
        backend 后重录、同音错字),此时不产生重名——把当前 person_id 合并进那个既有
        同名人(merge),返回其结果。
        """
        if self._registry is None or self._registry.get(person_id) is None:
            return False
        existing = self.find_by_name(new_name)
        if existing is not None and existing != person_id:
            ref = self._registry.get(existing)
            if ref is not None and ref.enabled:
                return self.merge(person_id, existing)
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
        """注入在场已录入人物的认知;并一跳顺藤摸瓜,带出他们的(非在场)关联人。

        关系是单向的:只沿在场人的出边走一跳。调用方负责把 track 解析成 person_id。
        """
        lines: List[str] = []
        present_set = set(present_person_ids)
        emitted: set[str] = set()
        cache: Dict[str, Optional[Profile]] = {}

        def prof(pid: str) -> Optional[Profile]:
            if pid not in cache:
                cache[pid] = self._profiles.load(pid)
            return cache[pid]

        # 在场已识别人物
        for person_id in present_person_ids:
            name = self.resolve_name(person_id)
            if name is None or person_id in emitted:
                continue
            lines.append(_format_profile(name, prof(person_id)))
            emitted.add(person_id)

        # 一跳顺藤摸瓜:在场人 → 沿单向关系带出非在场关联人
        for person_id in present_person_ids:
            anchor = self.resolve_name(person_id)
            profile = prof(person_id)
            if anchor is None or profile is None:
                continue
            for rel in profile.meta.relations:
                other = rel.person_id
                if other in present_set or other in emitted:
                    continue
                other_name = self.resolve_name(other)
                if other_name is None:
                    continue
                emitted.add(other)
                other_profile = prof(other)
                body = other_profile.body.strip() if other_profile else ""
                tail = f":{body}" if body else ""
                lines.append(f"{other_name}({anchor}的{rel.relation},当前不在画面){tail}")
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

    def enroll_voice(
        self,
        name: str,
        voice_embedding: NDArray[np.float32],
        person_id: Optional[str] = None,
    ) -> str:
        """按姓名录入一段声纹(离线脚本路径)。同名复用已有 person_id,多次调用走增量平均。

        与 ``enroll_person`` 对称,只是喂 voice recognizer、置 ``meta.voice=True``。
        已有认知正文不动(只翻 voice 标记)。返回该人的 person_id。
        """
        if not name:
            raise ValueError("enroll 需要一个真实姓名")
        pid = person_id or self.find_by_name(name) or make_person_id(name)

        voice = self._recognizers.get("voice")
        if voice is not None:
            voice.enroll(pid, voice_embedding)

        if self._registry is not None and self._registry.get(pid) is None:
            self._registry.add(PersonRef(person_id=pid))
        profile = self._profiles.load(pid)
        if profile is None:
            self._profiles.create(pid, ProfileMeta(name=name, voice=True), "")
        elif not profile.meta.voice:
            profile.meta.voice = True
            self._profiles.save(profile)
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
    if profile is None:
        return name
    aliases = [a for a in profile.meta.aliases if a]
    head = f"{name}(又称{'、'.join(aliases)})" if aliases else name
    body = profile.body.strip()
    return f"{head}:{body}" if body else head
