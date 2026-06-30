"""认知层读写:identity/{person_id}/profiles/meta.md(YAML 头 + 正文)。

通过注入的 identity 根 Storage 路由(``sub_storage``),不碰裸路径。frontmatter 的
序列化由 Storage.read_model / write_model 内建处理。
"""

import threading
from datetime import date
from typing import Optional

from ghoshell_moss.contracts import Storage

from framework.identity.models import Profile, ProfileMeta, Relation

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

    def add_relation(
        self, person_id: str, other_person_id: str, relation: str
    ) -> Optional[Profile]:
        """给 person 加一条指向 other_person_id 的单向关系。

        同 (target, relation) 已存在则不重复写。person 不存在返回 None。
        """
        relation = relation.strip()
        if not relation:
            return self.load(person_id)
        with self._lock:
            result = self._profiles(person_id).read_model(_META, ProfileMeta)
            if result is None:
                return None
            meta, body = result
            already = any(
                r.person_id == other_person_id and r.relation == relation
                for r in meta.relations
            )
            if not already:
                meta.relations.append(
                    Relation(person_id=other_person_id, relation=relation)
                )
                meta.updated = date.today().isoformat()
                self._profiles(person_id).write_model(_META, meta, body)
            return Profile(person_id=person_id, meta=meta, body=body)

    def merge_into(
        self, loser_person_id: str, winner_person_id: str
    ) -> Optional[Profile]:
        """把 loser 的认知并进 winner:正文拼接、loser 名进 winner 别名、关系并集。

        撞名合并用。winner 不存在返回 None;loser 不存在则只清理 winner 自身指向
        loser 的自环关系。winner 的 person_id / 目录不动。loser 的 meta.md **不删**
        (上层软删,可恢复)。
        """
        with self._lock:
            winner_res = self._profiles(winner_person_id).read_model(_META, ProfileMeta)
            if winner_res is None:
                return None
            winner_meta, winner_body = winner_res

            loser_res = self._profiles(loser_person_id).read_model(_META, ProfileMeta)
            if loser_res is not None:
                loser_meta, loser_body = loser_res
                if loser_body.strip():
                    winner_body = (
                        f"{winner_body.rstrip()}\n\n{loser_body.strip()}\n"
                        if winner_body.strip()
                        else f"{loser_body.strip()}\n"
                    )
                for alias in [loser_meta.name, *loser_meta.aliases]:
                    if alias and alias != winner_meta.name and alias not in winner_meta.aliases:
                        winner_meta.aliases.append(alias)
                for rel in loser_meta.relations:
                    if rel.person_id == winner_person_id:
                        continue
                    if not any(
                        r.person_id == rel.person_id and r.relation == rel.relation
                        for r in winner_meta.relations
                    ):
                        winner_meta.relations.append(rel)

            # winner 自身指向 loser 的关系会变成自环 → 去掉
            winner_meta.relations = [
                r for r in winner_meta.relations if r.person_id != loser_person_id
            ]
            winner_meta.updated = date.today().isoformat()
            self._profiles(winner_person_id).write_model(_META, winner_meta, winner_body)
            return Profile(
                person_id=winner_person_id, meta=winner_meta, body=winner_body
            )

    def repoint_relations(
        self, person_id: str, old_target: str, new_target: str
    ) -> bool:
        """把 person 指向 old_target 的关系改指 new_target(撞名合并的入边改写)。

        改后产生的自环(指向自己)直接丢弃,重复 (target, relation) 去重。
        有改动写盘返回 True,否则 False。
        """
        with self._lock:
            result = self._profiles(person_id).read_model(_META, ProfileMeta)
            if result is None:
                return False
            meta, body = result
            new_relations: list[Relation] = []
            changed = False
            for rel in meta.relations:
                target = new_target if rel.person_id == old_target else rel.person_id
                if target != rel.person_id:
                    changed = True
                if target == person_id:  # 自环,丢弃
                    changed = True
                    continue
                if any(
                    r.person_id == target and r.relation == rel.relation
                    for r in new_relations
                ):
                    changed = True  # 去重
                    continue
                new_relations.append(Relation(person_id=target, relation=rel.relation))
            if changed:
                meta.relations = new_relations
                meta.updated = date.today().isoformat()
                self._profiles(person_id).write_model(_META, meta, body)
            return changed
