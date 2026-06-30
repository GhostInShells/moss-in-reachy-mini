"""IdentityService 行为:对应 FEATURE 的验收场景。

不验证实现细节,只验证"记住 / 认出 / 临时记忆不落盘"这几条不变量。
"""

import numpy as np
import pytest

from framework.identity import IdentityService
from framework.identity.models import ProfileMeta
from framework.identity.registry import PersonRef


# -- 场景 3:没录入的人不落盘 ------------------------------------------------

def test_encounter_is_memory_only(service: IdentityService):
    service.note_encounter_name("track_3", "陌生人")
    service.note_encounter_fact("track_3", "聊了天气")
    enc = service.get_encounter("track_3")
    assert enc.name == "陌生人"
    assert enc.facts == ["聊了天气"]
    # 没 enroll → 认知层没有任何持久 person
    assert service.load_profile("陌生人") is None


def test_drop_encounter_clears(service: IdentityService):
    service.note_encounter_name("track_3", "陌生人")
    service.drop_encounter("track_3")
    assert service.get_encounter("track_3") is None


def test_blank_fact_not_recorded(service: IdentityService):
    service.note_encounter_fact("track_3", "   ")
    assert service.get_encounter("track_3") is None


# -- 场景 1:对话中一句话记住 ------------------------------------------------

def test_enroll_from_track_promotes_encounter(service: IdentityService, face_recognizer, embedding):
    service.note_encounter_name("track_3", "陈老师")
    service.note_encounter_fact("track_3", "做机器人教育")

    pid = service.enroll_from_track("track_3", "陈老师", embedding)

    # 识别层吃到了现成 embedding
    assert pid in face_recognizer.enrolled
    np.testing.assert_array_equal(face_recognizer.enrolled[pid], embedding)
    # 名字进 registry(真相源),认知正文带 encounter 的 facts、face 标记打开
    assert service.resolve_name(pid) == "陈老师"
    profile = service.load_profile(pid)
    assert profile.meta.face is True
    assert "做机器人教育" in profile.body
    # 临时 encounter 已清空(已固化为 person)
    assert service.get_encounter("track_3") is None


def test_enroll_without_prior_encounter(service: IdentityService, embedding):
    pid = service.enroll_from_track("track_9", "李滨", embedding)
    assert service.resolve_name(pid) == "李滨"


def test_enroll_uses_encounter_name_when_name_omitted(service: IdentityService, embedding):
    service.note_encounter_name("track_3", "王总")
    pid = service.enroll_from_track("track_3", "", embedding)
    assert service.resolve_name(pid) == "王总"


def test_enroll_requires_a_name(service: IdentityService, embedding):
    with pytest.raises(ValueError):
        service.enroll_from_track("track_3", "", embedding)


def test_enroll_person_reuses_pid_for_same_name(service: IdentityService, face_recognizer, embedding):
    pid1 = service.enroll_person("陈老师", embedding)
    pid2 = service.enroll_person("陈老师", embedding)
    # 同名第二次复用 person_id(多帧增量,不新建)
    assert pid1 == pid2
    assert service.resolve_name(pid1) == "陈老师"
    assert pid1 in face_recognizer.enrolled


def test_enroll_person_requires_a_name(service: IdentityService, embedding):
    with pytest.raises(ValueError):
        service.enroll_person("", embedding)


def test_enroll_existing_person_does_not_clobber_profile(service: IdentityService, face_recognizer, embedding, registry):
    registry.add(PersonRef(person_id="chen_a3f8"))
    service._profiles.create("chen_a3f8", ProfileMeta(name="陈老师"), "已有认知。")
    pid = service.enroll_from_track("track_3", "陈老师", embedding, person_id="chen_a3f8")
    assert pid == "chen_a3f8"
    # embedding 仍录入,但已有正文不被覆盖
    assert "chen_a3f8" in face_recognizer.enrolled
    assert service.load_profile("chen_a3f8").body.strip() == "已有认知。"


# -- 声纹离线录入(Phase 3,与 enroll_person 对称) -----------------------------

def _voice_service(profile_store, voice_recognizer, registry) -> IdentityService:
    return IdentityService(profile_store, [voice_recognizer], registry)


def test_enroll_voice_feeds_voice_recognizer_and_sets_flag(
    profile_store, voice_recognizer, registry, embedding
):
    service = _voice_service(profile_store, voice_recognizer, registry)
    pid = service.enroll_voice("陈老师", embedding)
    assert pid in voice_recognizer.enrolled
    assert service.resolve_name(pid) == "陈老师"
    assert service.load_profile(pid).meta.voice is True


def test_enroll_voice_reuses_pid_for_same_name(
    profile_store, voice_recognizer, registry, embedding
):
    service = _voice_service(profile_store, voice_recognizer, registry)
    pid1 = service.enroll_voice("陈老师", embedding)
    pid2 = service.enroll_voice("陈老师", embedding)
    assert pid1 == pid2


def test_enroll_voice_sets_flag_without_clobbering_body(
    profile_store, voice_recognizer, registry, embedding
):
    service = _voice_service(profile_store, voice_recognizer, registry)
    registry.add(PersonRef(person_id="chen_a3f8"))
    service._profiles.create("chen_a3f8", ProfileMeta(name="陈老师"), "已有认知。")
    service.enroll_voice("陈老师", embedding, person_id="chen_a3f8")
    profile = service.load_profile("chen_a3f8")
    assert profile.meta.voice is True
    assert profile.body.strip() == "已有认知。"


def test_enroll_voice_requires_a_name(
    profile_store, voice_recognizer, registry, embedding
):
    service = _voice_service(profile_store, voice_recognizer, registry)
    with pytest.raises(ValueError):
        service.enroll_voice("", embedding)


# -- 场景 4:认知追加 --------------------------------------------------------

def test_remember_fact_appends(service: IdentityService, embedding):
    pid = service.enroll_from_track("track_3", "陈老师", embedding)
    service.remember_fact(pid, "对 RDK X5 板子很熟")
    assert "对 RDK X5 板子很熟" in service.load_profile(pid).body


# -- 认知注入 ---------------------------------------------------------------

def test_context_messages_formats_present_people(service: IdentityService, registry):
    registry.add(PersonRef(person_id="chen_a3f8"))
    service._profiles.create(
        "chen_a3f8",
        ProfileMeta(name="陈老师"),
        "做机器人教育。",
    )
    msgs = service.context_messages(["chen_a3f8"])
    assert len(msgs) == 1
    assert "陈老师" in msgs[0]
    assert "做机器人教育。" in msgs[0]


def test_context_messages_skips_unknown(service: IdentityService):
    assert service.context_messages(["ghost_0000"]) == []


# -- 名字解析 / 软删 / rename(真相源 = registry) --------------------------

def test_resolve_name_and_find_by_name(service: IdentityService, embedding):
    pid = service.enroll_from_track("track_3", "陈老师", embedding)
    assert service.resolve_name(pid) == "陈老师"
    assert service.find_by_name("陈老师") == pid


def test_rename_changes_display_name_only(service: IdentityService, embedding):
    pid = service.enroll_from_track("track_3", "小陈", embedding)
    assert service.rename(pid, "陈老师") is True
    # person_id 不变,只改显示名
    assert service.resolve_name(pid) == "陈老师"
    assert service.find_by_name("小陈") is None
    assert service.find_by_name("陈老师") == pid


def test_set_enabled_soft_delete(service: IdentityService, embedding):
    pid = service.enroll_from_track("track_3", "陈老师", embedding)
    assert service.set_enabled(pid, False) is True
    # 软删后:认不出、认知不注入,但 profile 文件还在
    assert service.resolve_name(pid) is None
    assert service.context_messages([pid]) == []
    assert service.load_profile(pid) is not None
    # 恢复
    service.set_enabled(pid, True)
    assert service.resolve_name(pid) == "陈老师"


def test_list_enabled_excludes_disabled(service: IdentityService, embedding):
    pid = service.enroll_from_track("track_3", "陈老师", embedding)
    assert (pid, "陈老师") in service.list_enabled()
    service.set_enabled(pid, False)
    assert all(p != pid for p, _ in service.list_enabled())


# -- aliases 注入 -----------------------------------------------------------

def test_context_messages_includes_aliases(service: IdentityService, registry):
    registry.add(PersonRef(person_id="chen_a3f8"))
    service._profiles.create(
        "chen_a3f8",
        ProfileMeta(name="陈老师", aliases=["陈伟"]),
        "做机器人教育。",
    )
    msg = service.context_messages(["chen_a3f8"])[0]
    assert "又称" in msg and "陈伟" in msg


# -- 关系写入(单向)+ 顺藤摸瓜 ---------------------------------------------

def test_add_relation_requires_both_enrolled(service: IdentityService, embedding):
    chen = service.enroll_from_track("t1", "陈老师", embedding)
    # 另一边没录入 → 不写
    assert service.add_relation(chen, "ghost_0000", "同事") is False
    assert service.load_profile(chen).meta.relations == []


def test_add_relation_one_way_and_dedup(service: IdentityService, embedding):
    chen = service.enroll_from_track("t1", "陈老师", embedding)
    wang = service.enroll_from_track("t2", "王总", embedding)
    assert service.add_relation(chen, wang, "同事") is True
    # 重复写不累积
    service.add_relation(chen, wang, "同事")
    rels = service.load_profile(chen).meta.relations
    assert len(rels) == 1 and rels[0].person_id == wang and rels[0].relation == "同事"
    # 单向:反向不自动写
    assert service.load_profile(wang).meta.relations == []


def test_context_messages_pulls_in_related_offscreen_person(service: IdentityService, embedding):
    chen = service.enroll_from_track("t1", "陈老师", embedding)
    wang = service.enroll_from_track("t2", "王总", embedding)
    service.remember_fact(wang, "在做芯片。")
    service.add_relation(chen, wang, "同事")

    # 只有陈老师在场;顺藤摸瓜带出非在场的王总
    msgs = service.context_messages([chen])
    assert any("陈老师" in m for m in msgs)
    pulled = [m for m in msgs if "王总" in m]
    assert len(pulled) == 1
    assert "陈老师的同事" in pulled[0]
    assert "不在画面" in pulled[0]
    assert "在做芯片。" in pulled[0]


def test_offscreen_relation_skips_disabled(service: IdentityService, embedding):
    chen = service.enroll_from_track("t1", "陈老师", embedding)
    wang = service.enroll_from_track("t2", "王总", embedding)
    service.add_relation(chen, wang, "同事")
    service.set_enabled(wang, False)
    # 王总软删后不被带出
    assert all("王总" not in m for m in service.context_messages([chen]))


def test_related_person_already_present_not_duplicated(service: IdentityService, embedding):
    chen = service.enroll_from_track("t1", "陈老师", embedding)
    wang = service.enroll_from_track("t2", "王总", embedding)
    service.add_relation(chen, wang, "同事")
    # 两人都在场 → 王总只作为在场人出现一次,不再作为关联人重复
    msgs = service.context_messages([chen, wang])
    assert sum("王总" in m for m in msgs) == 1
    assert all("不在画面" not in m for m in msgs)


# -- 撞名合并(rename 触发 merge,不产生重名) -----------------------------

def test_rename_into_existing_name_merges(service: IdentityService, face_recognizer, embedding, registry):
    # 既有同名人 winner 只有"档案"没活跃人脸样本(典型:换 backend 后看不见的老记录)
    registry.add(PersonRef(person_id="wang_482e"))
    service._profiles.create("wang_482e", ProfileMeta(name="王世奇"))
    service._set_cached_name("wang_482e", "王世奇")
    # 新录的同一个人,同音错字录成"王世琪"
    loser = service.enroll_person("王世琪", embedding)

    # rename 撞到既有"王世奇" → 合并而非改名
    assert service.rename(loser, "王世奇") is True
    # winner 拿到了 loser 的人脸样本,loser 移出识别
    assert "wang_482e" in face_recognizer.enrolled
    assert loser not in face_recognizer.enrolled
    # loser 软删,认不出;"王世奇"解析到 winner
    assert service.resolve_name(loser) is None
    assert service.find_by_name("王世奇") == "wang_482e"
    # loser 旧名进 winner 别名
    assert "王世琪" in service.load_profile("wang_482e").meta.aliases


def test_rename_no_collision_still_relabels(service: IdentityService, embedding):
    pid = service.enroll_from_track("t1", "小陈", embedding)
    assert service.rename(pid, "陈老师") is True
    assert service.resolve_name(pid) == "陈老师"
    assert service.find_by_name("小陈") is None


def test_rename_into_disabled_namesake_does_not_merge(service: IdentityService, embedding):
    dead = service.enroll_from_track("t1", "王世奇", embedding)
    service.set_enabled(dead, False)  # 既有同名人已软删
    live = service.enroll_from_track("t2", "小王", embedding)
    # 撞到的是软删的人 → 不合并,正常改名
    assert service.rename(live, "王世奇") is True
    assert service.resolve_name(live) == "王世奇"


def test_merge_folds_body_and_relations(service: IdentityService, embedding):
    winner = service.enroll_from_track("t1", "王世奇", embedding)
    loser = service.enroll_person("王世琪", embedding)
    other = service.enroll_from_track("t2", "李总", embedding)
    service.remember_fact(loser, "在做芯片")
    service.add_relation(loser, other, "同事")  # loser 的出边
    assert service.merge(loser, winner) is True
    wprofile = service.load_profile(winner)
    assert "在做芯片" in wprofile.body
    assert any(r.person_id == other and r.relation == "同事" for r in wprofile.meta.relations)


def test_merge_repoints_incoming_relations(service: IdentityService, embedding):
    winner = service.enroll_from_track("t1", "王世奇", embedding)
    loser = service.enroll_person("王世琪", embedding)
    chen = service.enroll_from_track("t2", "陈老师", embedding)
    service.add_relation(chen, loser, "同事")  # 陈→loser 的入边
    service.merge(loser, winner)
    rels = service.load_profile(chen).meta.relations
    assert len(rels) == 1
    assert rels[0].person_id == winner  # 改指 winner


def test_merge_noop_when_same_or_missing(service: IdentityService, embedding):
    winner = service.enroll_from_track("t1", "王世奇", embedding)
    assert service.merge(winner, winner) is False
    assert service.merge("ghost_0000", winner) is False
    assert service.merge(winner, "ghost_0000") is False
