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
