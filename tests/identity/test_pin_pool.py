"""pin 池:当前关注的人的显式共享状态 + 认知注入唯一来源。

验证 FIFO + 幂等 + 满则挤最老 + disabled 不入池/不注入 + pinned_context 不做一跳。
纯内存,不加载模型。
"""

import pytest

from framework.identity import IdentityService, ProfileStore
from framework.identity.models import ProfileMeta
from framework.identity.registry import PersonRef, PersonRegistry


def _enroll(service: IdentityService, registry: PersonRegistry, pid: str, name: str, body: str = ""):
    registry.add(PersonRef(person_id=pid))
    service._profiles.create(pid, ProfileMeta(name=name), body)
    service._set_cached_name(pid, name)


def test_pin_then_context(service: IdentityService, registry):
    _enroll(service, registry, "chen_a3f8", "陈老师", "做机器人教育。")
    service.pin("chen_a3f8")
    ctx = service.pinned_context()
    assert len(ctx) == 1
    assert "陈老师" in ctx[0] and "做机器人教育。" in ctx[0]


def test_pin_is_idempotent(service: IdentityService, registry):
    _enroll(service, registry, "p", "P")
    service.pin("p")
    service.pin("p")
    service.pin("p")
    assert service.pinned_person_ids() == ["p"]


def test_pin_fifo_order(service: IdentityService, registry):
    for pid in ("a", "b", "c"):
        _enroll(service, registry, pid, pid.upper())
        service.pin(pid)
    assert service.pinned_person_ids() == ["a", "b", "c"]


def test_repin_moves_to_tail(service: IdentityService, registry):
    for pid in ("a", "b", "c"):
        _enroll(service, registry, pid, pid.upper())
        service.pin(pid)
    service.pin("a")  # 重新 pin a → 移到队尾,不新增
    assert service.pinned_person_ids() == ["b", "c", "a"]


def test_capacity_evicts_oldest(profile_store: ProfileStore, registry):
    svc = IdentityService(profile_store, registry=registry, pin_capacity=2)
    for pid in ("a", "b", "c"):
        registry.add(PersonRef(person_id=pid))
        svc._profiles.create(pid, ProfileMeta(name=pid.upper()), "")
        svc._set_cached_name(pid, pid.upper())
        svc.pin(pid)
    # 容量 2:a 被挤出
    assert svc.pinned_person_ids() == ["b", "c"]


def test_repin_refreshes_recency_against_eviction(profile_store: ProfileStore, registry):
    svc = IdentityService(profile_store, registry=registry, pin_capacity=2)
    for pid in ("a", "b"):
        registry.add(PersonRef(person_id=pid))
        svc._profiles.create(pid, ProfileMeta(name=pid.upper()), "")
        svc._set_cached_name(pid, pid.upper())
        svc.pin(pid)
    svc.pin("a")  # a 刷新到队尾 → 池为 [b, a]
    registry.add(PersonRef(person_id="c"))
    svc._profiles.create("c", ProfileMeta(name="C"), "")
    svc._set_cached_name("c", "C")
    svc.pin("c")  # 挤最老的 b,不是 a
    assert svc.pinned_person_ids() == ["a", "c"]


def test_empty_and_missing_id_ignored(service: IdentityService):
    service.pin("")
    service.pin("ghost_0000")  # 不在 registry
    assert service.pinned_person_ids() == []


def test_disabled_not_pinned(service: IdentityService, registry):
    _enroll(service, registry, "p", "P")
    registry.set_enabled("p", False)
    service.pin("p")
    assert service.pinned_person_ids() == []


def test_pinned_context_skips_disabled_after_pin(service: IdentityService, registry):
    # 已 pin 后被软删:仍在池里,但 pinned_context 靠 resolve_name→None 跳过
    _enroll(service, registry, "p", "P", "在做芯片。")
    service.pin("p")
    registry.set_enabled("p", False)
    assert service.pinned_context() == []


def test_pinned_context_no_one_hop(service: IdentityService, registry, embedding):
    # pin 是显式关注:pin 陈老师不自动带出关联的王总(与 context_messages 的一跳区分)
    chen = service.enroll_from_track("t1", "陈老师", embedding)
    wang = service.enroll_from_track("t2", "王总", embedding)
    service.add_relation(chen, wang, "同事")
    service.pin(chen)
    ctx = service.pinned_context()
    assert any("陈老师" in line for line in ctx)
    assert all("王总" not in line for line in ctx)


def test_unpin_removes(service: IdentityService, registry):
    _enroll(service, registry, "p", "P")
    service.pin("p")
    service.unpin("p")
    assert service.pinned_person_ids() == []


def test_profile_body_empty_gives_bare_name(service: IdentityService, registry):
    _enroll(service, registry, "p", "王世奇", "")
    service.pin("p")
    assert service.pinned_context() == ["王世奇"]
