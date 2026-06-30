"""PersonRegistry 行为:persons.jsonl 索引的增删改、enabled 软删。名字不在索引里。"""

from framework.identity.registry import PersonRef, PersonRegistry


def test_add_then_get(registry: PersonRegistry):
    registry.add(PersonRef(person_id="chen_a3f8"))
    ref = registry.get("chen_a3f8")
    assert ref is not None
    assert ref.person_id == "chen_a3f8"
    assert ref.enabled is True


def test_get_missing_returns_none(registry: PersonRegistry):
    assert registry.get("nobody_0000") is None


def test_add_existing_updates_in_place(registry: PersonRegistry):
    registry.add(PersonRef(person_id="p_0001"))
    registry.add(PersonRef(person_id="p_0001", enabled=False))
    assert len(registry.list()) == 1
    assert registry.get("p_0001").enabled is False


def test_set_enabled(registry: PersonRegistry):
    registry.add(PersonRef(person_id="p_0001"))
    registry.set_enabled("p_0001", False)
    assert registry.get("p_0001").enabled is False
    assert registry.list(enabled_only=True) == []
    assert len(registry.list()) == 1  # 软删,不真删


def test_remove(registry: PersonRegistry):
    registry.add(PersonRef(person_id="p_0001"))
    registry.remove("p_0001")
    assert registry.get("p_0001") is None


def test_persists_across_instances(registry: PersonRegistry, storage):
    registry.add(PersonRef(person_id="p_0001"))
    registry.set_enabled("p_0001", False)
    # 同一底层 storage 上新建一个 registry,应读到落盘的内容
    fresh = PersonRegistry(storage)
    ref = fresh.get("p_0001")
    assert ref is not None
    assert ref.enabled is False
