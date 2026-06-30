"""认知层读写行为:meta.md 一人一目录、YAML 头 + 正文、append 不覆盖。

只验证业务行为,不验证文件路径等实现细节。
"""

from datetime import date

from framework.identity.models import ProfileMeta
from framework.identity.profile_store import ProfileStore


def test_load_missing_returns_none(profile_store: ProfileStore):
    assert profile_store.load("nobody_0000") is None


def test_create_then_load_roundtrip(profile_store: ProfileStore):
    profile_store.create("陈老师_a3f8", ProfileMeta(name="陈老师"), "做机器人教育。")
    loaded = profile_store.load("陈老师_a3f8")
    assert loaded is not None
    assert loaded.meta.name == "陈老师"
    assert loaded.body.strip() == "做机器人教育。"


def test_save_stamps_updated_date(profile_store: ProfileStore):
    profile_store.create("p_0001", ProfileMeta())
    loaded = profile_store.load("p_0001")
    assert loaded.meta.updated == date.today().isoformat()


def test_append_fact_keeps_existing_body(profile_store: ProfileStore):
    profile_store.create("p_0001", ProfileMeta(), "第一条。")
    profile_store.append_fact("p_0001", "第二条。")
    body = profile_store.load("p_0001").body
    assert "第一条。" in body
    assert "第二条。" in body
    assert body.index("第一条。") < body.index("第二条。")


def test_append_fact_on_empty_body(profile_store: ProfileStore):
    profile_store.create("p_0001", ProfileMeta())
    profile_store.append_fact("p_0001", "唯一一条。")
    assert profile_store.load("p_0001").body.strip() == "唯一一条。"


def test_append_fact_missing_person_returns_none(profile_store: ProfileStore):
    assert profile_store.append_fact("ghost_0000", "x") is None


def test_append_blank_fact_is_noop(profile_store: ProfileStore):
    profile_store.create("p_0001", ProfileMeta(), "原文。")
    profile_store.append_fact("p_0001", "   ")
    assert profile_store.load("p_0001").body.strip() == "原文。"


def test_create_persists_to_storage(profile_store: ProfileStore, storage):
    profile_store.create("p_0001", ProfileMeta())
    # meta.md 落在 {person_id}/profiles/ 下(走 Storage,不碰裸路径)
    assert storage.sub_storage("p_0001").sub_storage("profiles").exists("meta.md")
