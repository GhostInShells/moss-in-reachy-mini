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


def test_add_relation_persists_one_way(profile_store: ProfileStore):
    profile_store.create("chen_a3f8", ProfileMeta(name="陈老师"))
    profile_store.add_relation("chen_a3f8", "wang_b2c1", "同事")
    rels = profile_store.load("chen_a3f8").meta.relations
    assert len(rels) == 1
    assert rels[0].person_id == "wang_b2c1"
    assert rels[0].relation == "同事"


def test_add_relation_dedups(profile_store: ProfileStore):
    profile_store.create("chen_a3f8", ProfileMeta(name="陈老师"))
    profile_store.add_relation("chen_a3f8", "wang_b2c1", "同事")
    profile_store.add_relation("chen_a3f8", "wang_b2c1", "同事")
    assert len(profile_store.load("chen_a3f8").meta.relations) == 1


def test_add_relation_distinct_labels_coexist(profile_store: ProfileStore):
    profile_store.create("chen_a3f8", ProfileMeta(name="陈老师"))
    profile_store.add_relation("chen_a3f8", "wang_b2c1", "同事")
    profile_store.add_relation("chen_a3f8", "wang_b2c1", "邻居")
    assert len(profile_store.load("chen_a3f8").meta.relations) == 2


def test_add_relation_missing_person_returns_none(profile_store: ProfileStore):
    assert profile_store.add_relation("ghost_0000", "wang_b2c1", "同事") is None


# -- merge_into / repoint_relations(撞名合并) ------------------------------

def test_merge_into_folds_body_aliases_relations(profile_store: ProfileStore):
    profile_store.create("winner", ProfileMeta(name="王世奇"), "原认知。")
    profile_store.create("loser", ProfileMeta(name="王世琪"), "新认知。")
    profile_store.add_relation("loser", "x_0001", "同事")
    profile_store.merge_into("loser", "winner")
    w = profile_store.load("winner")
    assert "原认知。" in w.body and "新认知。" in w.body
    assert "王世琪" in w.meta.aliases
    assert any(r.person_id == "x_0001" and r.relation == "同事" for r in w.meta.relations)


def test_merge_into_missing_winner_returns_none(profile_store: ProfileStore):
    profile_store.create("loser", ProfileMeta(name="L"))
    assert profile_store.merge_into("loser", "ghost_0000") is None


def test_merge_into_drops_winner_self_edge_to_loser(profile_store: ProfileStore):
    profile_store.create("winner", ProfileMeta(name="W"))
    profile_store.create("loser", ProfileMeta(name="L"))
    profile_store.add_relation("winner", "loser", "同事")  # winner→loser 合并后成自环
    profile_store.merge_into("loser", "winner")
    assert profile_store.load("winner").meta.relations == []


def test_repoint_relations_rewrites_target(profile_store: ProfileStore):
    profile_store.create("p_0001", ProfileMeta(name="P"))
    profile_store.add_relation("p_0001", "old", "同事")
    assert profile_store.repoint_relations("p_0001", "old", "new") is True
    assert profile_store.load("p_0001").meta.relations[0].person_id == "new"


def test_repoint_relations_drops_self_edge(profile_store: ProfileStore):
    profile_store.create("p_0001", ProfileMeta(name="P"))
    profile_store.add_relation("p_0001", "old", "同事")
    assert profile_store.repoint_relations("p_0001", "old", "p_0001") is True
    assert profile_store.load("p_0001").meta.relations == []


def test_repoint_relations_dedups(profile_store: ProfileStore):
    profile_store.create("p_0001", ProfileMeta(name="P"))
    profile_store.add_relation("p_0001", "new", "同事")
    profile_store.add_relation("p_0001", "old", "同事")
    assert profile_store.repoint_relations("p_0001", "old", "new") is True
    assert len(profile_store.load("p_0001").meta.relations) == 1


def test_repoint_relations_no_change_returns_false(profile_store: ProfileStore):
    profile_store.create("p_0001", ProfileMeta(name="P"))
    profile_store.add_relation("p_0001", "x_0001", "同事")
    assert profile_store.repoint_relations("p_0001", "old", "new") is False
