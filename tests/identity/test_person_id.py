"""person_id 生成的行为:可读 slug + 防撞后缀,保留 CJK。"""

import re

from framework.identity.person_id import make_person_id, slugify

_SUFFIX = re.compile(r"_[0-9a-f]{4}$")


def test_slugify_ascii_lowercased():
    assert slugify("Alice Wang") == "alice_wang"


def test_slugify_keeps_cjk():
    assert slugify("陈老师") == "陈老师"


def test_slugify_collapses_punctuation():
    assert slugify("  Bob!! @ Smith  ") == "bob_smith"


def test_make_person_id_has_readable_slug_and_suffix():
    pid = make_person_id("陈老师")
    assert pid.startswith("陈老师_")
    assert _SUFFIX.search(pid)


def test_make_person_id_is_unique_across_same_name():
    ids = {make_person_id("张三") for _ in range(50)}
    assert len(ids) == 50  # 后缀防同名碰撞


def test_make_person_id_falls_back_when_name_unsluggable():
    pid = make_person_id("!!!")
    assert pid.startswith("person_")
    assert _SUFFIX.search(pid)
