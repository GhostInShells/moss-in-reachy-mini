"""dock_model 推导层测试:白名单过滤、在线合并排序、exclude。"""

from types import SimpleNamespace

from src.dock_model import DockItem, derive_dock_items


def _cell(fullname: str):
    return SimpleNamespace(
        name=fullname,
        type="app",
        address=f"app/{fullname}",
    )


def test_filters_by_mode_whitelist():
    cells = [_cell("games/gomoku"), _cell("perception/ai_eyes"), _cell("ui/reflex")]
    items = derive_dock_items(cells, [], ["games/*", "ui/reflex"])
    assert [it.fullname for it in items] == ["games/gomoku", "ui/reflex"]


def test_star_wildcard_skips_underscore_groups():
    cells = [_cell("_system_tests/probe"), _cell("games/gomoku")]
    items = derive_dock_items(cells, [], ["*/*"])
    assert [it.fullname for it in items] == ["games/gomoku"]

    # 精确匹配仍可命中 `_` group
    items = derive_dock_items(cells, [], ["_system_tests/probe"])
    assert [it.fullname for it in items] == ["_system_tests/probe"]


def test_running_from_live_set_and_sort_order():
    cells = [_cell("a/one"), _cell("b/two"), _cell("c/three")]
    items = derive_dock_items(cells, ["app/c/three"], ["*/*"])
    assert [(it.fullname, it.running) for it in items] == [
        ("c/three", True),
        ("a/one", False),
        ("b/two", False),
    ]


def test_excludes_self_and_non_app_cells():
    cells = [
        _cell("ui/moshi"),
        _cell("games/gomoku"),
        SimpleNamespace(name="host", type="host", address="host/host"),
    ]
    items = derive_dock_items(cells, [], ["*/*"], exclude=("ui/moshi",))
    assert [it.fullname for it in items] == ["games/gomoku"]


def test_dock_item_carries_label():
    cells = [_cell("games/gomoku")]
    items = derive_dock_items(cells, [], ["*/*"])
    assert items == [DockItem(fullname="games/gomoku", label="gomoku", running=False)]
