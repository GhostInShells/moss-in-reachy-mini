"""AppRail set_items 几何回归:铭文区尺寸必须随条目增删生长/收缩。

实机 bad case:新子件 show 走延迟事件,layout 按空尺寸计算,
adjustSize 拿旧高度 → 条目溢出堆叠。set_items 里显式 row.show() 兜底。
"""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QLabel  # noqa: E402

from src.dock_model import DockItem  # noqa: E402
from src.regions import AppRail  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def _items(n: int) -> list[DockItem]:
    return [
        DockItem(fullname=f"g/a{i}", label=f"a{i}", running=i % 2 == 0)
        for i in range(n)
    ]


def test_rail_grows_and_shrinks_with_items(qapp):
    rail = AppRail()
    rail.show()
    h_empty = rail.height()

    rail.set_items(_items(5))
    h_five = rail.height()
    assert h_five > h_empty

    rail.set_items(_items(2))
    qapp.processEvents()
    h_two = rail.height()
    assert h_empty < h_two < h_five

    rail.set_items([])
    qapp.processEvents()
    assert rail.height() == h_empty


def test_rail_rebuild_leaves_no_stale_rows(qapp):
    rail = AppRail()
    rail.show()
    rail.set_items(_items(5))
    rail.set_items(_items(2))
    qapp.processEvents()
    visible = [w for w in rail.findChildren(QLabel) if w.isVisible()]
    assert len(visible) == 2


def test_rail_skips_rebuild_on_equal_items(qapp):
    rail = AppRail()
    rail.show()
    rail.set_items(_items(3))
    qapp.processEvents()
    before = rail.findChildren(QLabel)
    rail.set_items(_items(3))
    qapp.processEvents()
    assert rail.findChildren(QLabel) == before
