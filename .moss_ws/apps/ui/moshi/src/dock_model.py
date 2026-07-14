"""Dock 视图模型推导 —— 从 Matrix cell 名册/在线集推导 app 状态条目。

纯推导层:不碰 Qt、不碰 Matrix 实例,main.py 轮询喂数据,regions.AppRail 消费。
"""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass
from typing import Iterable

__all__ = ["DockItem", "derive_dock_items"]


@dataclass(frozen=True)
class DockItem:
    fullname: str  # "group/name"
    label: str  # 显示名(name 段)
    running: bool


def _match_fullname(fullname: str, pattern: str) -> bool:
    # 规则对齐 ghoshell_moss AppInfo.match_fullname:`_` 开头 group 不匹配 `*` 通配符
    group, _, _ = fullname.partition("/")
    if pattern == fullname:
        return True
    if pattern.startswith("*") and fullname.startswith("_"):
        return False
    if pattern == f"{group}/*":
        return True
    return fnmatch.fnmatchcase(fullname, pattern)


def derive_dock_items(
    cells: Iterable,
    live_addresses: Iterable[str],
    mode_apps: list[str],
    exclude: Iterable[str] = (),
) -> list[DockItem]:
    """cell 名册 × 在线集 × mode 白名单 → 状态条目(运行中在前,再按 fullname)。

    :param cells: Matrix.list_cells() 的 values(静态发现,含未启动 app)
    :param live_addresses: Matrix.alist_cells() 的 keys(Zenoh 在线 cell 地址)
    :param mode_apps: Mode.apps 白名单模式列表
    :param exclude: 剔除的 fullname(如 moshi 自己)
    """
    live = set(live_addresses)
    excluded = set(exclude)
    items = []
    for cell in cells:
        if cell.type != "app":
            continue
        fullname = cell.name
        if fullname in excluded:
            continue
        if not any(_match_fullname(fullname, pat) for pat in mode_apps):
            continue
        items.append(
            DockItem(
                fullname=fullname,
                label=fullname.partition("/")[2] or fullname,
                running=cell.address in live,
            )
        )
    items.sort(key=lambda it: (not it.running, it.fullname))
    return items
