"""Hearing 测试工具——FakeCache 等共享 stub。"""
from __future__ import annotations

from ghoshell_moss.contracts.cache import Cache


class FakeCache(Cache):
    """基于 dict 的 Cache stub, 测试用。"""

    def __init__(self, data: dict[str, str] | None = None) -> None:
        self._data: dict[str, str] = dict(data or {})

    def set(self, key: str, val: str, exp: int = 0) -> bool:
        self._data[key] = val
        return True

    def get(self, key: str) -> str | None:
        return self._data.get(key)

    def lock(self, key: str, overdue: int = 0) -> bool:
        return True

    def unlock(self, key: str) -> bool:
        return True

    def expire(self, key: str, exp: int) -> bool:
        return key in self._data

    def set_member(self, key: str, member: str, value: str) -> bool:
        return True

    def get_member(self, key: str, member: str) -> str | None:
        return None

    def remove_member(self, key: str, *member: str) -> int:
        return 0

    def remove(self, *keys: str) -> int:
        count = 0
        for k in keys:
            if k in self._data:
                del self._data[k]
                count += 1
        return count
