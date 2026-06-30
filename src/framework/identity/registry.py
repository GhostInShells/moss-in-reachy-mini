"""person 目录索引:persons.jsonl 每行一条 PersonRef。

Storage 协议没有列目录的能力,启动时枚举"有哪些 person"必须靠这个索引。
索引只放 ``person_id`` + ``enabled``,**不放名字**——name 真相源在认知文件
``meta.md``。``enabled`` 控制这个人是否"在线"——置 False 即软删:识别层不再加载
它的样本、认知层不再注入,零文件删除、全可逆。
"""

import threading
from typing import Callable, Dict, List, Optional

from ghoshell_moss.contracts import Storage
from pydantic import BaseModel

_PERSONS = "persons"  # 解析为 persons.jsonl
_PERSONS_FILE = "persons.jsonl"


class PersonRef(BaseModel):
    """persons.jsonl 的一行:person 的"户口"。名字不在这里,见 meta.md。"""

    person_id: str
    enabled: bool = True


class PersonRegistry:
    """person_id 目录索引。``identity_storage`` 是 identity 根(``runtime/identity``)。"""

    def __init__(self, identity_storage: Storage) -> None:
        self._root = identity_storage
        self._lock = threading.Lock()
        self._cache: Optional[Dict[str, PersonRef]] = None

    def _load(self) -> Dict[str, PersonRef]:
        if self._cache is None:
            self._cache = {
                r.person_id: r for r in self._root.read_models(_PERSONS, PersonRef)
            }
        return self._cache

    def list(self, enabled_only: bool = False) -> List[PersonRef]:
        refs = list(self._load().values())
        return [r for r in refs if r.enabled] if enabled_only else refs

    def get(self, person_id: str) -> Optional[PersonRef]:
        return self._load().get(person_id)

    def add(self, ref: PersonRef) -> None:
        with self._lock:
            cache = self._load()
            cache[ref.person_id] = ref
            self._rewrite(cache)

    def set_enabled(self, person_id: str, enabled: bool) -> None:
        self._update(person_id, lambda r: r.model_copy(update={"enabled": enabled}))

    def remove(self, person_id: str) -> None:
        with self._lock:
            cache = self._load()
            cache.pop(person_id, None)
            self._rewrite(cache)

    def _update(self, person_id: str, fn: Callable[[PersonRef], PersonRef]) -> None:
        with self._lock:
            cache = self._load()
            if person_id in cache:
                cache[person_id] = fn(cache[person_id])
                self._rewrite(cache)

    def _rewrite(self, cache: Dict[str, PersonRef]) -> None:
        body = "".join(r.model_dump_json() + "\n" for r in cache.values())
        self._root.put(_PERSONS_FILE, body.encode("utf-8"))
