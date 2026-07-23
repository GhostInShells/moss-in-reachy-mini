"""identity 模块的数据模型。

认知层(ProfileMeta/Relation/Profile)走 pydantic,因为要经 Storage.read_model /
write_model 以 frontmatter(YAML 头 + 正文)持久化。Encounter 是纯内存临时记忆,
用 dataclass。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from pydantic import BaseModel, Field


class Relation(BaseModel):
    """一条人际关系,指向另一个 person_id。"""

    person_id: str
    relation: str


class ProfileMeta(BaseModel):
    """meta.md 的 YAML 头:只放需要结构化查询的认知字段。

    自由文本认知在正文(body),不进这里。``face`` / ``voice`` 标记该 person 是否
    已有对应识别手段的样本。``name`` 是身份真相源——就在这里(认知文件),
    ``persons.jsonl`` 只留 ``person_id`` + ``enabled``。
    """

    name: Optional[str] = None
    aliases: List[str] = Field(default_factory=list)
    relations: List[Relation] = Field(default_factory=list)
    face: bool = False
    face_id: Optional[str] = None
    voice: bool = False
    updated: Optional[str] = None


@dataclass
class Profile:
    """认知层一个 person 的完整快照:YAML 头 + 正文。"""

    person_id: str
    meta: ProfileMeta
    body: str = ""


@dataclass
class Encounter:
    """没录入的人:运行时按 track_id 临时记忆,track 离开即清,不落盘、不建目录。"""

    track_id: str
    name: Optional[str] = None
    facts: List[str] = field(default_factory=list)
