"""person_id 生成:可读 slug + 防撞短后缀。

``person_id`` 是中心主键,也是 ``identity/{person_id}/`` 的目录名。slug 让目录名
扫一眼知道是谁,后缀防同名碰撞。保留 CJK(沿用现有 faces/<人名> 的目录约定),
不为可读性引入拼音依赖。
"""

import re
import uuid

_NON_WORD = re.compile(r"[^\w]+", re.UNICODE)


def make_person_id(name: str) -> str:
    """``person_id`` = slug(name) + 4 位十六进制后缀,例如 ``陈老师_a3f8``。"""
    slug = slugify(name)
    suffix = uuid.uuid4().hex[:4]
    return f"{slug}_{suffix}" if slug else f"person_{suffix}"


def slugify(name: str) -> str:
    """ascii 转小写,非词字符转下划线;CJK 与字母数字保留(``\\w`` 含 Unicode 词字符)。"""
    collapsed = _NON_WORD.sub("_", name.strip().lower())
    return collapsed.strip("_")
