"""离线只建人:分配 person_id + 写 meta.md,不碰人脸/声纹。

与 ``enroll_voice.py`` / ``train_face.py`` 对称——那两个连带录入识别样本,这个只在
认知层"立户":生成 ``person_id``、写进 ``persons.jsonl`` 索引、落一份 ``meta.md``
(只有姓名,``face``/``voice`` 都留 False)。识别手段以后用 enroll_voice / train_face
补,同名会通过 ``find_by_name`` 落到同一个 person_id。

除认知外,顺带把这个人的空目录骨架铺好(``faces/`` ``voice/`` ``embeddings/``),
让 enroll_voice / train_face 直接往里写,不必等它们惰性建。

不加载任何模型,毫秒级。语义是**强制新建**:每次都分配一个全新 person_id,不查重名——
同名两个人也能各自立户(person_id 才是身份句柄,姓名不是主键)。

用法:
    python -m moss_in_reachy_mini.scripts.create_identity 李滨
    python -m moss_in_reachy_mini.scripts.create_identity 李滨 王芳 陈老师   # 一次建多个
    python -m moss_in_reachy_mini.scripts.create_identity                    # 不带名字则交互询问
"""

import argparse
import logging
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from ghoshell_moss.contracts import LocalWorkspace, Storage

from framework.identity import PersonRegistry, ProfileStore
from framework.identity.models import ProfileMeta
from framework.identity.person_id import make_person_id
from framework.identity.registry import PersonRef

# .moss_ws 在仓库根目录下;本文件路径为 src/moss_in_reachy_mini/scripts/create_identity.py
_MOSS_WS = Path(__file__).resolve().parents[3] / ".moss_ws"

# 一个人的目录骨架:认知 + 三类识别数据落点。json 文件由 enroll_voice / train_face
# 首次录入时写,这里只把空目录铺好(与既有 person 的结构对齐)。
_PERSON_DIRS = ("profiles", "faces", "voice", "embeddings")


def _create_person(registry: PersonRegistry, profiles: ProfileStore, identity_storage: Storage, name: str) -> str:
    """强制新建一个人:全新 person_id + registry 立户 + 写 meta.md + 铺空目录骨架。返回 person_id。"""
    pid = make_person_id(name)
    registry.add(PersonRef(person_id=pid))
    profiles.create(pid, ProfileMeta(name=name), "")
    person_storage = identity_storage.sub_storage(pid)
    for sub in _PERSON_DIRS:
        Path(person_storage.sub_storage(sub).abspath()).mkdir(parents=True, exist_ok=True)
    return pid


def main() -> None:
    load_dotenv(_MOSS_WS / ".env")
    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="离线只建人(不录人脸/声纹)")
    parser.add_argument("names", nargs="*", default=None, help="要建立的人名(可多个;缺省交互询问)")
    args = parser.parse_args()

    names: List[str] = [n.strip() for n in (args.names or []) if n.strip()]
    if not names:
        entered = input("要建立谁?请输入姓名:").strip()
        if not entered:
            print("没有姓名,取消。")
            return
        names = [entered]

    ws = LocalWorkspace(str(_MOSS_WS))
    identity_storage: Storage = ws.runtime().sub_storage("identity")
    registry = PersonRegistry(identity_storage)
    profiles = ProfileStore(identity_storage)

    print(f"Workspace: {_MOSS_WS}")
    for name in names:
        pid = _create_person(registry, profiles, identity_storage, name)
        print(f"  ✓ 已建立「{name}」(person_id={pid});人脸/声纹待补")


if __name__ == "__main__":
    main()
