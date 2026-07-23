"""从统一身份库的人脸图片重建 embedding（按 person_id）。

数据源是 ``identity/{person_id}/faces/`` 下的图片，姓名取该人 ``meta.md`` 的 name。
backend 与 embeddings 文件由 .moss_ws/.env 的 MOSS_FACE_BACKEND 决定（insightface →
known_faces.json；yolo_mobileface → known_faces_yolo_mobileface.json），与机器人实跑一致，
保证录入的 embedding 能被认到。

用法:
    # 重建某个人（按姓名）的 embedding
    python -m scripts.train_face 李滨

    # 重建库里所有人的 embedding
    python -m scripts.train_face

    # 从任意目录录入新人（目录名 = 姓名，增量平均，不清空）
    python -m scripts.train_face /path/to/某人

「重建」语义:对有图的人，先清掉旧 embedding 再逐张重录，避免增量平均下的样本漂移、
并支持切 backend 重算。faces/ 为空的人跳过（保留既有 embedding，不会误删）。
每张图内部自检测取最大脸，喂整张照片即可（建议单张单人）。
"""

import argparse
import logging
from pathlib import Path
from typing import List, Optional

import cv2
from ghoshell_moss.contracts import LocalWorkspace, Storage

from framework.identity import IdentityService, PersonRegistry, ProfileStore
from backends.face.factory import create_face_backend
from face_backend import FaceBackend
from gallery.anonymous_face_matcher import AnonymousFaceMatcher

_MOSS_WS = Path(__file__).resolve().parents[4]

# 支持的图片后缀（小写比较，大小写不敏感）。webp 能否解码取决于 OpenCV 是否带 libwebp，
# opencv-python 官方 wheel 默认带；读不出会落到「无法读取」分支，不会崩。
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _collect_images(d: Path) -> List[Path]:
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES)


def _enroll_images(
    face_backend: FaceBackend,
    identity: IdentityService,
    matcher: AnonymousFaceMatcher,
    name: str,
    person_id: Optional[str],
    images: List[Path],
) -> Optional[str]:
    """逐张抽特征并 enroll 到 identity + gallery；返回最终 person_id。"""
    pid = person_id
    count = 0
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  Skipped {img_path.name}（无法读取，格式可能不支持）")
            continue
        embedding = face_backend.extract_embedding(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if embedding is None:
            print(f"  Skipped {img_path.name}（未检测到人脸）")
            continue
        pid = identity.enroll_person(name, embedding, person_id=pid)
        # 把新的 embedding 录入 gallery（会匹配已有 face_id 或创建新的）
        face_id = matcher.match(embedding)
        if face_id is not None and face_id not in matcher._bound:
            matcher.bind(face_id)
        count += 1
        print(f"  Added {img_path.name}")
    matcher.flush()
    print(f"  Enrolled {count} images for {name} (person_id={pid})")
    return pid


def _rebuild_person(
    face_backend: FaceBackend,
    identity: IdentityService,
    matcher: AnonymousFaceMatcher,
    name: str,
    person_id: str,
    faces_dir: Path,
) -> None:
    """重建单人：逐张重录。"""
    images = _collect_images(faces_dir)
    if not images:
        print(f"Skip {name} (person_id={person_id}): {faces_dir} 下无图片，保留既有 embedding")
        return
    print(f"Rebuilding {name} (person_id={person_id}) from {len(images)} images...")
    _enroll_images(face_backend, identity, gallery, name, person_id, images)


def main():
    from dotenv import load_dotenv

    # 加载 .moss_ws/.env，使 MOSS_FACE_BACKEND 等环境变量生效（与机器人实跑一致）。
    load_dotenv(_MOSS_WS / ".env")

    logging.basicConfig(level=logging.INFO)
    ws = LocalWorkspace(str(_MOSS_WS))

    parser = argparse.ArgumentParser(description="从统一身份库重建人脸 embedding")
    parser.add_argument(
        "target",
        nargs="?",
        default=None,
        help="人名（重建该人）、或一个目录路径（录入新人，目录名=姓名）。"
             "缺省重建身份库里所有人。",
    )
    args = parser.parse_args()

    # backend 与 embeddings 文件名由工厂按 MOSS_FACE_BACKEND 统一返回，二者配套。
    face_backend, known_faces_filename = create_face_backend(
        model_dir=ws.runtime().sub_storage("models").sub_storage("vision").abspath(),
    )
    face_backend.prepare_async()

    identity_storage: Storage = ws.runtime().sub_storage("identity")
    registry = PersonRegistry(identity_storage)
    profile_store = ProfileStore(identity_storage)
    identity = IdentityService(profile_store, registry=registry)

    matcher = AnonymousFaceMatcher(
        storage_dir=ws.runtime().sub_storage("face_gallery").abspath(),
        backend_filename=known_faces_filename,
    )

    print(f"Workspace: {_MOSS_WS}")
    print(f"Backend: embeddings={known_faces_filename}")

    def faces_dir(pid: str) -> Path:
        return Path(identity_storage.sub_storage(pid).sub_storage("faces").abspath())

    def name_of(pid: str) -> str:
        prof = profile_store.load(pid)
        return prof.meta.name if prof is not None and prof.meta.name else pid

    # 显式目录：录入新人（增量平均，不清空）。
    if args.target is not None and Path(args.target).exists():
        data_path = Path(args.target)
        direct = _collect_images(data_path)
        if direct:
            _enroll_images(face_backend, identity, matcher, data_path.name, None, direct)
        else:
            for person_dir in sorted(p for p in data_path.iterdir() if p.is_dir()):
                imgs = _collect_images(person_dir)
                if imgs:
                    _enroll_images(face_backend, identity, matcher, person_dir.name, None, imgs)
        return

    # 人名：重建单人。
    if args.target is not None:
        pid = identity.find_by_name(args.target)
        if pid is None:
            print(f"'{args.target}' 不在身份库中（按姓名没找到 person_id）")
            return
        _rebuild_person(face_backend, identity, matcher, args.target, pid, faces_dir(pid))
        return

    # 缺省：重建库里所有人。
    refs = registry.list()
    if not refs:
        print("身份库为空（persons.jsonl 无记录）")
        return
    for ref in refs:
        _rebuild_person(
            face_backend, identity, matcher,
            name_of(ref.person_id), ref.person_id, faces_dir(ref.person_id),
        )


if __name__ == "__main__":
    main()
