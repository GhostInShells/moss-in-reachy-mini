"""从图片目录批量录入已知人脸到 recognizer。

目录结构（子目录名 = 入库姓名）：
    data_dir/
        王世奇/
            1.jpg
            2.jpg
        Alice/
            a.png

用法:
    # 录入 faces/李滨 这一个人（传人名即可）
    python -m moss_in_reachy_mini.scripts.train_face 李滨

    # 录入整个 faces 目录（每个子文件夹一人）
    python -m moss_in_reachy_mini.scripts.train_face

    # 也可传任意目录路径
    python -m moss_in_reachy_mini.scripts.train_face /path/to/faces

backend 与 known_faces 文件由 .moss_ws/.env 的 MOSS_FACE_BACKEND 决定（insightface →
known_faces.json；yolo_mobileface → known_faces_yolo_mobileface.json），与机器人实跑一致，
保证录入的 embedding 能被认到。每张图内部自检测取最大脸，喂整张照片即可（建议单张单人）。
"""

import argparse
import logging
from pathlib import Path

import cv2
from ghoshell_moss.contracts import LocalWorkspace, Storage

from framework.vision.backends.face.factory import create_face_backend
from framework.vision.face_backend import FaceBackend
from framework.vision.recognizer import FaceRecognizer

# .moss_ws 在仓库根目录下；本文件路径为 src/moss_in_reachy_mini/scripts/train_face.py
_MOSS_WS = Path(__file__).resolve().parents[3] / ".moss_ws"

# 支持的图片后缀（小写比较，大小写不敏感）。webp 能否解码取决于 OpenCV 是否带 libwebp，
# opencv-python 官方 wheel 默认带；读不出会落到「无法读取」分支，不会崩。
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _train_person(face_backend: FaceBackend, face_recognizer: FaceRecognizer, person_name: str, person_dir: Path):
    """录入单个人:遍历 person_dir 下的图片,以 person_name 入库。"""
    print(f"Training {person_name}...")
    image_count = 0
    for img_path in sorted(person_dir.iterdir()):
        if img_path.suffix.lower() not in _IMAGE_SUFFIXES:
            continue
        try:
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"  Skipped {img_path.name}（无法读取，格式可能不支持）")
                continue

            # cv2.imread 返回 BGR；backend.extract_embedding 入参约定为 RGB。
            embedding = face_backend.extract_embedding(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if embedding is not None:
                face_recognizer.add(person_name, embedding)
                image_count += 1
                print(f"  Added {img_path.name}")
            else:
                print(f"  Skipped {img_path.name}（未检测到人脸）")
        except Exception as e:
            print(f"  Error processing {img_path}: {e}")
    print(f"  Trained {image_count} images for {person_name}")


def _has_direct_images(d: Path) -> bool:
    return any(p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES for p in d.iterdir())


def from_storage(face_backend: FaceBackend, face_recognizer: FaceRecognizer, storage: Storage):
    """从 Storage 指向的目录批量训练（见模块 docstring 的目录结构）。"""
    from_path(face_backend, face_recognizer, storage.abspath())


def from_path(face_backend: FaceBackend, face_recognizer: FaceRecognizer, path: str):
    """录入人脸。两种用法自动识别：

    - 目录里**直接是图片** → 当作单人目录，目录名即姓名（如指定 faces/李滨 只录李滨）。
    - 目录里**是一堆子文件夹** → 父目录模式，每个子文件夹各录一人（子文件夹名=姓名）。
    """
    data_path = Path(path)
    if not data_path.exists():
        print(f"Directory {path} does not exist")
        return

    if _has_direct_images(data_path):
        # 单人目录：目录名当姓名
        _train_person(face_backend, face_recognizer, data_path.name, data_path)
    else:
        # 父目录：逐个子文件夹
        for person_dir in sorted(data_path.iterdir()):
            if person_dir.is_dir():
                _train_person(face_backend, face_recognizer, person_dir.name, person_dir)

    face_recognizer.save()


def main():
    from dotenv import load_dotenv

    # 加载 .moss_ws/.env，使 MOSS_FACE_BACKEND 等环境变量生效（与机器人实跑一致）。
    load_dotenv(_MOSS_WS / ".env")

    logging.basicConfig(level=logging.INFO)
    ws = LocalWorkspace(str(_MOSS_WS))

    parser = argparse.ArgumentParser(description="从图片目录批量录入已知人脸")
    parser.add_argument(
        "target",
        nargs="?",
        default=None,
        help="人名（去 faces/<人名> 找，如 `李滨`），或一个目录路径。"
             "缺省录入整个 .moss_ws/runtime/vision/faces。",
    )
    args = parser.parse_args()

    # backend 与 known_faces 文件名由工厂按 MOSS_FACE_BACKEND 统一返回，二者配套。
    face_backend, known_faces_filename = create_face_backend(
        model_dir=ws.assets().sub_storage("vision_models").abspath(),
    )
    face_backend.prepare_async()

    face_recognizer = FaceRecognizer(
        known_faces_storage=ws.configs().sub_storage("face_recognizer"),
        known_faces_filename=known_faces_filename,
    )

    faces_root = ws.runtime().sub_storage("vision").sub_storage("faces").abspath()
    # 参数解析：缺省→整个 faces；是已存在路径→直接用；否则当人名去 faces/<人名> 找。
    if args.target is None:
        data_dir = faces_root
    elif Path(args.target).exists():
        data_dir = args.target
    else:
        candidate = Path(faces_root) / args.target
        if not candidate.exists():
            print(f"'{args.target}' 既不是路径，faces 下也没有这个人名目录：{candidate}")
            return
        data_dir = str(candidate)

    print(f"Workspace: {_MOSS_WS}")
    print(f"Backend: known_faces={known_faces_filename}")
    print(f"Data dir: {data_dir}")
    from_path(face_backend, face_recognizer, data_dir)


if __name__ == "__main__":
    main()
