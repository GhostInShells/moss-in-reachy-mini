from pathlib import Path

import cv2
from ghoshell_moss.contracts import LocalWorkspace, Storage

from framework.vision.backends import InsightFaceBackend
from framework.vision.perceiver import Perceiver
from framework.vision.recognizer import FaceRecognizer


def from_storage(face_perceiver: Perceiver, face_recognizer: FaceRecognizer, storage: Storage):
    """
    从目录批量训练已知人脸

    Args:
        face_perceiver: Perceiver 实例（用于检测+提取 embedding）
        face_recognizer: FaceRecognizer 实例（用于存储）
        storage: 数据目录，结构为：
            data_dir/
                person1/
                    image1.jpg
                    image2.jpg
                person2/
                    image1.jpg
    """
    path = storage.abspath()
    from_path(face_perceiver, face_recognizer, path)


def from_path(face_perceiver: Perceiver, face_recognizer: FaceRecognizer, path: str):
    data_path = Path(path)
    if not data_path.exists():
        print(f"Directory {path} does not exist")
        return

    for person_dir in data_path.iterdir():
        if person_dir.is_dir():
            person_name = person_dir.name
            print(f"Training {person_name}...")

            image_count = 0
            for suffix_format in ["*.jpg", "*.png", "*.jpeg"]:
                for img_path in person_dir.glob(suffix_format):
                    try:
                        img = cv2.imread(str(img_path))
                        if img is None:
                            continue

                        # InsightFace 使用 BGR，cv2.imread 返回 BGR
                        embedding = face_perceiver.extract_embedding(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                        if embedding is not None:
                            face_recognizer.add(person_name, embedding)
                            image_count += 1
                            print(f"  Added {img_path.name}")
                    except Exception as e:
                        print(f"  Error processing {img_path}: {e}")

            print(f"  Trained {image_count} images for {person_name}")

    face_recognizer.save()


def main():
    import pathlib
    ws_dir = pathlib.Path(__file__).parent.parent.joinpath(".workspace")
    ws = LocalWorkspace(str(ws_dir.absolute()))

    face_recognizer = FaceRecognizer(
        known_faces_storage=ws.configs().sub_storage("face_recognizer")
    )

    class _DummyFrameSource:
        def get_frame(self):
            return None
        def close(self):
            pass

    class _DummyGestureBackend:
        def detect(self, frame):
            return False
        def prepare_async(self):
            pass
        def close(self):
            pass

    face_backend = InsightFaceBackend(model_name="buffalo_m")
    face_perceiver = Perceiver(
        source=_DummyFrameSource(),
        recognizer=face_recognizer,
        face_backend=face_backend,
        gesture_backend=_DummyGestureBackend(),
    )

    from_storage(face_perceiver, face_recognizer, ws.runtime().sub_storage("vision").sub_storage("faces"))


if __name__ == "__main__":
    main()
