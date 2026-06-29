"""Face enrollment 面向目标的单测。

不验证实现细节，只验证业务行为：
- 成功路径：采集→训练→验证
- 失败路径：无人脸、无图片、验证失败
- 重试韧性：多次采集、重复训练
"""

import asyncio
import shutil
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import pytest
from numpy.typing import NDArray

from framework.vision.models import Perception, Position
from moss_in_reachy_mini.face_enrollment.contracts import FaceDetector, FaceStore
from moss_in_reachy_mini.face_enrollment.service import FaceEnrollmentService


# -- test doubles -----------------------------------------------------------

class FakeFaceDetector:
    """可控的人脸检测器——不加载 InsightFace 模型。"""

    def __init__(self):
        self._latest: Perception | None = None
        self._extract_call_count = 0
        self._extract_should_fail = False
        # 模拟真实 Perceiver：每帧 version 单调递增。
        # capture_frame 用 version > min_version 拒绝重复帧，故多帧采集需要递增。
        self._next_version = 0

    def set_perception(self, perception: Perception | None):
        if perception is not None:
            perception.version = self._next_version
            self._next_version += 1
        self._latest = perception

    def get_latest(self) -> Perception | None:
        return self._latest

    def extract_embedding(self, face_img: NDArray[np.uint8]) -> Optional[NDArray[np.float32]]:
        self._extract_call_count += 1
        if self._extract_should_fail:
            return None
        # 真实 Perceiver 对任意有效人脸图像都能提取 embedding
        return np.random.randn(512).astype(np.float32)


class FakeFaceStore:
    """内存人脸库——不依赖持久化 storage。"""

    def __init__(self):
        self.known_faces: dict[str, list[NDArray[np.float32]]] = {}
        self._save_count = 0

    def add(self, name: str, embedding: NDArray[np.float32], save: bool = True) -> None:
        if name not in self.known_faces:
            self.known_faces[name] = []
        self.known_faces[name].append(embedding)

    def save(self) -> None:
        self._save_count += 1

    def embedding_count(self, name: str) -> int:
        return len(self.known_faces.get(name, []))


class FakeStorage:
    """基于临时目录的 storage——实现 abspath() 接口。"""

    def __init__(self, root: Path):
        self._root = root

    def abspath(self) -> str:
        return str(self._root)


# -- fixtures ---------------------------------------------------------------

@pytest.fixture
def tmp_storage():
    """每次测试创建独立的临时目录，teardown 时清理。"""
    root = tempfile.mkdtemp(prefix="face_enrollment_test_")
    yield FakeStorage(Path(root))
    shutil.rmtree(root, ignore_errors=True)


@pytest.fixture
def fake_detector():
    return FakeFaceDetector()


@pytest.fixture
def fake_store():
    return FakeFaceStore()


@pytest.fixture
def service(fake_detector, fake_store, tmp_storage):
    return FaceEnrollmentService(
        perceiver=fake_detector,
        face_recognizer=fake_store,
        storage=tmp_storage,
    )


def _make_perception(image: np.ndarray, positions: list[Position] | None = None) -> Perception:
    if positions is None:
        positions = [
            Position(
                bbox=np.array([100, 100, 300, 300], dtype=np.float32),
                center=np.array([0.0, 0.0], dtype=np.float32),
                confidence=0.95,
            )
        ]
    return Perception(
        image=image,
        positions=positions,
        timestamp=0.0,
        version=0,
    )


def _dummy_image() -> np.ndarray:
    return np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)


# -- 目标 1: 成功录入新用户（完整 happy path）-------------------------------

def test_enroll_new_user_success(service, fake_detector, fake_store, tmp_storage):
    """目标：从未知用户到成功识别，整个录入链路走通。"""
    name = "Alice"

    # -- 采集阶段：模拟用户摆三个姿势，每次都能检测到人脸 --
    for pose in ["front", "left_profile", "right_profile"]:
        img = _dummy_image()
        fake_detector.set_perception(_make_perception(img))
        success = asyncio.run(service.capture_frame(name, pose))
        assert success, f"capture_frame {pose} should succeed"

        # 验证图片已写入 storage
        image_path = Path(tmp_storage.abspath()) / name / f"{pose}.jpg"
        assert image_path.exists(), f"{pose}.jpg should exist on disk"

    # -- 训练阶段：perceiver 对每张图片自动返回有效 embedding --
    success = service.train(name)
    assert success, "train should succeed with 3 valid images"
    assert fake_store.embedding_count(name) == 3, "3 embeddings should be added"
    assert fake_store._save_count >= 1, "FaceStore.save() should have been called"

    # -- 验证阶段：模拟 perciever 返回该用户的识别结果 --
    recognized_position = Position(
        bbox=np.array([100, 100, 300, 300], dtype=np.float32),
        center=np.array([0.0, 0.0], dtype=np.float32),
        confidence=0.95,
        name=name,
        is_recognized=True,
    )
    fake_detector.set_perception(
        _make_perception(_dummy_image(), positions=[recognized_position])
    )
    assert asyncio.run(service.verify(name)), "verify should recognize the user"


# -- 目标 2: 无人脸时采集失败 -----------------------------------------------

def test_capture_fails_when_no_face(service, fake_detector):
    """目标：摄像头前没人时，capture_frame 应返回失败而非崩溃。"""
    # 模拟无人脸的 perception
    no_face_perception = Perception(
        image=_dummy_image(),
        positions=[],  # 没有检测到人脸
        timestamp=0.0,
        version=0,
    )
    fake_detector.set_perception(no_face_perception)

    success = asyncio.run(service.capture_frame("Bob", "front"))
    assert not success, "capture_frame should fail when no face is detected"


# -- 目标 3: 没采集照片时训练失败 --------------------------------------------

def test_train_fails_without_images(service, tmp_storage):
    """目标：没有先 capture_frame 就直接 train，应报告失败。"""
    name = "Ghost"
    # 确保用户目录不存在
    user_dir = Path(tmp_storage.abspath()) / name
    assert not user_dir.exists()

    success = service.train(name)
    assert not success, "train should fail when no images exist"


# -- 目标 4: 验证失败（识别不出用户）------------------------------------------

def test_verify_fails_when_not_recognized(service, fake_detector):
    """目标：perceiver 检测到人脸但不是目标用户，verify 应返回失败。"""
    # 模拟检测到的是其他人
    stranger = Position(
        bbox=np.array([100, 100, 300, 300], dtype=np.float32),
        center=np.array([0.0, 0.0], dtype=np.float32),
        confidence=0.95,
        name="Stranger",
        is_recognized=True,
    )
    fake_detector.set_perception(
        _make_perception(_dummy_image(), positions=[stranger])
    )

    recognized = asyncio.run(service.verify("TargetUser"))
    assert not recognized, "verify should fail when target user is not detected"


# -- 目标 5: 已存在用户更新人脸（追加 embedding）------------------------------

def test_update_existing_user_adds_more_embeddings(
    service, fake_detector, fake_store, tmp_storage
):
    """目标：同一用户重新录入，embedding 数量应增加（不是覆盖）。"""
    name = "Alice"

    # 第一次录入: 1 张照片
    img = _dummy_image()
    fake_detector.set_perception(_make_perception(img))
    asyncio.run(service.capture_frame(name, "front"))
    service.train(name)
    first_count = fake_store.embedding_count(name)

    # 第二次录入: 追加 1 张照片（模拟更新场景）
    img2 = _dummy_image()
    fake_detector.set_perception(_make_perception(img2))
    asyncio.run(service.capture_frame(name, "front"))
    service.train(name)

    assert fake_store.embedding_count(name) > first_count, (
        "updating existing user should add more embeddings"
    )


# -- 目标 6: 清理录入数据 ---------------------------------------------------

def test_clear_enrollment_removes_images(service, fake_detector, tmp_storage):
    """目标：cancel_enrollment 应清理所有已采集但未训练的图片。"""
    name = "Charlie"
    img = _dummy_image()
    fake_detector.set_perception(_make_perception(img))
    asyncio.run(service.capture_frame(name, "front"))

    user_dir = Path(tmp_storage.abspath()) / name
    assert user_dir.exists()

    service.clear_enrollment(name)
    assert not user_dir.exists(), "user directory should be removed after clear"
