import asyncio
import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.contracts import Storage

from moss_in_reachy_mini.face_enrollment.contracts import FaceDetector, FaceStore


class FaceEnrollmentService:
    """人脸录入原子能力——不含流程编排，只暴露独立操作。

    依赖 FaceDetector + FaceStore + Storage 三个协议，不绑定具体实现。
    流程编排（多步交互、重试、超时、引导语）全部由 Ghost 通过 prompt 完成。
    """

    def __init__(
        self,
        perceiver: FaceDetector,
        face_recognizer: FaceStore,
        storage: Storage,
        logger: LoggerItf = None,
    ):
        self._perceiver = perceiver
        self._face_recognizer = face_recognizer
        self._storage = storage
        self._logger = logger or logging.getLogger("FaceEnrollmentService")

    def _user_dir(self, name: str) -> Path:
        return Path(self._storage.abspath()) / name

    async def wait_for_face(self, timeout: float = 5.0, interval: float = 0.3) -> Optional[np.ndarray]:
        """等待检测到人脸，返回 RGB 帧。超时返回 None。"""
        deadline = asyncio.get_event_loop().time() + timeout
        while asyncio.get_event_loop().time() < deadline:
            perception = self._perceiver.get_latest()
            if perception is not None and perception.image is not None and len(perception.positions) > 0:
                return perception.image
            await asyncio.sleep(interval)
        return None

    async def capture_frame(self, name: str, pose: str) -> bool:
        """采集一帧人脸图像并保存到 storage。

        :param name: 用户名
        :param pose: 姿态标识（front/left_profile/right_profile）
        :return: 是否成功
        """
        try:
            frame = await self.wait_for_face()
            if frame is None:
                self._logger.warning("capture_frame: no face detected for %s/%s", name, pose)
                return False

            user_dir = self._user_dir(name)
            user_dir.mkdir(parents=True, exist_ok=True)

            image_path = user_dir / f"{pose}.jpg"
            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(image_path), bgr)
            self._logger.info("capture_frame: saved %s for %s", pose, name)
            return True
        except Exception:
            self._logger.exception("capture_frame failed for %s/%s", name, pose)
            return False

    def train(self, name: str) -> bool:
        """从 storage 读取已保存图片，提取 embedding 并加入 FaceRecognizer。"""
        try:
            user_dir = self._user_dir(name)
            if not user_dir.exists() or not user_dir.is_dir():
                self._logger.warning("train: no images for %s", name)
                return False

            count = 0
            for suffix in ("*.jpg", "*.png", "*.jpeg"):
                for img_path in user_dir.glob(suffix):
                    try:
                        img = cv2.imread(str(img_path))
                        if img is None:
                            continue
                        embedding = self._perceiver.extract_embedding(
                            cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        )
                        if embedding is not None:
                            self._face_recognizer.add(name, embedding, save=False)
                            count += 1
                    except Exception:
                        self._logger.exception("train: error processing %s", img_path)

            if count > 0:
                self._face_recognizer.save()
                self._logger.info("train: added %d embeddings for %s", count, name)
                return True

            self._logger.warning("train: no valid embeddings for %s", name)
            return False
        except Exception:
            self._logger.exception("train failed for %s", name)
            return False

    async def verify(self, name: str, attempts: int = 5) -> bool:
        """验证能否在摄像头中识别出指定用户。"""
        for _ in range(attempts):
            await asyncio.sleep(0.5)
            perception = self._perceiver.get_latest()
            if perception is not None:
                for position in perception.positions:
                    if position.name == name:
                        return True
        return False

    def clear_enrollment(self, name: str) -> None:
        """清理用户的录入数据。"""
        try:
            import shutil
            user_dir = self._user_dir(name)
            if user_dir.exists():
                shutil.rmtree(str(user_dir))
                self._logger.info("clear_enrollment: removed %s", user_dir)
        except Exception:
            self._logger.exception("clear_enrollment failed for %s", name)

    def has_images(self, name: str) -> bool:
        """检查用户是否有已保存的图片。"""
        user_dir = self._user_dir(name)
        if not user_dir.exists():
            return False
        return any(user_dir.glob("*.jpg")) or any(user_dir.glob("*.png"))
