"""Face Enrollment App — 提供 face_enrollment channel，暴露原子人脸录入命令。

当前由 body/reachy_mini app 在进程内导入并挂载（共享 Perceiver 和 FaceRecognizer）。
此文件保留为未来独立进程部署的入口点，届时需通过 IoC 容器获取依赖。
"""

import asyncio
import logging
from pathlib import Path

from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.contracts.workspace import Workspace
from ghoshell_moss.core.blueprint.matrix import Matrix
from reachy_mini import ReachyMini

from framework.vision.perceiver import Perceiver
from framework.vision.recognizer import FaceRecognizer
from moss_in_reachy_mini.camera.frame_source import ReachyFrameSource
from moss_in_reachy_mini.face_enrollment import FaceEnrollmentService, face_enrollment_chan


async def main(matrix: Matrix) -> None:
    ws = matrix.container.force_fetch(Workspace)
    logger = matrix.container.force_fetch(LoggerItf)

    mini = matrix.container.force_fetch(ReachyMini)
    face_recognizer = FaceRecognizer(
        known_faces_storage=ws.configs().sub_storage("face_recognizer"),
    )
    frame_source = ReachyFrameSource(mini)
    face_perceiver = Perceiver(source=frame_source, recognizer=face_recognizer, logger=logger)
    face_storage = ws.runtime().sub_storage("vision").sub_storage("faces")

    service = FaceEnrollmentService(
        perceiver=face_perceiver,
        face_recognizer=face_recognizer,
        storage=face_storage,
        logger=logger,
    )

    # 将 service 注册到 IoC 容器，channel 命令通过 CommandUtil.get_contract 获取
    matrix.container.bind(FaceEnrollmentService, service)

    await matrix.provide_channel(face_enrollment_chan)
    logger.info("face_enrollment channel provided, waiting for shutdown")

    try:
        while True:
            await asyncio.sleep(3600)
    except asyncio.CancelledError:
        pass
    finally:
        logger.info("Face Enrollment App shutdown complete")


if __name__ == "__main__":
    Matrix.discover().run(main)
