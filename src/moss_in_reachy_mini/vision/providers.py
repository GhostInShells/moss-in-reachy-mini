from ghoshell_common.contracts import LoggerItf
from ghoshell_container import IoCContainer, Provider

from framework.vision.face_backend import FaceBackend
from framework.vision.gesture_backend import GestureBackend
from framework.vision.backends import InsightFaceBackend, MediaPipeWaveBackend


class InsightFaceBackendProvider(Provider[FaceBackend]):
    def singleton(self) -> bool:
        return True

    def factory(self, con: IoCContainer) -> FaceBackend:
        logger = con.force_fetch(LoggerItf)
        return InsightFaceBackend(
            model_name="buffalo_m",
            det_thresh=0.5,
            det_size=(480, 480),
            logger=logger,
        )


class MediaPipeWaveBackendProvider(Provider[GestureBackend]):
    def singleton(self) -> bool:
        return True

    def factory(self, con: IoCContainer) -> GestureBackend:
        logger = con.force_fetch(LoggerItf)
        return MediaPipeWaveBackend(logger=logger)
