"""Reachy Mini body app — provides the reachy_mini channel tree."""
import asyncio
import json
import logging

from ghoshell_common.contracts import Workspace
from ghoshell_moss.core.blueprint.matrix import Matrix
from reachy_mini import ReachyMini

from moss_in_reachy_mini.camera.camera_worker import CameraWorker
from moss_in_reachy_mini.camera.face_recognizer import FaceRecognizer
from moss_in_reachy_mini.camera.frame_hub import FrameHub
from moss_in_reachy_mini.components.antennas import Antennas
from moss_in_reachy_mini.components.body import Body
from moss_in_reachy_mini.components.head import Head
from moss_in_reachy_mini.components.head_tracker import HeadTracker
from moss_in_reachy_mini.moss import MossInReachyMini
from moss_in_reachy_mini.state.asleep import AsleepState
from moss_in_reachy_mini.state.boring import BoringState
from moss_in_reachy_mini.state.enrolling import EnrollingState
from moss_in_reachy_mini.state.teaching import TeachingState
from moss_in_reachy_mini.state.waken import WakenState

logger = logging.getLogger("ReachyMini")


def _load_emotions(ws: Workspace) -> dict:
    storage = ws.configs().sub_storage("reachy_mini_emotions")
    emotions = {}
    for name in storage.dir("", recursive=False):
        if name.endswith(".json"):
            emotion = name.rstrip(".json")
            params = json.loads(storage.get(name))
            emotions[emotion] = params
    return emotions


async def main(matrix: Matrix) -> None:
    ws = matrix.container.force_fetch(Workspace)

    # -- hardware --
    mini = ReachyMini()

    # -- vision pipeline --
    face_recognizer = FaceRecognizer()
    frame_hub = FrameHub(mini)
    camera_worker = CameraWorker(mini, frame_hub, face_recognizer)
    head_tracker = HeadTracker(mini, camera_worker)

    # -- emotions --
    emotions = _load_emotions(ws)

    # -- components --
    body = Body(mini, emotions)
    head = Head(mini, head_tracker, camera_worker)
    antennas = Antennas(mini)

    # -- moss (construct first, register states after to break circular dep) --
    moss = MossInReachyMini(
        mini, body, head, antennas,
        default_state="waken",
    )

    # -- states --
    face_storage = ws.runtime().sub_storage("vision").sub_storage("faces")

    head_reset_default = lambda: head.reset(idle_mode="breathing")

    states = [
        AsleepState(mini),
        WakenState(mini, head_tracker, camera_worker, moss.switch_state),
        BoringState(mini, moss.switch_state, body.emotion),
        TeachingState(mini, head_reset_fn=head_reset_default),
        EnrollingState(
            mini, camera_worker, face_recognizer, face_storage,
            moss.switch_state,
            stop_tracking_fn=head.stop_tracking_face,
            head_reset_fn=head.reset,
            start_tracking_fn=head.start_tracking_face,
        ),
    ]
    moss.register_states(*states)

    # -- bootstrap & provide --
    await moss.bootstrap()
    channel = moss.as_channel()
    await matrix.provide_channel(channel)
    logger.info("reachy_mini channel provided, waiting for shutdown")

    try:
        while True:
            await asyncio.sleep(3600)
    except asyncio.CancelledError:
        pass
    finally:
        await moss.aclose()
        logger.info("ReachyMini app shutdown complete")


if __name__ == "__main__":
    Matrix.discover().run(main)
