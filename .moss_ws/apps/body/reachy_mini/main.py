"""Reachy Mini body app — provides the reachy_mini channel tree."""
import asyncio
import io
import json
import logging
from pathlib import Path

from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.contracts.workspace import Workspace
from ghoshell_moss.core.blueprint.matrix import Matrix
from PIL import Image
from reachy_mini import ReachyMini

from moss_in_reachy_mini.audio.file_player import ReachyMiniAudioFilePlayer
from moss_in_reachy_mini.audio.mixer import AudioMixer
from framework.vision.perceiver import Perceiver
from framework.vision.recognizer import FaceRecognizer
from framework.vision.frame_source import FrameSource
from moss_in_reachy_mini.components.antennas import Antennas
from moss_in_reachy_mini.components.body import Body
from moss_in_reachy_mini.components.head import Head
from moss_in_reachy_mini.components.head_tracker import HeadTracker
from moss_in_reachy_mini.components.music import Music
from moss_in_reachy_mini.components.sound import Sound
from moss_in_reachy_mini.components.vision import Vision
from moss_in_reachy_mini.face_enrollment import FaceEnrollmentService
from moss_in_reachy_mini.moss import MossInReachyMini
from moss_in_reachy_mini.video.recorder_channel import VideoRecorder
from moss_in_reachy_mini.video.recorder_worker import VideoRecorderWorker
from moss_in_reachy_mini.state.asleep import AsleepState
from moss_in_reachy_mini.state.boring import BoringState
from moss_in_reachy_mini.state.face_enrollment import FaceEnrollmentState
from moss_in_reachy_mini.state.waken import WakenState


def _load_emotions(ws: Workspace) -> dict:
    storage = ws.configs().sub_storage("reachy_mini_emotions")
    emotions = {}
    root = Path(storage.abspath())
    if root.is_dir():
        for path in root.iterdir():
            name = path.name
            if name.endswith(".json"):
                emotion = name.rstrip(".json")
                params = json.loads(storage.get(name))
                emotions[emotion] = params
    return emotions


async def main(matrix: Matrix) -> None:
    ws = matrix.container.force_fetch(Workspace)
    logger = matrix.container.force_fetch(LoggerItf)

    # -- hardware --
    mini = matrix.container.force_fetch(ReachyMini)

    # -- vision pipeline --
    face_recognizer = FaceRecognizer(
        known_faces_storage=ws.configs().sub_storage("face_recognizer"),
    )
    frame_source = matrix.container.force_fetch(FrameSource)
    face_perceiver = Perceiver(source=frame_source, recognizer=face_recognizer, logger=logger)
    face_perceiver.start()
    head_tracker = HeadTracker(mini, face_perceiver, logger=logger)

    # -- emotions --
    emotions = _load_emotions(ws)

    # -- components --
    body = Body(mini, emotions)
    head = Head(mini, head_tracker, face_perceiver, logger=logger)
    antennas = Antennas(mini)

    # -- audio pipeline --
    # AudioMixer is the single choke point for all audio output. Start it
    # explicitly during app init so the GStreamer playback pipeline is fully
    # initialised before any TTS or sound-file push arrives.
    mixer = matrix.container.force_fetch(AudioMixer)
    player = ReachyMiniAudioFilePlayer(mini, mixer=mixer, logger=logger)

    # -- sound --
    sound_storage = ws.assets().sub_storage("audio")
    sound = Sound(mini, player, mixer, sound_storage)

    # -- music --
    music_cache_dir = ws.runtime().sub_storage("music_cache").abspath()
    music = Music(sound, mini, music_cache_dir, body=body, head=head, antennas=antennas, logger=logger)

    # -- states --
    waken = WakenState(mini, head_tracker, face_perceiver, body, head, antennas, music=music, logger=logger)
    boring = BoringState(mini, face_perceiver, logger=logger)
    asleep = AsleepState(mini, face_perceiver, logger=logger)

    face_storage = ws.runtime().sub_storage("vision").sub_storage("faces")

    # -- face enrollment --
    face_enrollment_service = FaceEnrollmentService(
        perceiver=face_perceiver,
        face_recognizer=face_recognizer,
        storage=face_storage,
        logger=logger,
    )
    matrix.container.bind(FaceEnrollmentService, face_enrollment_service)

    face_enrollment_state = FaceEnrollmentState(face_enrollment_service, logger=logger)

    # -- vision --
    vision_storage = ws.runtime().sub_storage("vision")
    appearance_img = Image.open(io.BytesIO(ws.assets().get("appearance.png")))
    vision = Vision(face_perceiver, vision_storage, appearance_img, logger=logger)

    # -- video recorder --
    recorder_worker = matrix.container.force_fetch(VideoRecorderWorker)
    video_recorder = VideoRecorder(recorder_worker)

    # -- channel assembly --
    moss = MossInReachyMini(
        mini, head,
        waken, boring, asleep,
        face_enrollment=face_enrollment_state,
        sound=sound,
        vision=vision,
        music=music,
        video_recorder=video_recorder,
    )

    channel = moss.as_channel()
    await matrix.provide_channel(channel)
    logger.info("reachy_mini channel provided, waiting for shutdown")

    try:
        while True:
            await asyncio.sleep(3600)
    except asyncio.CancelledError:
        pass
    finally:
        face_perceiver.stop()
        await moss.aclose()
        logger.info("ReachyMini app shutdown complete")


if __name__ == "__main__":
    Matrix.discover().run(main)
