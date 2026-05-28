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
from moss_in_reachy_mini.audio.player import ReachyMiniStreamPlayer
from moss_in_reachy_mini.camera.camera_worker import CameraWorker
from moss_in_reachy_mini.camera.face_recognizer import FaceRecognizer
from moss_in_reachy_mini.camera.frame_hub import FrameHub
from moss_in_reachy_mini.components.antennas import Antennas
from moss_in_reachy_mini.components.body import Body
from moss_in_reachy_mini.components.head import Head
from moss_in_reachy_mini.components.head_tracker import HeadTracker
from moss_in_reachy_mini.components.music import Music
from moss_in_reachy_mini.components.sound import Sound
from moss_in_reachy_mini.components.vision import Vision
from moss_in_reachy_mini.moss import MossInReachyMini
from moss_in_reachy_mini.state.asleep import AsleepState
from moss_in_reachy_mini.state.boring import BoringState
from moss_in_reachy_mini.state.enrolling import EnrollingState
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
    mini = ReachyMini()

    # -- vision pipeline --
    face_recognizer = FaceRecognizer(
        known_faces_storage=ws.configs().sub_storage("face_recognizer"),
    )
    frame_hub = FrameHub(mini)
    camera_worker = CameraWorker(mini, frame_hub, face_recognizer)
    head_tracker = HeadTracker(mini, camera_worker)

    # -- emotions --
    emotions = _load_emotions(ws)

    # -- components --
    body = Body(mini, emotions)
    head = Head(mini, head_tracker, camera_worker)
    antennas = Antennas(mini)

    # -- audio pipeline --
    mixer = AudioMixer(mini, logger=logger)
    player = ReachyMiniAudioFilePlayer(mini)
    player._mixer = mixer

    # -- sound --
    sound_storage = ws.assets().sub_storage("audio")
    sound = Sound(mini, player, mixer, sound_storage)

    # -- music --
    music_cache_dir = ws.runtime().sub_storage("music_cache").abspath()
    music = Music(sound, mini, music_cache_dir, emotions=emotions, body=body, logger=logger)

    # -- enrolling (created before waken so waken can hold a reference) --
    face_storage = ws.runtime().sub_storage("vision").sub_storage("faces")

    async def _enrolling_speak(text: str):
        """Push TTS text through MOSS Speech contract (replaces old EventBus CTML <say>)."""
        from ghoshell_moss.contracts.speech import Speech
        try:
            speech = matrix.container.force_fetch(Speech)
            stream = speech.new_stream()
            stream.feed(text, complete=True)
            await stream.say()
        except Exception:
            logger.info("Enrolling TTS (speech unavailable): %s", text)

    enrolling = EnrollingState(
        mini, camera_worker, face_recognizer, face_storage,
        stop_tracking_fn=head.stop_tracking_face,
        head_reset_fn=head.reset,
        start_tracking_fn=head.start_tracking_face,
        speak_fn=_enrolling_speak,
        logger=logger,
    )

    # -- states (music must be created before waken) --
    waken = WakenState(mini, head_tracker, camera_worker, body, head, antennas, music=music, enrolling=enrolling, logger=logger)
    boring = BoringState(mini, logger=logger)
    asleep = AsleepState(mini, logger=logger)

    # -- vision --
    vision_storage = ws.runtime().sub_storage("vision")
    appearance_img = Image.open(io.BytesIO(ws.assets().get("appearance.png")))
    vision = Vision(camera_worker, vision_storage, appearance_img, logger=logger)

    # -- channel assembly --
    moss = MossInReachyMini(
        mini, head,
        waken, boring, asleep, enrolling,
        sound=sound,
        vision=vision,
        music=music,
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
        await moss.aclose()
        logger.info("ReachyMini app shutdown complete")


if __name__ == "__main__":
    Matrix.discover().run(main)
