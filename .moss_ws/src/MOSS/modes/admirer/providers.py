import os
from MOSS.manifests.providers import *

if os.environ.get("MOSS_REACHY_MINI_ENABLED", "1") != "0":
    from moss_in_reachy_mini.audio.mixer import AudioMixerProvider
    from moss_in_reachy_mini.audio.player import ReachyMiniStreamPlayerProvider
    from moss_in_reachy_mini.camera.frame_source import ReachyMiniFrameSourceProvider
    from moss_in_reachy_mini.moss import ReachyMiniProvider
    from moss_in_reachy_mini.video.recorder_worker import VideoRecorderWorkerProvider
    from moss_in_reachy_mini.vision.providers import InsightFaceBackendProvider, MediaPipeWaveBackendProvider

    reachy_mini_provider = ReachyMiniProvider()
    # player_service_provider = ReachyMiniStreamPlayerProvider()
    audio_mixer_provider = AudioMixerProvider()
    frame_source_provider = ReachyMiniFrameSourceProvider()
    video_recorder_worker_provider = VideoRecorderWorkerProvider()
    insightface_backend_provider = InsightFaceBackendProvider()
    mediapipe_wave_backend_provider = MediaPipeWaveBackendProvider()
