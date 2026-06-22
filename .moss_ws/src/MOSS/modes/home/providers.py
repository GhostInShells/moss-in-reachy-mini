# IoC Provider 声明 — 声明"这个接口由这个工厂生产"。
# 在此文件中定义 Provider 实例，Matrix 启动时自动发现并注入 IoC 容器。
#
# 显式继承全局 providers，然后追加 mode 专属的：
from MOSS.manifests.providers import *  # noqa: F403

# ReachyMini body — 家庭模式需要本体能力（动作、表情、录像等）
from moss_in_reachy_mini.audio.mixer import AudioMixerProvider
from moss_in_reachy_mini.audio.player import ReachyMiniStreamPlayerProvider
from moss_in_reachy_mini.camera.frame_source import ReachyMiniFrameSourceProvider
from moss_in_reachy_mini.moss import ReachyMiniProvider
from moss_in_reachy_mini.video.recorder_worker import VideoRecorderWorkerProvider
from moss_in_reachy_mini.vision.providers import InsightFaceBackendProvider, MediaPipeWaveBackendProvider

reachy_mini_provider = ReachyMiniProvider()
player_service_provider = ReachyMiniStreamPlayerProvider()
audio_mixer_provider = AudioMixerProvider()
frame_source_provider = ReachyMiniFrameSourceProvider()
video_recorder_worker_provider = VideoRecorderWorkerProvider()
insightface_backend_provider = InsightFaceBackendProvider()
mediapipe_wave_backend_provider = MediaPipeWaveBackendProvider()
#
# TTS 音频路径: TTS → AudioMixer → 机器人喇叭 + 录像内录音频
# 如果喇叭太响导致 ASR 回声，设置环境变量降低音量:
#   export REACHY_MINI_VOLUME=0.3
#
# 参考: moss manifests providers


# IoC Provider 声明 — 声明"这个接口由这个工厂生产"。
# 在此文件中定义 Provider 实例，Matrix 启动时自动发现并注入 IoC 容器。
from MOSS.manifests.providers import *
from moss_in_reachy_mini.audio.mixer import AudioMixerProvider
from moss_in_reachy_mini.audio.player import ReachyMiniStreamPlayerProvider
from moss_in_reachy_mini.camera.frame_source import ReachyMiniFrameSourceProvider
from moss_in_reachy_mini.moss import ReachyMiniProvider
from moss_in_reachy_mini.video.recorder_worker import VideoRecorderWorkerProvider

reachy_mini_provider = ReachyMiniProvider()
player_service_provider = ReachyMiniStreamPlayerProvider()
audio_mixer_provider = AudioMixerProvider()
video_recorder_worker_provider = VideoRecorderWorkerProvider()
frame_source_provider = ReachyMiniFrameSourceProvider()
