# IoC Provider 声明 — 声明"这个接口由这个工厂生产"。
# 在此文件中定义 Provider 实例，Matrix 启动时自动发现并注入 IoC 容器。
#
# 显式继承全局 providers，然后追加 mode 专属的：
from MOSS.manifests.providers import *  # noqa: F403

from framework.audio.remote_player import RemotePlayerProvider

# 覆盖全局 player_service_provider (AudioPlayerProvider → MiniAudioStreamPlayer)。
# PatchedTTSSpeechProvider 从容器取 StreamAudioPlayer，拿到 RemotePlayer，
# TTS 合成后不再本地播放，而是通过 Zenoh "audio/pcm" 流发送到 reachy_mini app。
# player_service_provider = RemotePlayerProvider()
