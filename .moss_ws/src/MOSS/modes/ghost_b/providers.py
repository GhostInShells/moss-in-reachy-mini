from moss_in_reachy_mini.audio.mixer import AudioMixerProvider
from moss_in_reachy_mini.audio.player import ReachyMiniStreamPlayerProvider
from moss_in_reachy_mini.moss import ReachyMiniProvider

reachy_mini_provider = ReachyMiniProvider()
player_service_provider = ReachyMiniStreamPlayerProvider()
audio_mixer_provider = AudioMixerProvider()
