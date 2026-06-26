---
arguments: ''
description: 'Local ASR consumer — audio_capture PCM → Qwen3-ASR-0.6B (on-device) → SpeechTopic + AudioSignal'
executable: uv
respawn: false
script: main.py
workers: 1
---

Local ASR consumer — audio_capture PCM → Qwen3-ASR-0.6B (on-device) → SpeechTopic + AudioSignal