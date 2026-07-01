---
arguments: ''
description: 'ASR consumer — audio → ASR (Volcengine cloud | on-device Qwen, via LISTENER_ASR_BACKEND) → SpeechTopic + AudioSignal'
executable: uv
respawn: false
script: main.py
workers: 1
---

ASR consumer — audio → ASR (Volcengine cloud | on-device Qwen, via LISTENER_ASR_BACKEND) → SpeechTopic + AudioSignal