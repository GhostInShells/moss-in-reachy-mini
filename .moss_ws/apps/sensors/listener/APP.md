---
arguments: ''
description: 'ASR consumer — 一个进程内按 LISTENER_ROLES(默认 primary,ambient) 跑双识别 pipeline(共享一份 ECAPA 声纹)，audio → ASR (volcengine|qwen|funasr) → SpeechTopic + AudioSignal'
executable: uv
respawn: false
script: main.py
workers: 1
---

ASR consumer — audio → ASR (Volcengine cloud | on-device Qwen, via LISTENER_ASR_BACKEND) → SpeechTopic + AudioSignal