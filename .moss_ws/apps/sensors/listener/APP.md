---
arguments: ''
description: 'ASR consumer — 一个进程内按 listener.yml ambient_channel 跑识别 pipeline(共享一份 ECAPA 声纹)，audio → ASR (volcengine|funasr) → SpeechTopic + UtteranceSignal'
executable: uv
respawn: false
script: main.py
workers: 1
---

ASR consumer — audio → ASR (Volcengine cloud | FunASR LAN, via `listener.yml asr_backend`) → SpeechTopic + UtteranceSignal