---
arguments: ''
description: '语音识别'
executable: uv
respawn: false
script: main.py
workers: 1
---

ASR consumer — audio → ASR (Volcengine cloud | FunASR LAN, via `listener.yml asr_backend`) → SpeechTopic + HearingSignal