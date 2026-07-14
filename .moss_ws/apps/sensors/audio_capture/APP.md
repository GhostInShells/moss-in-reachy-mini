---
arguments: ''
description: 'System audio capture — 一个进程内按 AUDIO_CAPTURE_ROLES(默认 primary,ambient) 跑多条采集 pipeline，各自 miniaudio/Reachy WebRTC 源 → audio/pcm/{role}。'
executable: uv
respawn: false
script: main.py
workers: 1
---
