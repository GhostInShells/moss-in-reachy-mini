---
arguments: ''
description: 'ReachyMini 躯体控制 app：语音(TTS)、视觉追踪、头部运动、舞蹈、音乐播放、身体麦克风采集'
executable: uv
respawn: false
script: main.py
workers: 1
---

ReachyMini 躯体控制 app。

提供两个 channel：
- **speech**: TTS 语音输出，经 ReachyMini 硬件扬声器播放
- **reachy_mini**: 躯体控制根 channel（头部运动、天线、视觉追踪、音乐、舞蹈、录像等）
