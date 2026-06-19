---
arguments: ''
description: '直播间切换面板 — 选择平台和房间号，通过 signal 通知 ghost 启动对应直播 app'
executable: uv
respawn: false
script: main.py
workers: 1
---

直播间切换面板 app — 提供 Web UI 选择平台（抖音/B站）和房间号，提交通知 ghost 启动对应直播 app。
