---
arguments: ''
description: '抖音直播 — 连接抖音直播间 WebSocket，接收弹幕/礼物/进入/关注等事件，推送给 ghost 处理'
executable: uv
respawn: false
script: main.py
workers: 1
---

抖音直播 app — 连接抖音直播间，事件通过 input signal 推送给 ghost，状态通过 channel context 暴露