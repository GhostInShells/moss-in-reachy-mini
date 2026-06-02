---
arguments: ''
description: 'B站直播 — 通过官方直播开放平台接收弹幕/礼物/SC/舰长/进房/点赞事件，推送给 ghost 处理'
executable: uv
respawn: false
script: main.py
workers: 1
---

B站直播 app — 接入哔哩哔哩直播开放平台，事件通过 input signal 推送给 ghost，状态通过 channel context 暴露。

生产模式（BILIBILI_MODE=open_live）：用身份码接入官方 API，仅限自己直播间。
测试模式（BILIBILI_MODE=room_id）：直连 WebSocket，可监听任意直播间，用于开发调试。
