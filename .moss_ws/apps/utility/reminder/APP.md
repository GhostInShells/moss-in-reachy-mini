---
executable: uv
script: main.py
description: 通用定时提醒基础设施，Channel 提供 add/list/cancel/ack/snooze，到期发送 ReminderSignal
respawn: true
workers: 1
---
