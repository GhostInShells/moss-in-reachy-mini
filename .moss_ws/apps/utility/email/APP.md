---
description: IMAP/SMTP 邮箱:收件箱面板 + AI 收发命令(list/read/send/refresh)+ 新邮低优 Signal
executable: uv
respawn: true
script: main.py
workers: 1
---

IMAP/SMTP 邮箱 app。收件箱面板(含扫码配置页)自带于 http://0.0.0.0:20882/,
reflex HomeLayout 以 iframe 内嵌(kind="panel");查邮件/发邮件走 apps.email 命令;
IMAP 每 60s 轮询,新邮件发 Priority.INFO Signal。
