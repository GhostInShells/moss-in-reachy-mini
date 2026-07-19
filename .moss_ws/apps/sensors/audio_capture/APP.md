---
arguments: ''
description: 'System audio capture — 恒只采 primary(议题2: ambient 归 host cell)。进程装配在 main.py, 库代码在 framework.hearing.capture: macOS VPIO(AEC, 默认) / miniaudio 外设直采 + 源头闸门 → audio/pcm/primary。'
executable: uv
respawn: false
script: main.py
workers: 1
---
