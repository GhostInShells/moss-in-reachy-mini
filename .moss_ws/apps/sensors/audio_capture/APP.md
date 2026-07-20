---
arguments: ''
description: 'System audio capture — 恒只采 primary(议题2: ambient 归 host cell)。进程装配在 main.py, 库代码在 app 内: macOS VPIO(AEC, 默认) / miniaudio 外设直采 → audio/pcm/primary。闸门在 listener(软件静音)。'
executable: uv
respawn: false
script: main.py
workers: 1
---
