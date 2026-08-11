---
arguments: ''
description: 'Bumi 人形机器人躯体控制 app:HighController 运动控制、workmode 状态机、遥测、流式语音(TTS)、示教'
executable: uv
respawn: false
script: main.py
workers: 1
---

Bumi 人形机器人躯体控制 app。

提供 `bumi` 躯体控制根 channel,基于 Noetix HighController (DDS) 驱动。
开发**优先失能模式(workmode 30)调试**,按需使能验证动作;动作命令一律边沿触发 + 模式确认。

## 文档入口

- 权威开发指南: `docs/Bumi 综合使用文档.md`
- 开发工作流: `.ai_partners/features/workstreams/2026/08/bumi-app-development/`
- 音频工作流: `.ai_partners/features/workstreams/2026/08/bumi-streaming-audio/`
