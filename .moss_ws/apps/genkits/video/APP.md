---
arguments: ''
description: 基于 AI 模型的视频生成服务，支持文生视频和图生视频
executable: uv
respawn: false
script: main.py
workers: 1
---

基于 AI 模型的视频生成服务，支持文生视频和图生视频。
当前实现：豆包 Seedance 2.0 (doubao-seedance-2-0-260128)。

自带进度面板页：`http://127.0.0.1:20884/`（panel.html + SSE），供 home layout 的
genvideo pane（kind=panel, tier=float）iframe 内嵌为悬浮进度卡。
端口需与 `apps/ui/reflex/viewkit/layouts/home/app_endpoints.yaml` 保持一致；
纪律：20880 resource_server、20881 reminder、20882 email、20883 genimg、20884 genvideo 已占。
