---
description: 文生图——用文字 prompt 生成图片(text-to-image)
executable: uv
respawn: false
script: main.py
workers: 1
---

文生图:用文字 prompt 生成图片(text-to-image)。

自带进度面板页:`http://127.0.0.1:20883/`(panel.html + SSE),供 home layout 的
genimg pane(kind=panel, tier=float)iframe 内嵌为悬浮进度卡。
端口需与 `apps/ui/reflex/viewkit/layouts/home/app_endpoints.yaml` 保持一致;
纪律:20880 resource_server、20881 reminder、20882 email 已占。 