---
arguments: ''
description: 'B站直播（双 Ghost 恋爱秀）— 弹幕军师团模式：智能过滤、去重聚合、军师团报告格式'
executable: uv
respawn: false
script: main.py
workers: 1
---

B站直播双 Ghost 恋爱秀 app — 与 bilibili_live 共用核心采集库，聚合层引入 DanmuFilter（advisor 模式），
输出「军师团意见」格式。供铁头（Ghost A）的 LLM 消费。
