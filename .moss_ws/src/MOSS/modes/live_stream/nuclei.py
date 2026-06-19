"""感知核声明 — Mindflow 输入信号源的声明。

LiveSignalNucleus 监听 'live' signal，替代 app 层手动聚合循环：
- 礼物事件立即触发 (suppress=0)
- 普通事件按 snapshot_interval 攒批
- reaction_instruction 按批次内容动态选择

不导入 vision_nucleus_factory，直播模式下视觉核不活跃。
"""
from MOSS.manifests.nuclei import safety_stop_nucleus_factory
from framework.apps.live.live_signal_nucleus import LiveSignalNucleusMeta

live_nucleus = LiveSignalNucleusMeta()
