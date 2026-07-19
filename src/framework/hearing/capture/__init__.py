"""采集层【进程1】—— 纯 IO:设备/AEC/闸门 → 自描述 PCM 流。

只管电脑本地外设(议题2:设备所有权划界,瑞奇板载麦发布权归 host cell)。
落地于阶段2:gate 与现有 source 平移,macos_vpio(AEC)新增。
详见 design/capture-vpio.md。
"""
