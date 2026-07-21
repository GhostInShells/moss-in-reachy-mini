# Hearing Architecture Topology — 索引

本文件夹是 hearing-architecture 系统拓扑的深度文档。每篇围绕一个进程或主题，
展开所有抽象的拓扑结构、类层次、状态机、数据流和设计理由。

## 文件导航

| 文件 | 内容 |
|------|------|
| [01-overall-topology.md](01-overall-topology.md) | 整体拓扑图：三层进程 + framework 共享模块的完整数据流，四层逻辑分层与物理目录对照 |
| [02-audio-capture-process.md](02-audio-capture-process.md) | audio_capture 进程：AudioSource ABC、PCM v2 契约、VpioSource、MiniaudioMicSource、CaptureConfig |
| [03-listener-process.md](03-listener-process.md) | listener 进程：MicGate 三态机、HearingPipeline 状态机、TurnPolicy、ASR 后端、声纹归因装配 |
| [04-mindflow-hearing-nucleus.md](04-mindflow-hearing-nucleus.md) | ghost 侧 HearingNucleus：信号分发、ArbitrationPort 防腐层、ArbitrationAdapter、policy 打磨区 |
| [05-shared-modules.md](05-shared-modules.md) | 跨进程共享模块：HearingTopic、声纹归因（ECAPA + SpeakerIndex）、SourceAudioTransport、pack/unpack_chunk_v2 |
| [06-design-evolution.md](06-design-evolution.md) | 设计演进：初始四层架构 → 物理目录拆散 → 深度简化 → 语义模型升级 → 收尾，以及当前七项结构优势 |

## 阅读建议

- 先读 **01** 建立全局心智模型
- 按进程边界读 **02→03→04**，理解每一层的内部抽象
- 读 **05** 理解跨进程契约
- 最后读 **06** 理解为什么是今天这个样子
