"""听觉域 —— 四层架构 + ArbitrationPort 防腐层。

设计文档:.ai_partners/features/workstreams/2026/07/hearing-architecture/

分层(层间只经 contracts/ 通信,禁止跨层 import):

- capture/    采集层:纯 IO(设备/AEC/闸门)→ 自描述 PCM 流
- recognize/  识别层:PCM → 事实(文本/说话人/时刻),零策略
- nuclei/     感知层:Utterance 事实 → 仲裁意图声明
- policy/     策略层:人格与交互决策(数据驱动,经 ConfigStore,带评测集)★打磨区★

判断标准:换麦克风只动采集层,换 ASR 只动识别层,改一句垫话只动 policy 层数据。
"""
