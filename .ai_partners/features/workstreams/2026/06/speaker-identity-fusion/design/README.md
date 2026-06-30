# Speaker Identity Fusion Design

> 设计以 `../FEATURE.md`（2026-06-30 简化版）为准。本目录是它的补充，不复述。

## Documents

- `phase0_benchmark/` — Phase 0 声纹模型评测脚本与报告（ECAPA-TDNN 延迟/内存/区分度、阈值校准）。

## Spec Status

- **Phase 0（评测）✅ 完成**：见 `phase0_benchmark/REPORT*.md`。结论已回写 FEATURE.md。
- **Phase 1（集成到 Listener）**：下一步。无外部依赖前置——简化设计已砍掉对 spatial-listening / encounter-identity 的依赖。
- 模型/provider：Phase 0 选定 SpeechBrain ECAPA-TDNN（192 维），backend 仍以协议形式保留可替换性。

## 模块落点

```text
src/framework/speaker/          ← 与 ReachyMini 硬件无关
├── contracts.py               # 数据模型（UtteranceAudio, SpeakerAttribution...）
├── embedding.py               # SpeakerEmbeddingBackend 协议 + SpeechBrain 实现
├── voiceprint_repo.py         # 声纹登记/删除/比对 + consent
├── speaker_index.py           # session 内匿名 cluster + 已登记匹配
└── service.py                 # SpeakerIdentityService（薄聚合层）
```

## Listener 侧集成

- 注入点：`RecognitionCallback.save_batch(rec, audio)`（`src/framework/listener/async_volcengine_bm.py:316`）——切句完成那刻文本与整段 utterance PCM 同时到齐，同步算 embedding 即可，无需独立 Transport 消费者、无需异步修正。
- 下游类型是 `framework.listener` 的 `Recognition`，**当前无** `speaker_id`/`speaker_name` 字段，Phase 1 需新增。
- **硬要求（Phase 0 实测）**：embedding 前必须对 utterance 做静音/能量裁剪并设最短时长门，否则 5s VAD 窗里的静音会把 embedding 拖向噪声、同人/异人余弦不可分（对应 Acceptance #5 的 `unknown`）。
