# Speaker Identity Fusion Design

## Documents

- `integration-contracts.md` — 与 Spatial Listening / Encounter Identity / Listener 的集成契约

## Spec Status

- **Phase 0**（评测）：可与 `spatial-listening` Phase 0/1 并行启动，不阻塞。
- 模型/provider 选择：在 Lite 音频样本测得前保持开放。
- Phase 1+ 实现：在 Spatial Listening 与 Encounter Identity 的依赖契约可用后开始（见 integration-contracts.md）。

## 模块落点

```text
src/moss_in_reachy_mini/speaker/
  contracts.py          # UtteranceAudio / VoiceprintProfile / SpeakerCandidate / SpeakerAttribution
  utterance_buffer.py   # 按 utterance_id 累积 PCM（Transport 独立消费者）
  embedding.py          # SpeakerEmbeddingBackend 协议 + 本地 backend 适配
  voiceprint_repo.py    # VoiceprintRepository（登记/删除/比对，含 consent 元数据）
  cluster.py            # 匿名 speaker cluster（encounter 内）
  service.py            # SpeakerIdentityService（融合 + 异步 resolve）
```

Listener 侧改动：在 `_audio_generator()` 之外增加一个 Transport 消费者累积 utterance buffer，不阻塞 ASR generator。

## 依赖前置

- `spatial-listening`：`SpatialAudioObservation` + `active_speaker_track_id`（含 `ambiguous`）。
- `conversational-person-acquaintance`：PersonCard / EncounterBinding / IdentityEvidenceWriter。
- Listener：`utterance_id` 已有；需新增 utterance buffer 与 final 时机钩子。

Phase 0 评测不需要以上依赖全部就绪——可在 Mac 本地麦克风 + 录制的 utterance 上跑。