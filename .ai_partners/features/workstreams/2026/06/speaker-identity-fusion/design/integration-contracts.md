# Integration Contracts

## Inputs

### From Listener

```text
UtteranceAudio
  utterance_id              # 与 SpeechTopic 同 ID（listener/main.py:234）
  monotonic start / end
  mono PCM
  sample_rate               # 16 kHz
  quality_metrics           # snr, speech_ratio, duration
```

实现：在 AudioTransport 增独立消费者，按 utterance 生命周期累积 PCM；ASR final 触发 `UtteranceAudio` 发布。不阻塞 ASR generator。

### From Spatial Listening

```text
SpatialSpeakerEvidence
  utterance_id
  active_speaker_track_id   # 可能为 None
  confidence
  ambiguous: bool           # 同方向多人/方向不稳时 True
```

`ambiguous=True` 时，本服务**不得**用原始角度强选目标；只能把 track 候选作为弱证据，靠声纹/cluster 决断或输出 unknown。

### From Encounter Identity

```text
PersonRef
EncounterBinding
IdentityEvidenceWriter      # 写入 voiceprint/cluster/spatial 证据
```

## Outputs

```text
SpeakerAttribution
  utterance_id
  speaker_id                # unknown | cluster:<encounter>:<id> | person:<id>
  speaker_name              # "" | "陈老师"
  confidence
  evidence[]
  status: unknown | probable | confirmed
```

Resolved identity 可异步。修正事件必须引用原 utterance_id：

```text
SpeakerIdentityResolved
  utterance_id
  speaker_id
  speaker_name
  confidence
  status
```

**不**就地改写已发布的 SpeechTopic；发独立事件让 Conversation/Encounter 更新。

## Listener 发布时序

两种模式，实测后选一：

1. **异步优先**：ASR final 立即发 `SpeechTopic(speaker_id=unknown)`；声纹/融合完成后发 `SpeakerIdentityResolved`。
2. **短预算等待**：ASR final 后等待很短身份预算（如 200 ms），再发带 `speaker_id` 的 SpeechTopic；超时发 unknown。

不为等声纹让每句对话明显卡顿。

## Fusion 规则（确定性，可测）

```text
evidence priority:
  user/explicit confirmation (来自 Encounter Identity)
  > voiceprint high + spatial/visual consistent
  > voiceprint high
  > spatial unique track (not ambiguous)
  > cluster continuity
  > conversational inference

ambiguous spatial + voiceprint conflict -> unknown
voiceprint below reject threshold -> unknown (不强制 top-1)
overlap/too short -> unknown
```

`SpeakerCandidate` 各分项（voice_score / doa_track_score / visual_score / context_score）→ `combined_confidence`。

## 同方向多人（重点场景规则）

`spatial ambiguous` + 多个同方向 visual track：

- 有登记声纹 → 取 voice_score 最高且超 accept threshold 者 → `person:<id>`；多个均超阈且接近 → probable，请求确认。
- 无登记 → 匿名 cluster：与当前 encounter 内已有 cluster 比对，同声 → 续 cluster，不同声 → 新 cluster。
- 声纹也分不开（重叠/过短/SNR 低）→ `unknown`。

## Ownership Rules

- VoiceprintRepository 只存经同意的 embedding。
- Encounter Identity 拥有 PersonCard 与确认状态。
- Spatial Listening 拥有 track-direction 证据。
- 本 feature 拥有 voice score 与匿名 speaker cluster。
- 任何组件**不**就地改写 SpeechTopic 历史。

## Provider Contract

```text
SpeakerEmbeddingBackend
  prepare()                         # 预加载模型，避免每 utterance 加载
  embed(samples, sample_rate) -> embedding
  close()
```

Backend 选择等 Lite benchmark 结果。服务必须支持 `unknown` 结果，**永不**强制 top-1 identification。

## VoiceprintRepository

```text
VoiceprintRepository
  enroll(person_id, utterance_audios, consent_meta) -> voiceprint_id
  remove(voiceprint_id)
  list() -> [VoiceprintProfile]
  match(embedding) -> [(voiceprint_id, person_id, score)]
```

- 多份 enrollment embedding 取均值或最高相似度。
- 保存 `consent_at` / `enrollment_device` / `quality_metrics`。
- 不保存长期原始录音。

## Tests

- 单人左/中/右 → 正确 track 关联。
- 两人不同方向轮流 → 各自 `person:<id>`。
- 同方向两人均登记 → 声纹区分（DoA 不能区分时）。
- 同方向未登记 → 匿名 cluster 连续性正确。
- 声纹低于 reject threshold → unknown。
- 声纹与 spatial 冲突 → unknown/probable，不认人。
- 异步 resolve 事件引用正确 utterance_id；已发 SpeechTopic 不被就地改写。
- 删除声纹后不再以该声纹识别。
- 服务故障不影响 ASR（注入异常，断言 ASR 不挂）。