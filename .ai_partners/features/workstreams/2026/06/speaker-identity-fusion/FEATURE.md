---
created: 2026-06-19
depends: []
description: VAD 切句后 ASR 与声纹 embedding 并行推理，SpeechTopic 直接携带正确的 speaker_id 与 speaker_name，无需异步修正。
milestone: null
priority: P1
status: completed
status_note: Phase 1 跑通并真机验证;持久识别(person:)交给 unified-identity Phase 3
title: Speaker Identity Fusion
updated: '2026-06-30'
---

# Speaker Identity Fusion

## 目标

让 Lynn 知道每句话是谁说的，维持多人轮流发言时各自的上下文。

## 为什么现在做

当前 Listener（火山）和 Qwen Listener 把所有 ASR 结果发布为 `speaker_id="human"`、`speaker_name="User"`。单人对话够用，但 Show、展会、多人交流会丢失最关键信息：刚才是谁说的。

## 简化设计（2026-06-30）

经过讨论，砍掉原方案中的多证据融合、异步修正、DoA/视觉/Encounter 依赖，简化为一条线：

```
PCM → VAD 切出一句话的音频
                │
        ┌───────┴───────┐
        ▼               ▼
      ASR            声纹 embedding
     (文本)        (ECAPA-TDNN, 192维)
        │               │
        │               ▼
        │         SpeakerIndex.match()
        │           · 同一个人？→ 复用 cluster
        │           · 新人？→ 新 cluster
        │           · 匹配已登记？→ 给名字
        │               │
        └───────┬───────┘
                ▼
         SpeechTopic(
           text="你好我叫张伟",
           speaker_id="cluster:enc_01:03" | "person:zhangwei",
           speaker_name="" | "张伟"
         )
```

**关键约束**：假设同一时刻只有一个人说话（重叠不在 MVP）。在此前提下，VAD 切出的每段 utterance 就是单个人的音频，声纹 embedding 直接可用。

### 为什么不做多证据融合

- DoA：四麦线阵同方向多人时输出 `ambiguous`，分不开。且 ReSpeaker 只在 Lite USB 直连下可用，WiFi 不可用。
- 视觉 track：多人场景下脸和声音的对应本身就是难题，不能作为声纹的前置依赖。
- Encounter Identity：尚未实现，不应阻塞本 feature。

**声纹是唯一必须的能力。** 没有声纹，其他证据加起来也分不清同方向的两个人。有空间信息是锦上添花，无空间信息靠声纹也能工作。

### 为什么不需要异步修正

声纹 embedding 提取（SpeechBrain ECAPA-TDNN）在 Mac Apple Silicon 上几十毫秒即可完成，远快于 ASR（几百毫秒往上）。SpeechTopic 等两边都齐了再发，不引入额外延迟。

## Scope

| 能力 | 回答 | 输出 |
|------|------|------|
| 声纹聚类 diarization | 哪些片段属同一人 | `cluster:<session>:<id>` |
| 声纹识别 identification | 这段声音是否属已登记者 | `person:<id>` + score |

## 模块落点

```text
src/framework/speaker/          ← 与 ReachyMini 硬件无关
├── contracts.py               # 数据模型（UtteranceAudio, SpeakerAttribution...）
├── embedding.py               # SpeakerEmbeddingBackend 协议 + SpeechBrain 实现
├── voiceprint_repo.py         # 声纹登记/删除/比对 + consent
├── speaker_index.py           # session 内匿名 cluster + 已登记匹配
└── service.py                 # SpeakerIdentityService（薄聚合层）
```

## SpeakerIndex 核心逻辑

```python
class SpeakerIndex:
    """session 内的说话人索引。不持久化，每次 encounter 重建。"""
    
    def match(self, embedding, voiceprint_repo) -> tuple[str, str]:
        """
        1. 和当前 session 已有的 cluster 比余弦相似度
           - > CLUSTER_THRESHOLD → 同一个人，复用 cluster_id
           - ≤ CLUSTER_THRESHOLD → 新人
        2. 和已登记声纹库比
           - > VERIFY_THRESHOLD → 给出 person_id 和 display_name
           - ≤ VERIFY_THRESHOLD → 保持匿名 cluster
        """
    
    def add_cluster(self, cluster_id, embedding) -> None:
        """新说话人加入索引"""
    
    def merge_clusters(self, c1, c2) -> None:
        """用户确认两个 cluster 是同一人时合并"""
```

## Delivery Phases

### Phase 0：声纹模型评测 ✅（2026-06-30 完成）

脚本与报告见 `design/phase0_benchmark/`（音频样本与模型权重不入库，见该目录 `.gitignore`；克隆者跑默认 `benchmark.py` 会自动用 macOS `say` 造合成样本 + 从 HuggingFace 下模型，真人那趟需自录）。

- ECAPA-TDNN embedding **192 维**，CPU 上 ~30ms/句、加载 +235MB RSS → FEATURE 假设「ASR ∥ 声纹并行不增可感知延迟」成立。
- **关键发现（必须落到产品代码）：embedding 前必须做静音/能量裁剪。** 真实 5s VAD 窗带首尾静音时，同人/异人余弦严重粘连（same-min 减 cross-max gap = **−0.156**，不可分）；做能量裁剪只留有声段后 gap 翻正到 **+0.002**，区分准确率 91%→98%。这正是 Acceptance #5 的最短时长/SNR 门——**不做这步声纹直接不可用**，不是可选优化。
- 阈值参考：真人音上 `CLUSTER_THRESHOLD ≈ 0.30`；合成音给出的 0.48 偏乐观，**勿直接照搬**。`VERIFY_THRESHOLD` 取更严一档。展会现场声学不同，仍需按实地再校准。

### Phase 1：集成到 Listener 🚧（进行中，2026-06-30）

火山 Listener（`.moss_ws/apps/sensors/listener/main.py`）已打通：

- ✅ 切句时累积 utterance PCM：`_audio_generator` 把每段 16kHz int16 chunk 顺手写进 `utterance_chunks`，到 `SPEECH_FINAL` 拼成整句音频。
- ✅ ASR + embedding 串接：`is_final` 那一刻 `SpeakerIdentityService.attribute(UtteranceAudio(...))` 出 `speaker_id`/`speaker_name`，盖到 `SpeechTopic` 与 `SPEECH_FINAL` 信号上，替掉原先写死的 `human`/`User`。
- ✅ 匿名 cluster 在 session 内自动聚类（`SpeakerIdentityService` 持 `session_id=unique_id()`）。
- ✅ ECAPA backend 本地离线加载（`runtime/models/speaker/`），加载失败优雅降级为 `NullEmbeddingBackend`，speaker 退 `unknown`，ASR 不受影响。
- ✅ 真机麦克风验证通过（`moss apps test sensors/listener`，真人说话出 `Speaker attribution: id=cluster:...`）。
- ⬜ Qwen Listener 尚未接同款链路（目前只接了火山 listener）。
- 不登记长期声纹（Phase 2 才做）。

**模型收敛（配套基建）**：所有运行时模型统一落 `.moss_ws/runtime/models/`，经 Workspace 抽象路由（不硬编码裸路径）——声纹 `runtime/models/speaker/`、视觉 `runtime/models/vision/`（含 InsightFace 的 `models/buffalo_m/`，经 `FaceAnalysis(root=model_dir)`）。加载与「缺失自动下载」走同一 `model_dir`，blob 由 `.gitignore` 挡在库外。

### Phase 2：声纹持久识别 → 归属 unified-identity（不在本 feature 内做）

「认出已登记者 → `person:<id>`」与人脸共享 person_id，归属 unified-identity 的识别层
（`Recognizer` 协议），**不在 speaker 内自建持久库**。完整交接契约见 `unified-identity`
FEATURE 的 **Phase 3：声纹接入**。

本 feature 到此只保留 **session 内匿名聚类**（`SpeakerIndex` → `cluster:`）。持久识别
所需的接缝已经留好、无需改 speaker 代码：

- `SpeakerIdentityService(backend, repo=...)` 的 `repo` 参数就是注入点——identity 侧
  提供一个 `VoiceprintRepository`（或其适配器，`match(embedding) -> (person_id, name, score)`），
  注入后 `attribute()` 直接出 `person:` + 名字。现在默认 `NullVoiceprintRepository`，故只出 `cluster:`。
- `EcapaEmbeddingBackend.embed(UtteranceAudio) -> 192d L2 归一化 embedding`（含静音裁剪）
  就是声纹特征源，identity 的 `VoiceRecognizer` 直接复用,无需自己碰 torch/ECAPA。

### Phase 3：空间听觉增强（可选）

- 有 DoA 时作为辅助证据提升置信度
- 无 DoA 时正常降级，不影响基础 ASR

## Acceptance Scenarios

1. Alice 连续说多句 → 每句 SpeechTopic 带同一个 cluster_id。
2. Alice 和 Bob 轮流说 → 各自稳定在各自的 cluster_id，不混。
3. Alice 已登记声纹 → SpeechTopic 直接输出 `person:<alice_id>` 和 `Alice`。
4. 未登记新客人 → 匿名 cluster，不猜姓名。
5. 一段语音过短或噪声太大 → speaker 保持 `unknown`。
6. 用户删除声纹后 → 后续语音只能形成匿名 cluster，不再自动识别。
7. 声纹推理不增加 ASR→回复的可感知延迟。

## External References

- SpeechBrain speaker recognition：`https://github.com/speechbrain/speechbrain`
- WeSpeaker：`https://github.com/wenet-e2e/wespeaker`

## Implementation Notes

- 声纹 backend 模型首次加载需独立 benchmark，避免每次 utterance 重新加载。
- TTS Gate 已减少自识别，但 enrollment 和识别仍应记录质量状态。
- 下游类型用 `ghoshell_moss.topics.audio` 的 `SpeechTopic`（已含 `speaker_id`/`speaker_name`/`role`/`timestamp` 字段），listener 在 `SPEECH_FINAL` 直接填好,无需在 `Recognition` 上加字段。（早先以为要改 `framework.listener.Recognition`,实际链路走的是 `SpeechTopic`。）
- 切句完成即 ASR `is_final` 那一刻文本与整段 utterance PCM（`utterance_chunks`）同时到齐，是声纹 embedding 的注入点。
- ECAPA-TDNN embedding 为 **192 维**（见 `design/phase0_benchmark/REPORT.md`）。
- session cluster 不自动升级为长期声纹，需用户明确同意。
- 不用声音推断年龄、性别、健康等敏感属性。
- speaker identity 只用于对话连续性，不用于鉴权、支付、安全门禁。