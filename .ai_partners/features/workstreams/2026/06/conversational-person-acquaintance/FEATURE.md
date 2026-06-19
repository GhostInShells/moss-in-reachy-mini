---
title: Conversational Person Acquaintance
status: draft
priority: P1
created: 2026-06-19
updated: 2026-06-19
depends:
- visual-track-foundation
milestone:
description: >-
  让 Lynn 在多人现场对话中通过自我介绍、第三方引荐、称呼和语境，把临时视觉人物与姓名及人物信息关联起来，并在置信度允许时自然延续交流。
---

# Conversational Person Acquaintance

## Motivation

现实中的“认识一个人”通常不是专门停下来录入人脸。更多时候发生在自然对话中：

- 对方说“你好，我是小王”
- 同行者说“这是陈老师”
- 主持人说“接下来请产品负责人李明发言”
- 用户转向某个人说“Lynn，你还记得 Alice 吗”
- 多人交谈中逐渐知道每个人的职位、擅长方向和关系

当前视觉系统能为陌生人分配 `visitor_N` 临时 ID，也能跟踪其出现和离开，但这些临时视觉实体不能通过语言事件获得姓名。Lynn 即使听到了介绍，也缺少一个可靠机制判断“这个名字对应画面中的哪一个人”，因此无法自然地在后续对话中称呼、记住和继续交流。

本 feature 建立**现场情境身份**：把视觉中的临时人物、对话中的姓名、说话者/指向线索和人物知识逐步关联。它不是现有专门人脸录入的替代品，也不自动生成永久强身份。

## Design Index

- Design entry: `design/README.md`
- Phase 1 explicit binding spec: `design/phase-1-explicit-binding.md`
- 陌生人临时追踪：`src/framework/vision/perceiver.py` 中的 `FaceTracker`
- 感知快照：`src/framework/vision/models.py`
- 人物出现/离开事件：`src/framework/vision/presence_detector.py`
- 视觉 Signal 桥接：`src/moss_in_reachy_mini/state/waken.py`
- 当前 ASR 输入：`.moss_ws/apps/sensors/listener/main.py`
- 当前对话持久化：`src/framework/apps/conversation/local_store.py`
- 当前通用记忆：`src/framework/apps/memory/storage_memory.py`
- 主动人物出现信号：`proactive-interaction` feature
- 强身份录入：`face-enrollment-state` feature，仅作边界参照
- 会前候选人物资料：`show-person-preparation` feature，可选增强来源
- 共享视觉实体契约：`visual-track-foundation` feature

## Current Foundations

### 已经具备

| 基础 | 当前行为 | 可复用价值 |
|------|---------|-----------|
| InsightFace 检测 | 每帧产生 bbox、中心点、embedding | 知道画面里有几个人及其位置 |
| `FaceTracker` | 按空间临近度给陌生人分配 `visitor_N` | 提供短时间跨帧稳定的视觉临时实体 |
| `Perception` | 包含图像、positions、时间戳、版本号 | 可生成某个时刻的现场人物快照 |
| `PresenceDetector` | 产生 appeared / left / not_found | 可驱动 encounter 的进入和离开 |
| Motion Gate | 机器人运动时抑制错误出现/离开事件 | 减少动态交互中的身份抖动 |
| Vision context | 给 Ghost 当前画面和已识别强身份姓名 | Ghost 已经能看到现场图像 |
| HeadTracker | 可以按 track name 追踪已知人 | 已有注视具体人物的执行基础 |
| Lynn Conversation | 保存用户文本与 Ghost 输出 | 可回溯近期介绍和纠错语句 |

### 当前缺口

1. ASR 最终统一发布为 `speaker_id="human"`、`speaker_name="User"`，没有多人说话者 ID。
2. 当前没有声源方向、声纹、麦克风阵列 DOA、唇动或指向手势识别。
3. `visitor_N` 是 `FaceTracker` 内部短期显示名：超时删除，进程重启后重置，也不能作为长期人物 ID。
4. `Position.name` 同时承载强身份姓名和 `visitor_N`，没有独立的 `track_id`、`identity_state` 和候选绑定。
5. 陌生人离开事件目前在 `WakenState` 被过滤，现场身份服务无法通过现有 Signal 完整获知陌生人生命周期。
6. HeadTracker 的 `set_target_track_name()` 只接受纯字母名称，`visitor_3` 含下划线会被拒绝，当前不能直接追踪陌生人。
7. Conversation 和 SimpleMemory 都没有人物实体、证据和纠错结构，不能作为身份解析的唯一状态源。
8. 当前没有从自然语言中稳定提取“谁介绍了谁、姓名、职位、组织、纠正关系”的专用事件。

## Key Decisions

### 1. 明确区分三种身份层级

| 层级 | 含义 | 典型来源 | 生命周期 |
|------|------|---------|---------|
| 视觉临时实体 | `visitor_N`，只表示当前画面中一个稳定的人 | 空间追踪 | 秒到分钟 |
| 情境身份 | “当前活动中的陈老师”，可带职位和话题 | 自我介绍、第三方引荐、对话推断、用户确认 | 当前会话或活动 |
| 强身份 | 可跨场景稳定做人脸匹配的已录入身份 | 专门人脸录入流程 | 长期 |

本 feature 只负责前两层之间的关联，以及情境身份的记忆。情境身份不得静默升级为强身份。

### 2. 身份关联必须记录证据，而不是只保存一个名字

对每个现场人物维护 `Person Hypothesis`：

- 当前视觉 track / `visitor_N`
- 候选姓名及置信度
- 已知职位、组织、擅长方向、关系
- 证据列表及来源
- 最近出现时间和活动作用域
- 是否经过本人、用户或可靠第三方确认
- 当前是否允许直接以姓名称呼

证据示例：

- `self_introduction`：疑似本人说“我是张伟”
- `third_party_introduction`：已知说话者指向某人说“这是张伟”
- `direct_address`：多人反复朝某人叫“张老师”
- `visual_candidate`：与会前候选照片相似
- `role_match`：发言内容和议程中的职位一致
- `user_confirmation`：用户明确说“对，他就是张伟”

### 3. 自我介绍和第三方引荐是两种不同的绑定问题

**自我介绍**需要判断当前说话者是谁。如果缺少可靠的声源定位或唇动关联，只能把名字绑定到“当前最可能说话的人”，并保持中等或低置信度。

**第三方引荐**需要判断介绍者指的是谁。可组合：

- 当前画面人数
- 介绍时新出现的人
- 头部朝向、身体朝向或手势指向
- Lynn 当前注视对象
- 随后的问答响应
- 用户的显式确认

MVP 不假设已经存在完美的说话人定位。无法唯一绑定时，应保留多个候选或礼貌确认，而不是强行选一个。

### 4. 采用置信度门槛控制行为

建议区分：

- **低置信度**：只记录候选，不使用姓名
- **中置信度**：可用不暴露判断的相关话题试探，不直接宣称身份
- **高置信度**：可以自然称呼姓名，但首次最好用可纠正表达
- **已确认**：可在当前活动中稳定使用姓名和人物信息

高风险行为采用更高门槛：叫出姓名、引用私人背景、写入长期记忆，门槛依次升高。

### 5. 对话知识与视觉身份分开保存，再通过作用域关联

“陈老师擅长机器人教育”是人物知识；“画面左侧 visitor_3 是陈老师”是当前场景绑定。两者不能混成一个永久人脸记录。

建议维护两个概念：

- `Person Card`：姓名、称呼、职位、擅长方向、交往记录
- `Encounter Binding`：某次活动中，哪个视觉 track 对应哪个 Person Card

活动结束或视觉 track 消失后，Encounter Binding 失效；Person Card 是否长期保留由记忆策略决定。

### 6. 记忆遵循“对话可记，生物特征不自动记”

自然对话中可以记住：

- 姓名和对方希望被如何称呼
- 对方主动公开的职位、兴趣、擅长方向
- 与 Lynn 的关键交谈内容
- 信息来源和发生时间

默认不长期保存：

- 现场截取的人脸 embedding
- 未经明确同意的人脸照片
- 基于外貌推断的敏感属性
- 低置信度身份猜测

再次见面时，如果没有强身份识别，Lynn 可以根据活动上下文和对话重新建立关联，但不能假装已经视觉确认。

### 7. 多人场景优先保持可纠正性

系统必须支持：

- 同名的人
- 介绍错误后纠正
- `visitor_N` 暂时丢失又回来
- 两个人位置交换
- 一人离开后新的人占据相似位置
- 姓名听错或 ASR 转写错误
- 用户说“不是他，是旁边那位”

纠错应追加新证据并撤销旧绑定，不能直接覆盖而丢失决策轨迹。

### 8. 与会前人物准备形成松耦合闭环

没有会前人物册时，本 feature 仍可通过现场介绍认识人。

有会前人物册时，可以把姓名、职位、照片相似度、议程和擅长方向作为候选证据；但互联网资料不能覆盖现场本人或用户的明确纠正。

### 9. 身份解析独立于视觉 Perceiver

Perceiver 继续只负责视觉事实：

- 当前画面有哪些 track
- 每个 track 的位置、检测置信度
- 是否匹配永久强身份

新的 `EncounterIdentityService` 负责社会语义：

- 对话里出现了什么姓名和关系
- 哪些 track 可能对应这个名字
- 证据如何累积、冲突和撤销
- 当前是否允许直接称呼

不能把自然语言身份推断塞进摄像头线程，否则视觉模块会同时承担感知、对话语义和记忆，重现旧架构职责混乱。

### 10. LLM 提取事件，确定性服务维护状态

LLM 适合从自然语言识别以下事件：

- `SelfIntroduction(name, role, organization)`
- `ThirdPartyIntroduction(name, relation, target_hint)`
- `DirectAddress(name, target_hint)`
- `IdentityCorrection(old, new, target_hint)`
- `PersonFact(name_or_target, fact)`

但 LLM 不直接修改“谁是谁”的最终状态。事件交给确定性服务，根据当前视觉快照、候选集合和历史证据更新 Person Hypothesis。

这样可以：

- 测试每种证据如何改变置信度
- 支持撤销和纠错
- 避免模型每轮重新编造身份状态
- 在无视觉或多人歧义时明确保持 unknown

### 11. 复用 Visual Track Foundation 的 track_id

视觉层由 `visual-track-foundation` 统一提供：

```text
Position.name = "visitor_3" 或 "Alice"
```

演进为：

```text
VisualTrack.track_id = "track_3"
VisualTrack.strong_identity_name = "Alice" | None
VisualTrack.display_label = "visitor_3" | "Alice"
```

本 feature 不再定义或实现另一套 track。`Encounter Binding` 只引用共享 `track_id`。即使情境中知道 `track_3` 是陈老师，也不需要修改 FaceRecognizer 或伪装成强身份。

### 12. PersonRef 使用共享语义，证据按领域分开

会前人物册和现场人物卡都使用同一种人物引用：

```text
PersonRef
  person_id
  canonical_name
  aliases
```

但数据所有权不同：

- `PersonBrief`：会前公开资料和沟通建议，由 Person Preparation 管理
- `PersonCard`：现场确认、交往事实和称呼，由 Encounter Identity 管理

两者通过 `person_id` 关联，不互相复制完整记录。现场本人或用户明确纠正时，PersonCard 优先于 PersonBrief 候选资料。

研究来源证据和现场身份绑定证据保留不同 schema：

- `ResearchEvidence`：网页来源、发布时间、用户会前备注
- `IdentityEvidence`：自我介绍、第三方引荐、位置确认、声纹或空间 track

二者不混在一个枚举里，避免把“网页上这样写”误当成“现场确认是这个人”。

### 13. 第一版只处理“可解释绑定”

MVP 的自动绑定优先级：

1. 画面只有一个人时的自我介绍
2. 用户明确指定位置或当前目标：“右边这位是张伟”
3. Lynn 正在注视唯一目标时的明确介绍
4. 新人物刚出现后紧接着被介绍
5. 其余情况保留候选并追问

“三个人中有人说我是张伟，但不知道是谁”不能自动绑定。正确行为是询问、请求对方挥手，或请介绍者指出。

### 14. 主动消歧是一等能力

当语言本身不能确定目标时，Lynn 应通过交互制造新证据：

- “张老师是哪一位呀？”
- “可以请张老师挥一下手吗？”
- 转头依次注视并问“是这位吗？”
- “你说的是我左边这位吗？”

现有 WaveDetector 只能报告“有人挥手”，尚不能把挥手归属到具体 face track。因此“请挥手”在后续需要手脸关联能力；MVP 可先使用位置确认或用户口头确认。

## Proposed Data Model

```text
Encounter
  id
  scope / event_id
  started_at / ended_at
  status: active | archived
  visible_track_ids[]

VisualTrack
  track_id
  first_seen_at / last_seen_at
  last_bbox / last_center
  strong_identity_name
  state: visible | temporarily_lost | gone

PersonCard
  person_id
  canonical_name
  aliases[]
  preferred_address
  role / organization
  expertise[]
  notes[]
  memory_scope: encounter | event | long_term

PersonHypothesis
  track_id
  candidate_person_id
  confidence
  state: candidate | probable | confirmed | rejected
  evidence_ids[]
  allow_direct_address

IdentityEvidence
  id
  type
  source_utterance
  source_actor
  target_hint
  observed_at
  weight
  revoked_by
```

`confirmed` 表示当前 encounter 中确认，不等于永久人脸强身份。

## Confidence Policy

初期不要追求复杂概率模型，可以采用可解释的加权规则：

| 证据 | 建议强度 | 说明 |
|------|---------|------|
| 用户明确确认具体位置人物 | 很高 | “右边穿白衣服的是张伟” |
| 单人画面中的自我介绍 | 高 | 仍需防 ASR 姓名听错 |
| 可靠第三方明确引荐唯一目标 | 高 | “这是张伟”且画面目标唯一 |
| 多次直接称呼并得到对应回应 | 中高 | 多轮一致时增强 |
| 会前照片相似 | 中 | 只作候选，不单独确认 |
| 职位/专业匹配 | 低到中 | 易多人共享 |
| 单次外貌或位置猜测 | 低 | 不允许直接称呼 |

冲突规则：

- 本人明确纠正 > 用户明确纠正 > 可靠第三方引荐 > 模型推断
- 新证据不直接覆盖旧证据；将旧 binding 标记为 rejected/revoked
- 两个可见 track 不应同时确认成同一个 person，除非明确允许同名 PersonCard

## Proposed Architecture

```text
Perceiver / PresenceDetector
  │ VisualTrackSnapshot + lifecycle events
  ▼
EncounterIdentityService
  ├─ 维护 Encounter / VisualTrack
  ├─ 维护 PersonHypothesis 和证据
  ├─ 做确定性置信度计算与冲突处理
  └─ 输出当前可称呼人物和待确认问题
  ▲
  │ IdentityLanguageEvent
IdentityExtraction
  ▲
  │ 当前 ASR 文本 + 当前视觉摘要 + 对话上下文
Ghost / Input Signal
  │
  ├──────── PersonPreparationRepository（可选候选资料）
  │
  └──────── PersonMemoryRepository（确认后按策略保存 PersonCard）
```

### 推荐的 Channel / Service 能力

| 能力 | 用途 |
|------|------|
| `observe_people()` | 获取当前 track、位置和现有情境绑定 |
| `record_introduction(...)` | 写入自我介绍或第三方引荐事件 |
| `confirm_identity(track_id, person_id/name)` | 用户或本人明确确认 |
| `correct_identity(track_id, ...)` | 撤销错误关联并建立新证据 |
| `remember_person_fact(...)` | 保存对方主动公开的职位、擅长方向等 |
| `forget_encounter_person(...)` | 删除情境人物资料 |
| `get_person_context(track_id)` | 给 Ghost 返回可安全使用的称呼和话题 |

这些命令应尽量由 Ghost 在识别到明确语义时调用，而不是每轮都调用。

## Context Strategy

向 Ghost 注入的是简短的“当前人物态势”，例如：

```text
当前画面有 2 人：
- track_4：左侧，情境候选“陈老师”，置信度中，尚未确认，不要直接称呼姓名
- track_7：右侧，已由用户确认是 Alice，可称呼“Alice”；擅长机器人教育
```

不应注入：

- 原始 embedding
- 完整证据日志
- 所有历史活动人物
- 低相关性的网络资料

Ghost 需要详情时再查询。

## Proposed Flow

```text
视觉看到多人
  -> 为每个人维护 visitor_N 临时实体
  -> 对话中检测姓名、称呼、职位、引荐关系
  -> 根据说话者/指向/位置/候选人物册形成 Person Hypothesis
  -> 低置信度继续观察或询问
  -> 高置信度或确认后建立 Encounter Binding
  -> Lynn 使用姓名和擅长话题自然交流
  -> track 消失时解绑视觉实体，保留受策略控制的 Person Card
```

## MVP Boundary

MVP 优先覆盖可行且价值最高的场景：

- 单人画面中的自我介绍：“我是张伟”
- 两人场景中已知用户明确引荐：“这是张伟”
- 用户显式纠正：“不是左边，是右边”
- 当前活动内记住姓名、职位和擅长方向
- 人物短暂离开再回来时，在同一活动中恢复情境身份
- 置信度不足时主动确认

后续阶段再扩展：

- 麦克风阵列声源定位
- 唇动与说话者关联
- 手势/视线指向识别
- 多人同时说话
- 跨活动的弱身份重识别

## Delivery Phases

### Phase 1：Encounter 状态与显式绑定

- 消费 `visual-track-foundation` 提供的稳定 `track_id`
- 建立 EncounterIdentityService 和结构化 repository
- 接收陌生人的 appeared / left 生命周期
- 支持用户显式命令式确认和纠错
- Context 中显示“谁已确认、谁仍未知”

这一阶段先解决“Lynn 能记住用户明确告诉它的现场人物”，不依赖自动语言抽取。

### Phase 2：自然语言介绍事件

- 从 Ghost 对话中识别自我介绍、第三方引荐、职位和纠正
- 单人或唯一目标时自动建立高置信度 binding
- 多人歧义时生成待确认状态
- 允许短暂离开后在同一 encounter 内恢复

### Phase 3：主动消歧和人物记忆

- 增加位置描述、注视目标和问答确认
- 选择性保存 PersonCard 到 event 或 long-term scope
- 支持再次提到同一姓名时召回过去的对话事实
- 提供忘记和查看人物记忆的用户控制

### Phase 4：多模态说话者/指向增强

- 麦克风阵列 DOA 或说话人分离
- 唇动关联
- 手势与 face track 关联
- 会前照片候选匹配

这些能力提高自动化程度，但不应成为第一版可用性的前置条件。

## Acceptance Scenarios

1. 画面只有一位陌生人，对方说“你好，我叫张伟”，Lynn 建立高置信度情境身份，并在自然确认后称呼张伟。
2. 用户面对另一人说“Lynn，这是陈老师，他做机器人教育”，系统把姓名、称呼和专业绑定到当前唯一目标。
3. 两位陌生人同时在场，用户只说“这是王总”，系统不强行选择，而是询问指的是哪一位。
4. 用户说“不是左边，是右边那位”，旧证据被撤销，右侧 track 建立确认 binding。
5. 陈老师短暂离开后回来，在 track 可恢复或有明确确认的情况下继续当前活动身份；无法确定时重新询问。
6. 活动结束后 Lynn 可以记住“曾与陈老师聊过机器人教育”，但不会因为现场画面自动把某张脸永久识别为陈老师。

## Implementation Notes

- 现有 `FaceTracker` 的 `visitor_N` 是进程内短生命周期显示名，不能直接承担人物记忆主键；需要独立 encounter/person 标识。
- 当前输入链路主要提供 ASR 文本，未看到稳定的说话人 ID。MVP 应诚实依赖“单人画面、当前注视对象、用户明确引荐”等高可解释线索。
- `PresenceEvent` 可以作为人物进入/离开的事实来源，但名字绑定需要独立的 identity resolution 层，不宜塞进 Perceiver；Perceiver 只报告视觉事实。
- 现场身份推理应由可审计的状态服务维护，LLM 负责提取语义和选择交互策略，不应让 LLM 在无状态文本中独占身份真相。
- 与现有 `FaceRecognizer.known_faces` 必须使用不同的持久化空间和数据模型，避免弱身份误入强身份库。
- `WakenState` 当前过滤陌生人的 left/not_found Signal；实现 encounter 生命周期时，应让专用服务直接消费 Perceiver 事件，或增加不会触发 Ghost 的内部事件通路。
- HeadTracker 按 `track_id` 的迁移由 `visual-track-foundation` 负责；本 feature 只提交情境人物目标。
- 当前 `Vision.context_messages()` 每次提供整张画面，但没有结构化位置描述。身份服务需要从 `Perception.positions` 直接读取 bbox/center，生成左/中/右等稳定提示。
- 长期 PersonCard 是否保存必须是单独策略；不要把每次听到的姓名自动写入 `SimpleMemory.autobiographical_memory.md`。
