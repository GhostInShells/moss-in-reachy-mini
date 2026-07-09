---
created: 2026-06-19
depends:
- visual-track-foundation
description: 让 Lynn 在多人现场对话中通过自我介绍、第三方引荐、称呼和语境，把临时视觉人物与姓名及人物信息关联起来，并在置信度允许时自然延续交流。
milestone: null
priority: P1
status: abandoned
status_note: 被 unified-identity 以另一套哲学覆盖:remember/note/relate + pin 池 + 多陌生人直接拒绝,不做证据/置信度状态机;所引用的
  FaceEnrollmentState/visitor_N 已删除。剩余价值(多人消歧)如需要再作为 identity 后续小 feature 重开。
title: Conversational Person Acquaintance
updated: '2026-07-09'
---

# Conversational Person Acquaintance

## 关闭原因（2026-07-09，abandoned）

本 feature 写于 2026-06-22，其设想的核心场景已被 `unified-identity`（2026-06-30 起交付）以**另一套哲学**覆盖，且本文引用的多处代码地基已被删除。不按本文实施。

1. **核心场景已交付，但走的是轻路径而非证据状态机**。本文设计了 Encounter / PersonCard / EncounterBinding / IdentityEvidence / PersonHypothesis 一整套确定性证据链与置信度仲裁；unified-identity 实际交付的是：`remember` 一句话录入（取 track 现成 embedding）、`note`/`relate` 记认知与关系、pin 池认知注入、没录入的人纯内存不落盘。"谁是谁"的判断交给 ghost 实时决策，不建证据/置信度状态服务。
2. **多人歧义的处理哲学相反**。本文方案是保留多候选 + 置信度门槛 + 主动消歧；已落地方案是**硬限制直接拒绝**（`remember` 仅在画面恰好一个陌生人时录入，两个以上陌生面孔拒绝）——理由：错绑名字污染认知层，宁可拒绝也不猜。
3. **引用的地基已删除/过时**：`FaceEnrollmentState`（本文的"强身份录入"边界参照）已整段删除；`visitor_N` 已被 track_id 取代；`WakenState` 过滤陌生人事件的描述已过时（waken 视觉 signal 已收敛重做）。
4. **剩余未覆盖的价值只有一块**：多人在场时的引荐消歧（"三人中谁是张伟"——说话者归属、位置指定、挥手确认）。该需求依赖 spatial-listening（active speaker track）等尚未落地的基础；确有需要时，应作为 identity 之下的小 feature 重开，直接基于 person_id / meta.md / pin 池设计，而不是复活本文的数据模型。

以下原文保留作历史参考。

---

## 目标

建立**现场情境身份**：把视觉中的临时人物（`track_id`）、对话中的姓名、说话者/指向线索和人物知识逐步关联。它不是现有专门人脸录入的替代品，也不自动生成永久强身份。

## 为什么现在做

现实中"认识一个人"通常不是专门停下来录入人脸，而是发生在自然对话中：

- 对方说"你好，我是小王"
- 同行者说"这是陈老师"
- 多人交谈中逐渐知道每个人的职位、擅长方向、关系

当前视觉系统能给陌生人分配 `visitor_N`（Phase 1 后是 `track_id`），也能跟踪出现/离开，但这些临时视觉实体不能通过语言事件获得姓名。Lynn 即使听到介绍，也缺少可靠机制判断"这个名字对应画面中哪个人"。

## 多人场景：能力与边界（正式决策）

### 能力（MVP 可达）

- **单人画面**中的自我介绍 → 高置信度绑定。
- 用户**明确指定位置或当前目标**："右边这位是张伟" → 高置信度绑定。
- Lynn**正在注视唯一目标**时的明确介绍 → 高置信度绑定。
- 新人物刚出现后紧接着被介绍 → 中高置信度。
- 置信度不足 → 保留候选 + 主动消歧追问。

### 边界（写入决策，不硬猜）

1. **"三人中有人说我是张伟，但不知道是谁"不能自动绑定。** 正确行为是询问、请求对方挥手，或请介绍者指出。
2. 自我介绍的可靠绑定**依赖**知道当前说话者对应哪个 `track_id`——这依赖 `spatial-listening`（`active_speaker_track_id`）和 `speaker-identity-fusion`。在它们落地前，acquaintance MVP 只能做"单人画面 / 用户明确指位置 / 当前注视唯一目标"三类高可解释绑定。
3. 第三方引荐"指的是谁"在多人时**依赖指向/注视线索**；当前无指向识别，MVP 用"画面人数 + 新出现的人 + Lynn 注视对象 + 用户确认"组合，无法唯一时保留候选。

### 【多人】手势↔face 关联缺口（正式记录为依赖）

`WaveDetector` 现在只报"有人挥手"（bool），**无法把挥手归属到某个 face track**（`gesture_backend.py:7` `detect(frame)->bool`）。这恰恰是展会最实用的消歧手段——"请张老师挥一下手"。

- 本 feature MVP **不**假设手势归属可用，先用位置确认 / 口头确认兜底。
- 手势↔face track 空间关联已立为独立 feature：`gesture-face-association`（把挥手手部位置与 face `track_id` 做空间关联，产出 `GestureEvent.track_id`）。该 feature Phase 1 落地后，acquaintance 的"主动消歧"从口头追问升级为挥手确认。
- 在 `gesture-face-association` 落地前，`record_introduction` / `confirm_identity` 的 `target_hint` 只接受：`track_id` / 位置描述（left/center/right）/ `current_gaze`；落地后增加 `wave`（挥手的 track）。

## Scope

### 负责

- Encounter / PersonCard / EncounterBinding / IdentityEvidence 模型
- 把姓名、职位、擅长方向等**情境**信息绑到 `track_id`
- 证据累积、冲突、撤销、纠错
- 置信度门槛控制"是否可直接称呼"
- 给 Ghost 注入精炼人物态势

### 不负责

- 视觉 track 的生成与生命周期（→ visual-track-foundation）
- DoA / 当前说话者 track（→ spatial-listening）
- 声纹（→ speaker-identity-fusion）
- 永久人脸强身份录入（→ face-enrollment-state）
- 长期跨活动重识别

## Design Index

- `design/README.md` — 文档索引与 spec 状态
- `design/phase-1-explicit-binding.md` — Phase 1 显式绑定实现规格
- 陌生人临时追踪：`src/framework/vision/perceiver.py` `FaceTracker`
- 感知快照：`src/framework/vision/models.py`
- 人物出现/离开事件：`src/framework/vision/presence_detector.py`
- 视觉 Signal 桥接：`src/moss_in_reachy_mini/state/waken.py`
- 当前 ASR 输入：`.moss_ws/apps/sensors/listener/main.py`
- 当前对话持久化：`src/framework/apps/conversation/local_store.py`
- 当前通用记忆：`src/framework/apps/memory/storage_memory.py`
- 主动人物出现信号：`proactive-interaction` feature
- 强身份录入：`face-enrollment-state` feature（边界参照）
- 会前候选人物资料：`show-person-preparation` feature（可选增强）
- 共享视觉实体契约：`visual-track-foundation` feature

## Current Foundations

### 已具备

| 基础 | 当前行为 | 可复用价值 |
|------|---------|-----------|
| InsightFace 检测 | 每帧 bbox/center/embedding | 知道画面里有几个人及位置 |
| `FaceTracker` | 给陌生人分配 `visitor_N`（Phase 1 后 `track_id`） | 短时间跨帧稳定视觉实体 |
| `Perception` | 图像/positions/时间戳/版本 | 某时刻现场人物快照 |
| `PresenceDetector` | appeared / left / not_found | 驱动 encounter 进入离开 |
| Motion Gate | 运动时抑制错误出现/离开 | 减少动态交互身份抖动 |
| Vision context | 给 Ghost 当前画面和已识别强身份 | Ghost 已能看到现场 |
| HeadTracker | 按 track 追踪（Phase 1 后支持陌生 track） | 注视具体人物执行基础 |
| Lynn Conversation | 保存用户文本与 Ghost 输出 | 回溯近期介绍/纠错 |

### 当前缺口

1. ASR 统一发布 `speaker_id="human"`、`speaker_name="User"`（`listener/main.py:294`），没有多人说话者 ID。
2. 没有声源方向、声纹、唇动、指向手势识别。
3. `visitor_N` 是进程内短期显示名，不能做长期人物主键。
4. `Position.name` 同时承载强身份和 `visitor_N`，无独立 `track_id`/`identity_state`/候选绑定——`visual-track-foundation` 解决。
5. 陌生人离开事件在 `WakenState` 被过滤，现场身份服务无法通过现有 Signal 完整获知陌生人生命周期。
6. HeadTracker `set_target_track_name` isalpha 门拒绝 `visitor_3`——`visual-track-foundation` Phase 1 移除。
7. Conversation 和 SimpleMemory 没有人物实体/证据/纠错结构。
8. 没有从自然语言稳定提取"谁介绍了谁、姓名、职位、纠正"的专用事件。

## Key Decisions

### 1. 区分三种身份层级

| 层级 | 含义 | 来源 | 生命周期 |
|------|------|------|---------|
| 视觉临时实体 | `track_id`（旧 `visitor_N`） | 空间追踪 | 秒到分钟 |
| 情境身份 | "当前活动中的陈老师" | 自我介绍/引荐/对话推断/确认 | 当前会话或活动 |
| 强身份 | 可跨场景做人脸匹配的已录入身份 | 专门录入 | 长期 |

本 feature 只负责前两层关联与情境记忆。情境身份**不得**静默升级为强身份。

### 2. 身份关联必须记录证据，不只存名字

每个现场人物维护 `PersonHypothesis`：当前 `track_id` / 候选姓名及置信度 / 已知职位组织擅长关系 / 证据列表及来源 / 最近出现时间与活动作用域 / 是否经确认 / 当前是否允许直接称呼。

证据类型：`self_introduction` / `third_party_introduction` / `direct_address` / `visual_candidate` / `role_match` / `user_confirmation` / `user_correction` / `explicit_command`。

### 3. 自我介绍与第三方引荐是两种不同绑定问题

**自我介绍**需判断当前说话者是谁。缺可靠声源定位时，只能绑到"当前最可能说话的人"，中低置信度。

**第三方引荐**需判断介绍者指谁。组合：画面人数 / 介绍时新出现的人 / 头部朝向 / Lynn 注视对象 / 问答响应 / 用户确认。

MVP 不假设已有完美说话人定位。无法唯一绑定时保留多候选或礼貌确认。

### 4. 置信度门槛控制行为

- **低**：只记录候选，不用姓名
- **中**：可用不暴露判断的相关话题试探
- **高**：可自然称呼，但首次用可纠正表达
- **已确认**：当前活动中稳定使用

高风险行为门槛递增：叫出姓名 < 引用私人背景 < 写入长期记忆。

### 5. 对话知识与视觉身份分开保存，再按作用域关联

`PersonCard`（姓名/称呼/职位/擅长/交往记录）与 `EncounterBinding`（某活动中哪个 `track_id` 对应哪个 PersonCard）分离。活动结束或 track 消失，EncounterBinding 失效；PersonCard 是否长期保留由记忆策略决定。

### 6. 记忆遵循"对话可记，生物特征不自动记"

可记：姓名/称呼/对方主动公开的职位兴趣/关键交谈内容/来源时间。
默认不长期保存：现场人脸 embedding、未经同意的人脸照片、外貌推断的敏感属性、低置信度猜测。

### 7. 多人场景优先保持可纠正性

支持：同名的人、介绍错误后纠正、`track_id` 暂时丢失又回来、两人位置交换、一人离开后新人占相似位置、姓名听错/ASR 转写错误、"不是他，是旁边那位"。纠错追加新证据并撤销旧绑定，不直接覆盖。

### 8. 与会前人物准备松耦合

无会前人物册时仍可通过现场介绍认识人。有则把姓名/职位/照片相似度/议程/擅长作为候选证据；互联网资料**不**覆盖现场本人或用户的明确纠正。

### 9. 身份解析独立于视觉 Perceiver

Perceiver 只负责视觉事实（哪些 track / 位置 / 置信度 / 是否匹配强身份）。`EncounterIdentityService` 负责社会语义（对话里出现什么姓名关系 / 哪些 track 可能对应 / 证据如何累积冲突撤销 / 是否允许称呼）。**不**把自然语言身份推断塞进摄像头线程。

### 10. LLM 提取事件，确定性服务维护状态

LLM 识别事件：`SelfIntroduction(name, role, organization)` / `ThirdPartyIntroduction(name, relation, target_hint)` / `DirectAddress(name, target_hint)` / `IdentityCorrection(old, new, target_hint)` / `PersonFact(name_or_target, fact)`。

LLM **不**直接修改"谁是谁"最终状态。事件交确定性服务，按当前视觉快照/候选集/历史证据更新 PersonHypothesis。可测试、可撤销、无视觉或多人歧义时明确 unknown。

### 11. 复用 visual-track-foundation 的 track_id

```text
旧：Position.name = "visitor_3" 或 "Alice"
新：VisualTrack.track_id = "track_3"
    VisualTrack.strong_identity_name = "Alice" | None
    VisualTrack.display_label = "visitor_3" | "Alice"
```

EncounterBinding 只引用共享 `track_id`。即使情境中知道 `track_3` 是陈老师，也不改 FaceRecognizer 或伪装强身份。

### 12. PersonRef 共享语义，证据按领域分开

会前人物册和现场人物卡用同一种 `PersonRef`（person_id / canonical_name / aliases）。数据所有权不同：`PersonBrief`（会前公开资料，Person Preparation 管）vs `PersonCard`（现场确认，Encounter Identity 管），通过 `person_id` 关联，不互拷。现场本人或用户纠正时 PersonCard 优先。

`ResearchEvidence`（网页来源/发布时间/会前备注）与 `IdentityEvidence`（自我介绍/引荐/位置确认/声纹/空间 track）schema 分开，避免"网页这样写"误当"现场确认"。

### 13. 第一版只处理"可解释绑定"

MVP 自动绑定优先级：

1. 画面只有一人时的自我介绍
2. 用户明确指定位置或当前目标："右边这位是张伟"
3. Lynn 正在注视唯一目标时的明确介绍
4. 新人物刚出现后紧接着被介绍
5. 其余保留候选并追问

### 14. 主动消歧是一等能力

语言不能确定目标时，Lynn 通过交互造新证据："张老师是哪一位？" / "可以请张老师挥一下手吗？" / 转头依次注视问"是这位吗？" / "你说的是我左边这位吗？"。

> **手势归属依赖**：当前 `WaveDetector` 无法把挥手归属到 face track（见多人边界 §3）。故"请挥手"在**手势↔face 关联 feature** 落地前不可靠；MVP 用位置确认 / 口头确认兜底。

## Proposed Data Model

```text
Encounter
  id / scope(event_id) / started_at / ended_at / status(active|archived)
  visible_track_ids[]

VisualTrack（引用 visual-track-foundation）
  track_id / first_seen_at / last_seen_at / last_bbox / last_center
  strong_identity_name / state(visible|temporarily_lost|gone)

PersonRef
  person_id / canonical_name / aliases[]

PersonCard
  person_id / canonical_name / aliases[] / preferred_address
  role / organization / expertise[] / notes[]
  memory_scope: encounter | event | long_term

EncounterBinding
  encounter_id / track_id / person_id
  state: candidate | probable | confirmed | rejected
  evidence_ids[] / established_at / last_confirmed_at
  allow_direct_address

PersonHypothesis（派生视图）
  track_id / candidate_person_id / confidence / state
  evidence_ids[] / allow_direct_address

IdentityEvidence
  id / type / source_utterance / source_actor / target_hint
  observed_at / weight / revoked_by
```

`confirmed` = 当前 encounter 中确认，**不**等于永久人脸强身份。

## Confidence Policy

可解释加权规则（不追求复杂概率模型）：

| 证据 | 强度 | 说明 |
|------|------|------|
| 用户明确确认具体位置人物 | 很高 | "右边穿白衣服的是张伟" |
| 单人画面自我介绍 | 高 | 防 ASR 姓名听错 |
| 可靠第三方明确引荐唯一目标 | 高 | "这是张伟"且画面目标唯一 |
| 多次直接称呼并得对应回应 | 中高 | 多轮一致增强 |
| 会前照片相似 | 中 | 只作候选 |
| 职位/专业匹配 | 低到中 | 易多人共享 |
| 单次外貌或位置猜测 | 低 | 不允许直接称呼 |

冲突规则：

- 本人明确纠正 > 用户明确纠正 > 可靠第三方引荐 > 模型推断
- 新证据不直接覆盖旧证据；旧 binding 标 `rejected`/`revoked`
- 两个可见 track 不应同时确认成同一 person，除非明确允许同名 PersonCard

## Proposed Architecture

```text
Perceiver / PresenceDetector
  │ VisualTrackSnapshot + lifecycle events（track_id）
  ▼
EncounterIdentityService
  ├─ 维护 Encounter / VisualTrack 引用
  ├─ 维护 PersonHypothesis 和证据
  ├─ 确定性置信度计算与冲突处理
  └─ 输出当前可称呼人物和待确认问题
  ▲
  │ IdentityLanguageEvent
IdentityExtraction（LLM）
  ▲
  │ 当前 ASR 文本 + 当前视觉摘要 + 对话上下文
Ghost / Input Signal
  │
  ├──────── PersonPreparationRepository（可选候选资料）
  │
  └──────── PersonMemoryRepository（确认后按策略保存 PersonCard）
```

### 推荐 Channel / Service 能力

| 能力 | 用途 |
|------|------|
| `observe_people()` | 当前 track、位置、现有情境绑定 |
| `record_introduction(...)` | 写自我介绍/第三方引荐事件 |
| `confirm_identity(track_id, person_id/name)` | 用户或本人明确确认 |
| `correct_identity(track_id, ...)` | 撤销错误关联并建新证据 |
| `remember_person_fact(...)` | 保存对方主动公开的职位/擅长 |
| `forget_encounter_person(...)` | 删除情境人物资料 |
| `get_person_context(track_id)` | 给 Ghost 返回可安全使用的称呼和话题 |

由 Ghost 在识别到明确语义时调用，不每轮调用。

## Context Strategy

注入简短"当前人物态势"：

```text
当前画面有 2 人：
- track_4：左侧，情境候选"陈老师"，置信度中，未确认，不要直接称呼姓名
- track_7：右侧，已由用户确认是 Alice，可称呼"Alice"；擅长机器人教育
```

不注入：原始 embedding、完整证据日志、所有历史活动人物、低相关网络资料。Ghost 需要详情再查询。

## Proposed Flow

```text
视觉看到多人 -> 每人一个 track_id
  -> 对话中检测姓名/称呼/职位/引荐关系
  -> 按说话者/指向/位置/候选人物册形成 PersonHypothesis
  -> 低置信度继续观察或询问
  -> 高置信度或确认后建立 EncounterBinding
  -> Lynn 用姓名和擅长话题自然交流
  -> track 消失解绑视觉实体，保留受策略控制的 PersonCard
```

## MVP Boundary

覆盖：

- 单人画面自我介绍
- 两人场景已知用户明确引荐
- 用户显式纠正"不是左边，是右边"
- 当前活动内记住姓名/职位/擅长
- 人物短暂离开再回来，同活动中恢复情境身份
- 置信度不足主动确认

后续阶段：声源定位、唇动关联、手势/视线指向、多人同时说话、跨活动弱身份重识别。

## Delivery Phases

### Phase 1：Encounter 状态与显式绑定（见 phase-1-explicit-binding.md）

- 消费 `visual-track-foundation` 稳定 `track_id`
- 建 EncounterIdentityService 与结构化 repository
- 接收陌生人 appeared/left 生命周期
- 支持用户显式命令式确认和纠错
- Context 显示"谁已确认、谁仍未知"

不依赖自动语言抽取。

### Phase 2：自然语言介绍事件

- 从 Ghost 对话识别自我介绍/第三方引荐/职位/纠正
- 单人或唯一目标时自动建立高置信度 binding
- 多人歧义生成待确认状态
- 允许短暂离开后同 encounter 内恢复

### Phase 3：主动消歧和人物记忆

- 增加位置描述、注视目标、问答确认
- 选择性保存 PersonCard 到 event/long_term scope
- 再次提到同姓名召回过去对话事实
- 提供忘记/查看人物记忆的用户控制
- **手势↔face 关联 feature 落地后**：挥手确认作为消歧手段接入

### Phase 4：多模态说话者/指向增强

- DOA / 说话人分离（依赖 spatial-listening + speaker-identity-fusion）
- 唇动关联
- 手势与 face track 关联
- 会前照片候选匹配

## Acceptance Scenarios

1. 画面只有一位陌生人，对方说"你好，我叫张伟"，Lynn 建立高置信度情境身份，自然确认后称呼张伟。
2. 用户面对另一人说"Lynn，这是陈老师，他做机器人教育"，系统把姓名/称呼/专业绑到当前唯一目标。
3. 两位陌生人同时在场，用户只说"这是王总"，系统不强行选择，询问指的是哪一位。
4. 用户说"不是左边，是右边那位"，旧证据撤销，右侧 track 建立确认 binding。
5. 陈老师短暂离开后回来，在 track 可恢复或有明确确认时继续当前活动身份；无法确定时重新询问。
6. 活动结束后 Lynn 记得"曾与陈老师聊过机器人教育"，但不会因现场画面自动把某张脸永久识别为陈老师。
7. 画面同时 3 人各自有 `track_id`，姓名绑定互不串扰；同名两人 PersonCard 保持独立。

## Implementation Notes

- `FaceTracker` 的 `visitor_N`/`track_id` 是进程内短生命周期，不能做人物记忆主键；需独立 encounter/person 标识。
- 当前输入链路主要提供 ASR 文本，无稳定说话人 ID。MVP 诚实依赖"单人画面/当前注视/用户明确引荐"。
- `PresenceEvent` 可作人物进入/离开事实来源，但姓名绑定需独立 identity resolution 层，不塞进 Perceiver。
- 现场身份推理由可审计状态服务维护，LLM 提取语义和选交互策略，不让 LLM 在无状态文本中独占身份真相。
- 与 `FaceRecognizer.known_faces` 必须用不同持久化空间和数据模型，避免弱身份误入强身份库。
- `WakenState` 当前过滤陌生人 left/not_found Signal；实现 encounter 生命周期时，让专用服务直接消费 Perceiver 事件，或增加不触发 Ghost 的内部事件通路。
- HeadTracker 按 `track_id` 迁移由 `visual-track-foundation` 负责；本 feature 只提交情境人物目标。
- `Vision.context_messages()` 每次给整张画面，无结构化位置描述。身份服务需从 `Perception.positions` 直接读 bbox/center，生成左/中/右提示。
- 长期 PersonCard 保存必须单独策略；不把每次听到的姓名自动写 `SimpleMemory.autobiographical_memory.md`。