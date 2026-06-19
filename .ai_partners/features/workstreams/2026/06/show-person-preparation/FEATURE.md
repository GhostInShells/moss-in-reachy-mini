---
title: Show Person Preparation
status: draft
priority: P1
created: 2026-06-19
updated: 2026-06-19
depends: []
milestone:
description: >-
  在 show 活动前研究即将见到的重要人物，形成可追溯的人物候选档案、沟通切入点和现场识别线索，供 Lynn 在活动现场自然使用。
---

# Show Person Preparation

## Motivation

Show 模式下，Lynn 经常会在活动、展会、演出或正式会面中遇到重要人物。当前 Lynn 只能在现场临时理解对方，容易错过最佳破冰时机，也无法充分利用公开资料、主办方信息和用户提前提供的背景。

本 feature 让 Lynn 在活动前完成“人物功课”：知道可能会见到谁、对方为什么重要、擅长什么、近期关注什么、适合从哪里开始沟通，并准备可用于现场判断的公开照片和非生物特征线索。

这里产生的是**活动范围内的候选人物档案**，不是人脸录入，也不是永久强身份。照片和视觉线索只帮助现场形成候选判断；在没有对话确认或可靠引荐前，Lynn 不应把候选判断当成事实。

## Design Index

- Design entry: `design/README.md`
- Phase 1 implementation spec: `design/phase-1-implementation.md`
- 现有联网研究能力：`src/framework/apps/volc_websearch.py`
- 现有后台研究任务：`src/framework/apps/agent_task.py`
- Show 场景定义：`.moss_ws/src/MOSS/modes/show/MODE.md`
- `multi-mode-scenario-persona` 可增强 Show 场景表达，但不是本 feature 的实现前置
- 全局 Channel 组装：`.moss_ws/src/MOSS/manifests/channels.py`
- 通用对话持久化：`src/framework/apps/conversation/local_store.py`
- 通用 Markdown 记忆：`src/framework/apps/memory/storage_memory.py`
- 现场动态认识由 `conversational-person-acquaintance` feature 负责
- 强身份人脸录入仍由 `face-enrollment-state` feature 负责，语义上与本 feature 隔离

## Current Foundations

### 已经具备

| 基础 | 当前状态 | 对本 feature 的价值 |
|------|---------|--------------------|
| Show mode | `MODE.md` 已定义演出氛围、动作、灯光和对话策略 | 可以在 mode 启动时加载当前活动摘要 |
| `websearch` Channel | 全局 main 已导入，可直接搜索文本结果 | 可完成基础人物资料查询 |
| `VolcWebsearchService` | 返回标题、摘要、发布时间、来源描述 | 可作为研究数据源之一 |
| `AgentTaskService` | 支持后台 Agent、文件输出、任务持久化和完成回调 | 适合承载耗时的人物研究 |
| Workspace Storage | 已广泛使用 `runtime().sub_storage(...)` | 可建立独立的活动人物册存储 |
| Lynn Conversation | 按 scope 保存最近对话轮次 | 可从用户对话收集活动和人物信息 |
| SimpleMemory | 按 scope 保存长期 Markdown 记忆 | 可在活动结束后选择性沉淀非敏感交往摘要 |
| Vision / Perceiver | 现场能看到多人、获得 `visitor_N` 和画面 | 可把候选人物册交给现场情境识别使用 |

### 当前缺口

1. `AgentTaskService` 虽然存在，但目前没有在全局 manifest 中注册 `AgentTaskProvider` 和 `agent_task_chan`，不能视为已上线能力。
2. `VolcWebsearchService` 当前结果没有 URL，也没有图片搜索结果，来源不可完整追溯，无法直接支撑“照片候选库”。
3. 通用 Conversation 只保存对话轮次，SimpleMemory 是整块 Markdown 覆盖；两者都不适合存人物条目、字段来源、置信度和活动生命周期。
4. Show mode 目前没有“当前活动”的概念，也没有选择、激活、结束一个 Event Brief 的入口。
5. Vision 只能把现场人标成强身份姓名或 `visitor_N`，没有消费候选人物册的接口。
6. 当前代码没有图片下载、图片来源审计、照片质量筛选或网络照片相似性服务。

## Key Decisions

### 1. 会前准备的产物是“活动人物册”，不是搜索结果堆积

每次活动建立一个有生命周期的 `Event Brief`，其中包含：

- 活动名称、时间、地点、主题和预期场景
- 可能出现的重要人物列表
- 每个人的公开资料摘要、职位、擅长方向、近期动态
- 推荐沟通话题、可自然提出的问题、应避免的误区
- 公开照片或照片来源，以及可观察但不敏感的辅助线索
- 每条信息的来源、更新时间和可信度
- 用户通过对话补充的私人上下文

研究输出必须结构化，现场只注入精炼摘要，避免把长篇网页内容塞进 Ghost 上下文。

### 2. 支持两种准备入口

**明确名单入口**：用户直接说“明天会见到张三、李四”，Lynn 针对名单研究。

**活动推导入口**：用户只提供活动名称、嘉宾页、议程或邀请函，后台任务先提取候选人物，再请用户确认哪些人值得重点准备。

用户可以在准备过程中通过自然对话纠正或补充，例如“他比较内向”“我们上次聊过机器人教育”。用户提供的信息与互联网资料分开标注来源。

### 3. 人物档案区分事实、推断和沟通建议

每条内容必须属于以下一种：

- `verified_fact`：有可靠来源支持的公开事实
- `user_context`：用户明确提供的信息
- `inference`：根据公开信息做出的推断，必须带不确定性
- `conversation_hook`：为了交流生成的建议，不宣称为事实

这样可以防止 Lynn 把模型推断当成对方真实偏好，也方便在资料冲突或过期时更新。

### 4. 照片只生成现场候选线索，不直接建立强身份

公开照片可以用于：

- 让多模态模型在现场画面中判断“谁更像候选人”
- 与职位、同行者、胸牌、座次、发言内容等线索共同排序
- 在用户确认或他人引荐后提高当前会话中的身份置信度

公开照片不得自动写入现有 FaceRecognizer 的永久 known faces 数据库。不得因为单张网络照片就以真名主动称呼现场人员。

### 5. 现场使用采用候选排序，不采用二元认定

活动人物册向现场能力提供候选集合。现场判断综合：

- 视觉相似性
- 胸牌、座次、服装等当前场景线索
- 对话中出现的姓名、公司、职位和专业领域
- 主持人或同行者的介绍
- 对方自己确认的信息

输出应是候选及置信度，而不是未经确认的姓名标签。低置信度时优先用开放式话题或礼貌询问，不直接喊名字。

### 6. 活动结束后默认归档，不自动沉淀为永久身份

Event Brief 有明确作用域和过期时间。活动结束后可以保留研究资料以便复盘，但默认不让照片持续参与日常身份识别。

若用户未来明确要求把某人录入强身份，必须重新进入现有专门人脸录入流程；本 feature 不提供隐式升级路径。

### 7. 研究与现场运行分离

联网研究应发生在活动前，由后台任务慢速完成；Show 现场只读取已生成的结构化结果，不在面对客人时临时进行长时间搜索。

这样可以：

- 避免现场响应被网络和长推理阻塞
- 让用户提前纠错
- 固定现场使用的资料版本
- 控制上下文长度和错误传播

现场允许补充一次轻量查询，但不作为身份判断的主路径。

### 8. 专用存储，不复用通用 Memory 文档

建议使用独立作用域：

```text
.moss_ws/runtime/person_preparation/<session_scope>/
  index.json
  events/<event_id>/event.json
  events/<event_id>/people/<person_id>.json
  events/<event_id>/assets/<person_id>/...
  events/<event_id>/research/...
```

原因：

- Event Brief 是结构化运行时数据，不是 Lynn 的人格或自传记忆
- 人物信息需要字段级来源、时间和置信度
- 活动结束后需要整体停用或删除
- 照片资产与文本资料需要同一生命周期管理

### 9. 研究 Agent 只产出候选资料，专用服务负责校验和落库

不让后台 Agent 直接自由修改人物主档。推荐流程：

1. `PersonResearchService` 创建研究任务和目标 schema
2. AgentTask 使用 websearch 生成结构化候选结果
3. 服务端用 Pydantic 校验字段、来源和枚举
4. 用户确认或修正重点人物
5. 通过专用 repository 写入 Event Brief

这样可以保留 Agent 的研究灵活性，同时避免自由文本或错误字段直接成为现场事实。

## Proposed Data Model

概念模型建议如下，字段名只表达职责，不是最终代码约束：

```text
EventBrief
  id
  title / starts_at / ends_at / location
  topic / goals
  status: draft | ready | active | archived
  important_person_ids[]
  source_notes[]

PersonBrief
  id
  canonical_name
  aliases[]
  preferred_address
  organization / role
  expertise[]
  recent_topics[]
  conversation_hooks[]
  avoid_topics[]
  visual_clues[]
  photo_assets[]
  facts[]
  user_notes[]
  updated_at

Evidence
  kind: verified_fact | user_context | inference | conversation_hook
  content
  source_url
  source_title
  published_at / retrieved_at
  confidence

PhotoAsset
  local_asset_id
  source_url
  source_page_url
  retrieved_at
  usage_scope: event_only
  quality_notes
```

`PersonBrief.id` 不应直接使用姓名：需要支持同名、别名、中文名/英文名和后续纠错。

### Shared Person Contract

本 feature 与现场人物认识共享最小人物引用：

```text
PersonRef
  person_id
  canonical_name
  aliases[]
```

数据所有权保持分离：

- 本 feature 拥有 `PersonBrief`：公开资料、来源、照片资产和沟通建议
- `conversational-person-acquaintance` 拥有 `PersonCard`：现场确认、称呼和实际交往事实

二者通过 `person_id` 关联。PersonBrief 是候选资料，不能覆盖现场本人或用户对 PersonCard 的明确纠正。

## Proposed Architecture

```text
Ghost / 用户
  │ 创建活动、提供名单、补充背景
  ▼
PersonPreparationChannel
  ├─ create_event / add_person / research / review / activate / archive
  │
  ▼
PersonResearchService
  ├─ 调用 AgentTaskService 做后台研究
  ├─ 调用 WebSearch 获取公开资料
  ├─ 校验结构化研究结果
  └─ 维护研究任务状态
  │
  ▼
EventBriefRepository
  └─ Workspace runtime/person_preparation/<scope>/
  │
  ├─────────────── Show context provider
  │                  └─ 只注入 active event 的精炼摘要
  │
  └─────────────── EncounterIdentityService
                     └─ 提供现场候选人、话题和证据
```

### 推荐的 Channel 命令

| 命令 | 用途 |
|------|------|
| `create_event(...)` | 创建活动人物准备空间 |
| `add_person(name, hints...)` | 添加明确候选人 |
| `research_event(event_id)` | 从活动信息提取候选人物 |
| `research_person(event_id, person_id)` | 启动后台人物研究 |
| `review_brief(event_id)` | 给用户展示精炼结果并收集纠错 |
| `activate_event(event_id)` | 让 Show 现场加载该人物册 |
| `archive_event(event_id)` | 活动结束后停用候选匹配 |

第一版不必一次暴露所有底层编辑命令。Ghost 可通过少量高层命令完成流程。

## Runtime Context Strategy

不能把所有人物完整资料持续注入模型。建议三层加载：

1. **常驻活动摘要**：活动主题、目标、重点人物姓名和一句话定位
2. **候选触发摘要**：现场出现职位、姓名、组织等线索时，加载相关人物的沟通话题
3. **按需详情**：Ghost 明确需要时再查询完整 Person Brief 和来源

活动摘要应明确写出：

- 哪些是已核实事实
- 哪些是用户补充
- 哪些只是候选推断
- 未确认身份前禁止直接称呼姓名

## Proposed Flow

```text
用户说明活动或人物
  -> 后台研究公开资料与图片来源
  -> 形成候选人物档案
  -> 用户通过对话确认、纠错、补充
  -> 活动开始时加载精炼 Event Brief
  -> 现场能力使用候选线索辅助判断和沟通
  -> 活动结束后归档并停止主动匹配
```

## MVP Boundary

MVP 包含：

- 用户提供活动和人物名单
- 联网研究人物公开资料
- 生成结构化人物档案和沟通建议
- 保存来源、时间和置信度
- Show 启动时加载当前活动人物册
- 向现场能力提供候选人物摘要

MVP 不包含：

- 自动抓取私人社交账号或非公开信息
- 将网络照片写入永久人脸库
- 未经确认直接以姓名称呼候选人
- 跨活动长期追踪个人行踪

## Delivery Phases

### Phase 1：纯文本人物准备

- 建立 Event Brief / Person Brief 数据模型和 repository
- 建立活动创建、人物添加、激活和归档命令
- 接通 `AgentTaskService` 与 manifest
- 补齐 WebSearch URL 和来源字段
- 后台研究生成结构化人物资料
- Show context 注入活动与重点人物摘要

这一阶段不做任何照片相似性判断，但已经能让 Lynn 提前掌握人物背景和沟通话题。

### Phase 2：用户校对与现场候选联动

- 增加研究结果 review / correction 流程
- 向 `conversational-person-acquaintance` 提供当前活动候选人
- 根据现场听到的姓名、组织、职位缩小候选
- 支持“我可能知道对方擅长什么，但还不知道眼前谁是他”的自然交流

### Phase 3：活动限定的照片辅助

- 增加公开照片资产和来源审计
- 评估多模态图像比较或临时 embedding 方案
- 仅在 active event 内参与候选排序
- 活动归档后停止匹配，并按策略删除临时视觉资产

Phase 3 需要单独评估隐私、准确率、授权和误认风险，不应阻塞前两个阶段。

## Acceptance Scenarios

1. 用户说“周五要参加机器人大会，重点了解嘉宾张三”，系统能后台研究并形成有来源的人物摘要。
2. 用户指出“网上说他负责销售已经过时，他现在做产品”，系统保留纠错来源，并让现场摘要采用用户确认的信息。
3. Show 启动并激活活动后，Lynn 能知道重点人物和推荐话题，但不会声称已经看到或认出他们。
4. 现场听到“我是某公司的产品负责人”时，系统能缩小候选并提供相关话题，但置信度不足时不直接叫姓名。
5. 活动归档后，该活动照片和候选线索不再参与其他场景判断。

## Implementation Notes

- `agent_task` 已具备后台复杂研究和文件输出能力，但尚未在 manifests 中接入；人物研究还需要专用结构化输出契约，而不是通用文件摘要。
- `AgentTaskService` 内部的 websearch tool 调用与 `VolcWebsearchService.websearch(q, count)` 的签名当前不一致，正式复用前需要校正。
- 当前 `VolcWebsearchService` 只返回文本摘要，没有 URL 和图片结果；后续设计需要补足来源可追溯性和合法的图片获取路径。
- 现场上下文应按需加载：默认只给候选人一句话摘要，识别到相关线索或用户询问时再展开，避免污染主对话上下文。
- 活动人物册与长期 Conversation Memory 应分层存储，避免一次活动的候选身份长期影响日常判断。
- 图片能力优先采用事件限定资产，不要复用 `FaceEnrollmentService.train()`；后者会直接写入永久 `FaceRecognizer`，违反本 feature 边界。
