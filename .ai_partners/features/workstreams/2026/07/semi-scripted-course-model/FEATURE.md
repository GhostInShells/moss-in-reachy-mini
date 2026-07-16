---
created: 2026-07-13
depends: []
description: 课程数据的表示与供给：SCORE 谱格式（beat/hard/soft/speaker）、渐进披露切片、 素材语义索引。剧本线三问题中"保存格式"的地基
  feature。
milestone: null
priority: P1
status: abandoned
status_note: 被 outline-five-state-course 取代:SCORE 逐拍格式过度设计,简化为大纲+五状态运行时;讨论记录留作考古
title: 半自由课程模型（SCORE 格式）
updated: '2026-07-14'
---

# 半自由课程模型（SCORE 格式）

> Use `moss features set-status semi-scripted-course-model <status> -m "note"` to update state.

## Motivation

现有课程格式是两个极端：桃花源记逐句钉死字面 CTML（换 layout 全本报废、AI 零自由度、
人没法读），《你说我画》完全无锚点（节奏不可保证）。需要一个中间态：**既保留关键节奏点，
又留给 AI 自由度**。格式是剧本线的地基——备课（interactive-course-authoring）产出它、
讲课（speaker-handoff-rhythm）消费它、岔题回归靠它的坐标系。

格式要同时伺候四个消费者：备课的人（可读可改 diff 友好）、备课的 AI（可局部改写）、
演出的 AI（省 context、知道哪些死的哪些活的）、演出中的意外（有"我在哪、怎么回去"的坐标系）。

完整讨论记录：[design/MOSHI_COURSE_DESIGN.md](design/MOSHI_COURSE_DESIGN.md)（2026-07-13 多轮，已拍板）。

## Design Index

- 总设计与选型讨论：[design/MOSHI_COURSE_DESIGN.md](design/MOSHI_COURSE_DESIGN.md)（横跨三个 feature，另两个 feature 引用至此）
- 测试计划：[design/TEST_PLAN.md](design/TEST_PLAN.md)（四道门 G1-G4 / 轻量轮次 R1-R4，格式定稿是测试的输出而非输入，2026-07-14）
- Key design documents: `design/`
- Key discussion records: `discuss/`

## Key Decisions

- **SCORE 谱 = 扁平 beat 流 + 排练记号**，chapter 降级为序列上的记号（rehearsal mark），
  不再是容器。每拍：cue（触发）/ stage（必到视觉锚点）/ free（自由度注记）+ `[hard]/[soft]`。
  **拒绝**：beat 图作为默认骨架（B 范式）——线性课被迫用图表达直线，失去时间轴直觉；
  分支需求用 beat 上按需的 `next:` 条件边表达。
  **拒绝**：任务简报式（D 范式）单独成立——节奏不可保证；但其写法被收编为 `free` 字段格式。
- **默认写语义舞台指示，裸 CTML 只作为例外 pin**（比范式选择更关键的正交决定）。
  依据：《你说我画》已验证 AI 能做语义→CTML 现场编译；桃花源记证明钉死 CTML 是恶果。
- **speaker 结构化进格式**：课程级默认（`.meta` 一行）+ beat 级覆盖；正文读法随 speaker
  （ai 拍=say，human 拍=expect）；cue 语义随 speaker（human 拍=待匹配语音片段，ai 拍通常省略）；
  相邻拍 speaker diff 即交接点。
  **拒绝**：纯提示词约束兼容双模式——三个断点（hard cue 是不同数据 / 常驻大纲需一眼可见话筒 /
  feature 3 状态机需结构化数据源）。
  **拒绝**：duet 第三值（拍内交替用更细的拍表达，需求长出来再说）。
- **渐进披露保留机制、换切片维度**：全谱大纲（每拍一行，带 `[H]/[A]` 标记）常驻 +
  当前 beat 窗口（前 1 拍/本拍/后 2 拍）全文。大纲常驻是岔题回归的前提。
- **TRACE 撤销（2026-07-13 追议，推翻同日早先拍板）**：不做任何排练/演出轨迹落盘。
  依据（第一性清算，见设计文档第九节）：逐拍验收即存档使蒸馏窗口 = 工作记忆窗口
  （take 的 CTML 刚输出就在 context 里）；节奏数字由人在验收时口头声明——人是唯一权威的
  节奏测量仪，语言分辨率即需求分辨率，机器毫秒精度是伪精度；跨 session 档案已由
  Conversation 全量持久化承载；provenance 用 moment_id 指回认知记录。
  TRACE 本是范式 C（整场批蒸馏）的器官，拍板改逐拍式时未随之重审。
  **复活条件**：出现"必须回看非当场轨迹"的真实场景（如无人值守演出复盘、跨场 cue 延迟
  统计调优），或节奏字段出现亚秒级需求（如音乐卡点自动化）——届时字段再从真实需求长出来。
- **素材语义索引归本 feature**：既是演出调度的前提，也是备课"素材前置"规划的前提。

## Open Questions

- 争论点 2（cue 精度：每拍精确 vs 默认虚化）——只影响 human 拍，归 speaker-handoff-rhythm
  排练实测，但结论会反写格式字段。
- chapter 兼容的实现方式：记号映射回轻量 chapter，vs moshi 学会读 SCORE + 老课程适配。
- `CourseResourceStorage` 写回（目前 put/delete 抛 NotImplementedError）：v0 备课走旁路
  直接写文件，storage 写回时机后定。

## Implementation Notes

- 零章节课程 bug：load 后硬编码指令推 `next_chapter`，空 `ordered_ids` 取 `[0]` 会
  IndexError（`apps/ui/moshi/main.py`）。《你说我画》用存根章节规避，SCORE 化时应根治。
- 现有素材 scheme：pil-image / local-webm / local-audio，jsonl 登记 description，
  多数 description 很薄（等于文件名）。《你说我画》meta 里的人工语义索引是参照样本。