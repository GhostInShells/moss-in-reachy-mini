---
created: 2026-07-13
depends:
- semi-scripted-course-model
description: 基于互动而非 prompt 的备课路径：逐拍导演循环（AI 试讲/人排练双档位）、 通过即存档、take→字段蒸馏、素材缺口慢回路、终验彩排。
milestone: null
priority: P2
status: abandoned
status_note: 随 SCORE 路线废止;备课简化为产出大纲/剧本/拓展三件套,归 outline-five-state-course
title: 互动式备课（逐拍导演）
updated: '2026-07-14'
---

# 互动式备课（逐拍导演）

> Use `moss features set-status interactive-course-authoring <status> -m "note"` to update state.

## Motivation

现状备课 = 手写 .md，痛苦且节奏靠想象。核心诉求是**基于互动的备课**：人不描述想要什么效果，
而是看着画布上真实演出来的效果说"通过"或"改"。reflex 画布本身就是所见即所得的预览面——
备课试拍和讲课渲染是同一套 CTML 驱动同一块画布，备课只多了"写回谱子"。

完整讨论记录：[../semi-scripted-course-model/design/MOSHI_COURSE_DESIGN.md](../semi-scripted-course-model/design/MOSHI_COURSE_DESIGN.md) 第五节（逐拍导演式，已拍板）。

## Design Index

- 总设计：[../semi-scripted-course-model/design/MOSHI_COURSE_DESIGN.md](../semi-scripted-course-model/design/MOSHI_COURSE_DESIGN.md) 第五节（流程/锚点七类/DoD）
- Key design documents: `design/`
- Key discussion records: `discuss/`

## Key Decisions

- **备课路径 = 逐拍导演式**：目标 → 素材前置 → AI 分 beat 出大纲 → 人验收大纲（必经步骤）→
  逐拍"试讲-提意见-重演-通过-存档" → 终验彩排。
  **拒绝**：整场录制后批量蒸馏（原范式 C）——回放/标注 UI 工程量前置；逐拍验收即存档
  保留了"字段来自真实 take"的内核，把蒸馏粒度从整场降为单拍。
  **拒绝**：继续基于 prompt 手写——节奏靠想象，正是本 feature 要消灭的现状。
- **双档位循环，按拍的 speaker 翻转话筒方向**：ai 拍 = AI 试讲人审；human 拍 = 人排练念、
  AI 跟随渲染、人修正锚点。同一台备课引擎的两个档位。
- **通过即存档，锚点免费**：人说"通过"那刻，刚演完的 take 即该拍 ground truth——
  实际 CTML 就在工作 context 里（逐拍存档使蒸馏窗口 = 工作记忆窗口），字段直接蒸馏
  不重新想象；节奏数字（停留/静默时长）由人验收时口头声明（"停个四秒左右"），
  不做机器测量（TRACE 已撤销，见总设计第九节）。hard/soft 由验收时人的显式声明给出
  （"停顿钉死，台词随你"= 一句话两个字段）。存档出处注记用 moment_id 指回 Conversation。
- **v0 存档走旁路**：AI 直接写 `.moss_ws/assets/moshi_courses/` 下的文件，
  `CourseResourceStorage` 写回后补。
- **双回路解耦**：节奏磨合（快回路）与素材生成（慢回路）分开收敛，谱子是同步点——
  素材缺口挂在对应 beat 上当 TODO 注记。
- **备课完成的定义（DoD）**：快回路收敛（大纲可通读、每个 hard 拍 cue+stage 齐且真实演过）+
  慢回路收敛（素材缺口清零、语义描述入索引）+ 终验彩排通过。
- **不依赖 speaker-handoff-rhythm**：备课时 human 拍只需自由跟随（《你说我画》已验证），
  cue 在备课中被创造；cue 匹配是演出时的事。

## Implementation Notes

- 逐拍通过验证不了拍间衔接——每拍局部最优可能连起来割裂，终验彩排不能省，人只看衔接。
- "AI 自动分 beat"是全流程唯一凭想象的环节，大纲验收要写进流程，不靠 AI 自觉。
- 排练中要捕捉的七类锚点见设计文档；其中导演指令/认可信号/段落记号都是人自然说出的话，
  在验收当刻就被当场蒸馏进谱——不需要标注 UI，也不需要录音笔（TRACE 已撤销，见总设计第九节）。