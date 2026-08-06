---
created: 2026-08-06
depends: []
description: moshi 当前把整份课程大纲 + 当前章正文经 context_messages 每帧常驻注入,占用大量上下文。 改为不 pin 正文,靠现有
  file_editor:view 按需读取、Observe 进 history(丢失可重拉)。 路径清单上移 channel 级 context 共享(所有状态可见)。
  课程数据经 load_course/create_course observe 进 history;章节正文按需 view。
milestone: null
priority: P2
status: in-progress
status_note: T1/T2 + D6 完成(正文与 overview 均移出 narrating/following;课程数据经 load_course/create_course
  observe 进 history),93 测试全绿;下一步 T3 真实课堂 dogfood
title: Moshi Course Context On Demand — 课程正文从 context_messages 移出,靠 file_editor 按需读取进
  history
updated: '2026-08-06'
---

# Moshi Course Context On Demand

> Use `moss features set-status moshi-course-context-on-demand <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

moshi 是 show_moshi 模式下的「魔师」导演 channel(`.moss_ws/apps/ui/moshi/moshi.py`),四状态
(default/authoring/narrating/following)的 context 由各自的 `_*_ctx` 注入。当前的问题:

1. **课程正文是每帧常驻的 pin**:authoring 注入 纪律 + 全量大纲(`_overview`,含 `course.body`)+
   章节索引 + 当前章正文(`_detail`)+ 可编辑清单;narrating/following 注入 纪律 + 全量大纲 +
   当前章正文。即使模型只说一句"嗯",整份课程内容也全量在场。
2. **占大头的是 `course.body`(大纲/素材/表演提示)与当前章 `chap.body`**,是稳定吃掉上下文的地板,
   成本与模型是否真的需要成正比,而模型每帧都要付。

目标:把「常驻 pin」换成「按需读取进 history」——正文只在需要时经 `file_editor:view` 拉取,
Observe 自然进 history,被压缩丢失后重拉即可。与仓库刚落地的 **memento-history-compaction**
(token 预算滑动窗口 + 异步压缩 + 可检索找回)哲学同构:课程正文不应是永久地板,应是预算内、
会老化、可重拉的。

## Design Index

- 讨论记录:本文「Key Decisions / Rejected」,来自 2026-08-06 与人的思路讨论;D1-D6 已落地。
- 相关前置:`memento-history-compaction`(2026-08-06 in-progress,T9 dogfood 剩)——
  history 已改为 ~10k token 预算窗口 + `<memento>` 摘要 preamble,直接决定"进 history"的语义。

## Key Decisions

### D1. 不建专用 read_overview/read_chapter 命令,复用现有 `file_editor:view`

moshi 目前只有 `load_course/create_course/create_chapter/next_chapter/jump_chapter` 五个命令,
没有读命令。`file_editor` 是 vendored 的通用通道(`src/framework/editor/`,来自 MOSShell),
已有 `view/create/str_replace/insert/undo_edit`。`view` 返回文件全文,Observe 进 history,
压缩丢失可重 view——和专用 read 命令效果等价,还白赚编辑能力。**平台不建重复轮子**。

### D2. context 里不加「用 file_editor 读正文」指引句

模型在 authoring 已经在用 file_editor 编辑,它知道这工具能读。塞指引是废话,省掉。

### D3. 路径清单上移 channel 级 context,所有状态共享

- **原案**是给 narrating/following 各补一行「当前章 → 路径」;实现前讨论改为**复用 `_editable_manifest`
  的全量路径清单,上移为 channel 级 context**(`channel.build.context_messages`,与「可加载剧本」清单并列)。
- **依据**:路径是「当前课程」的属性,不是状态机属性。框架每帧把 channel 级(main state)与当前 state
  两级 context 合并注入,一条机制同时服务 authoring(原清单)与 narrating/following(地图),不再两套并存。
- **authoring 零成本**:`_authoring_ctx` 删掉 `_editable_manifest()` 注入,channel 级自动覆盖。
- **narrating/following 由盲转明**:现在有全量绝对路径清单,按需 view 有目标可寻。
- **措辞保留 file_editor 提示并补检索句**:「(正文可按需用 file_editor:view 读取,path 参数用绝对路径)」。
  D2 只针对 authoring——模型已在用 file_editor 编辑,塞指引是废话;但 narrating/following 模型可能从未
  见过这个工具,需要检索入口,这是地图的一部分不是废话。
- **未加载课程时返回空**,default 硬地面态不挂地图。

### D4. 增量第一步:只删 `_lecture_ctx` 的 `_detail()`,保留 overview

即「load_chapter 不再把章节正文放进 context」,先观察模型行为再决定是否砍 overview。纯渲染层改动,
不碰存储和命令,回退容易。

### D5. 「进 history 会被压缩」是特性不是缺陷

compaction 落地后 history 是 ~10k token 滑动窗口 + preamble。正文进 history 后长课堂上会随窗口
滚动被折叠成 `<memento>` 摘要而"丢失"。旧机制下 pin 永久在场所以这是新风险,但方案反而因此成立:
**丢失可重拉,`file_editor:view` 就是找回机制**,和 memento「证据冻结可检索」同一模式。

### D6. 课程数据进 history:load_course/create_course 的 observe 直接返回 COURSE.md 全文

- **驱动**(2026-08-06 与人对齐):之前课程数据经 context_message 每帧披露(`_overview()` pin),load_course 的
  observe 只回「已加载」摘要——observe 说加载了、实际上课程数据并不在。改为:load_course 时直接把 course 里的
  COURSE.md 原文放进 observe,随 ghost 机制进 history;章节数据按需 `file_editor:view`。
- **load_course observe**:「已加载「show」。当前章:第1章「01-all」。章节正文按需用 file_editor:view 读取
  (path 见【课程文件】)。\n\n【COURSE.md 全文】\n{原文}」。**不重复列章节清单**——「(N章:chaps)」与
  【课程文件】的路径清单重复,删掉。
- **overview 移出 narrating/following**:`_lecture_ctx` 不再注入 `_overview()`,只留纪律。课程数据不再常驻
  context,与 D5「丢失可重拉」同构——被压缩后 `file_editor:view` COURSE.md 即可找回。
- **create_course 同改**:建课后同样把 COURSE.md 放 observe,否则「建课 → 切 narrating」无课程数据可读,不连贯。
- **_read_course_meta()**:用物理路径(`course_dir / COURSE.md`)读原文,与文件清单给 file_editor:view 的路径一致,
  **不走 storage 的 `{course}/_meta` 虚拟编码**——`_decode_path` 的 `_meta` 是资源层寻址约定(put/delete 用),
  这里直接读物理文件更直白。

## Rejected

- **建 read_overview/read_chapter 专用命令**:与 `file_editor:view` 功能重复(D1)。
- **context 加「用 file_editor 读正文」指引**:模型已知工具能力,废话(D2)。
- **保持 overview + detail 全 pin 现状**:每帧常驻成本高,与成本成反比地浪费。
- **一次性全砍(overview+detail+signpost 全去)**:narrating/following 无地图 → 模型盲讲,
  行为风险大;先增量(D4)。
- **narrating/following 什么都不补就删 detail**:模型不知道当前章文件名/路径,无法 view(D3)。
- **给 narrating/following 各补一行「当前章 → 路径」地图(D3 旧案)**:与 channel 级共享清单重复,
  同一件事两套代码,后续 next_chapter/jump_chapter 要跟着维护;上移共享是更优解。

## Implementation Notes

- **当前代码坐标**(moshi.py,已按 D3+D6 落地):
  - `channel.build.context_messages(self._file_map)`(as_channel):channel 级共享文件清单,
    与「可加载剧本」`_context_messages` 并列;未加载课程返回 `[]`,default 态不挂地图。
  - `_file_map()`(原 `_editable_manifest`):全量绝对路径(COURSE.md + 各章文件)+
    file_editor:view 检索提示;K8 每轮磁盘重读。
  - `_read_course_meta(name)`:物理路径读 COURSE.md 原文,供 load_course/create_course observe。
  - `load_course`/`create_course`:observe 返回「已加载 + 当前章 + 【COURSE.md 全文】」,课程数据进 history。
  - `_lecture_ctx(state_name)`:只留纪律,不再注入 `_detail()` 也不注入 `_overview()`——
    narrating/following 不 pin 章节正文、不 pin 课程数据。
  - `_detail()`:保留(仅 authoring 用),返回当前章正文。
  - `_overview()`:保留(仅 authoring 用),返回课程名 + 章节索引 + `course.body`。
  - `_narrating_ctx`/`_following_ctx`:只走 `_lecture_ctx`。
  - `_authoring_ctx`:含 overview+index+detail,已移除 manifest 注入(channel 级覆盖)。
- **实验观察点**(真实讲一节课):(1)模型是否知道自己在哪章;(2)讲之前是否主动
  `file_editor:view` 拉正文;(3)压缩丢课程数据/正文后是否重拉。D6 已把 overview 移出(课程数据走 observe),
  若盲讲/反复 view → 回退保留 overview 或 pin 当前章;若顺,继续。
- **附注**:`view` 每次返回整文件全文,章节文件特大时单次也不小,但优于 pin 每帧常驻;且天然契合
  「丢失→重拉」。可后续考虑 `view` 的切片/按需页,不在本 feature 范围。
- **验证入口**:真实 show_moshi 课堂 dogfood;纯渲染层改动,可先本地跑 channel 测试保回归。

## Task Breakdown

任务按依赖序编号 T1→T4(会话内 Task 列表同构,本表是持久副本)。每个任务是一个可
独立验证的提交边界;「依赖」= 前置任务,编号即执行顺序。T4 是 gate 任务,只在 T3
dogfood 结论出来后才可开工。

| # | 任务 | 依赖 | 验证 |
|---|---|---|---|
| T1 | `_lecture_ctx`(moshi.py)去掉 `_detail()` 注入与 `with_detail` 参数(narrating/following 不再 pin 章节正文);`_editable_manifest` 上移为 channel 级 `_file_map`(`channel.build.context_messages`),authoring 移除原注入(D3/D4) | — | narrating/following context 无章节正文;channel 级文件清单(全量绝对路径)在所有状态可见;authoring 不再重复注入清单 |
| T2 | 改写 `test_state_machine.py`:`test_narrating_context_has_overview_and_detail` → 参数化 `test_lecture_context_has_file_map_no_chapter_body`(narrating/following);`test_plot_slot_survives_state_switch` 正文断言改清单断言;「可编辑文件」→「课程文件」;新增「正文不在 context、路径行在」断言。D6 后续:「概况不在 context」断言 + 新增 `test_load_course_observe_returns_course_meta` | T1 | `apps/ui/moshi/.venv/bin/pytest apps/ui/moshi/tests/` 全绿(93 passed) |
| T3 | 真实课堂 dogfood:模型是否知道当前章、讲课前主动 `file_editor:view` 拉正文、压缩丢正文后重拉 | T1 | 三项观察记录;产出 T4 决策 |
| T4 (gate) | D6 已提前决定 overview 移出(课程数据经 load_course observe 进 history);T3 dogfood 验证盲讲/反复 view 风险,必要时回退(保留 overview 或 pin 当前章) | T3 | dogfood 结论落文档 |

### Dogfood 后决策点(U1-U4,不阻塞 T1,T3 产出结论后再定)

- **U1 overview 是否移出**:已决定(D6)——overview 随 load_course observe 进 history,narrating/following 不再
  pin。T3 dogfood 若发现盲讲/反复 view,再考虑保留 overview 甚至只 pin 当前章。
- **U2 authoring 是否同样处理**:编辑流需要持续可见当前内容,倾向保留 overview pin、章节正文可后续
  按需。暂不做,等 narrating/following 验证后再定。
- **U3 切章命令 Observe 是否附正文**:load_course 已落地(D6)——observe 返回 COURSE.md 全文(课程数据,进 history);
  next_chapter/jump_chapter 暂不附章节正文,当前设计不建,可选增强。
- **U4 地图行只列当前章,还是顺带全量章节索引**:已落地为 **channel 级全量清单**(D3 新案)——COURSE.md
  + 所有章节绝对路径,所有状态共享;比单行贵几行小文本,但换来一条机制、authoring/narrating/following
  全覆盖。不再单列。