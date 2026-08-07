---
created: 2026-08-06
depends: []
description: moshi 当前把整份课程大纲 + 当前章正文经 context_messages 每帧常驻注入,占用大量上下文。 改为不 pin 正文,靠现有
  file_editor:view 按需读取、Observe 进 history(丢失可重拉)。 路径清单上移 channel 级 context 共享(所有状态可见)。
  命令只给位置与读取指引,内容一律 file_editor:view(课程元数据与章节正文);已删除 current_chapter/next_chapter/jump_chapter
  位置影状态,authoring 同样 on-demand。
milestone: null
priority: P2
status: in-progress
status_note: T1/T2 + D6-D9 完成(正文与 overview 均移出;命令只给位置、无 file_editor 指引——只暴露路径;删除
  current_chapter/next_chapter/jump_chapter 影状态,authoring 同步 on-demand;删【当前课程】行、文件清单改【当前课程文件】),
  91 测试全绿;下一步 T3 真实课堂 dogfood
title: Moshi Course Context On Demand — 课程正文从 context_messages 移出,靠 file_editor 按需读取进
  history
updated: '2026-08-07'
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

- 讨论记录:本文「Key Decisions / Rejected」,来自 2026-08-06/07 与人的思路讨论;D1-D7 已落地。
- 相关前置:`memento-history-compaction`(2026-08-06 in-progress,T9 dogfood 剩)——
  history 已改为 ~10k token 预算窗口 + `<memento>` 摘要 preamble,直接决定"进 history"的语义。

## Key Decisions

### D1. 不建专用 read_overview/read_chapter 命令,复用现有 `file_editor:view`

moshi 当时只有 `load_course/create_course/create_chapter/next_chapter/jump_chapter` 五个命令
(D7 已删 next_chapter/jump_chapter),没有读命令。`file_editor` 是 vendored 的通用通道
(`src/framework/editor/`,来自 MOSShell),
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
  见过这个工具,需要检索入口,这是地图的一部分不是废话。**(D8 推翻此句——检索入口全删,只暴露路径。)**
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

### D7. 删除 current_chapter/next_chapter/jump_chapter——位置影状态,纯 on-demand(D6 超集,推翻 D6 的 observe dump)

- **驱动**(2026-08-07 与人对齐):on-demand 世界里「当前章」是影状态——内容经 file_editor:view 进 history,
  位置由模型实际 view 了什么决定,而系统观测不到 view 活动(file_editor 是另一条 channel,不回调 moshi),
  槽必然与真实讲课位置漂移。给清单加「◀ 当前章」标记也救不了:标记的准确性依赖 next_chapter 被调用,
  但内容来自 view,模型没理由调它——槽一旦漂移,标记就从提示变成误导。
- **删除范围**:`current_chapter` 字段、`_chapter_pos`、`_refresh_course` 的重解析、`next_chapter`/`jump_chapter`
  命令与三处注册、`_detail()`(authoring 的 pin 同步移除——authoring 也变 on-demand,编当前章前先 view)。
- **load_course/create_course observe 改纯指引**:不再 dump 【COURSE.md 全文】(删 `_read_course_meta`),
  只给「已加载 + N章 + file_editor:view 指针(COURSE.md + 起始章)」——命令只声明位置与指引,内容一律 view。
- **收益**:命令只剩 load_course/create_*/switch_state,一条规则「命令=加载与声明,内容一律 view」,无影状态要维护;
  authoring 是最后一个「每帧 pin 整章正文」的地方,砍掉后 on-demand 哲学贯彻全员。
- **代价**:authoring 编当前章多一记 view;模型位置追踪归自己,压缩后靠 view 重新定位——正是 T3 要验的
  (观察点①从「知不知道槽」改为「会不会 view 认章/自己声明章节」)。

### D8. file_editor 指引句全删——只暴露路径(超越 D3 的措辞保留)

- **驱动**(2026-08-07 与人对齐):D3 曾给 narrating/following 保留检索句「(正文可按需用 file_editor:view
  读取,path 参数用绝对路径)」当入口。人指出:模型会正确使用 file_editor:view,指引是噪音——**只暴露 path
  出去就好**。D2(不加读取指引)由 authoring 推及全员。
- **改动**:`_file_map` header 改为「【当前课程文件】」;load_course/create_course/create_chapter 的 observe
  只列「文件→路径」,不写「用 file_editor:view 读取」。
- **依据**:path 本身就是检索入口——模型见绝对路径自会 view;指引重复工具能力,是 D2 同一逻辑的全员化。

### D9. 删【当前课程】行——清单是唯一事实源,`◀ 当前` 标记表明已加载

- **驱动**(2026-08-07 与人对齐):「【当前课程】show(2章)」行与清单里的「show ◀ 当前」重复——
  同一门课在两处声明。清单带 `◀ 当前` 标记已能表明哪门课已加载,【当前课程】行冗余,删掉。
- **改动**:`_context_messages` 不再生成 `course_line`;清单保留 `◀ 当前` 标记逻辑;
  `_file_map` header 改名「【当前课程文件】」。
- **依据**:清单是唯一事实源——未加载时清单无标记即知当前无课;加载后标记 + 文件清单双重印证。

## Rejected

- **建 read_overview/read_chapter 专用命令**:与 `file_editor:view` 功能重复(D1)。
- **context 加「用 file_editor 读正文」指引**:模型已知工具能力,废话(D2)。
- **保持 overview + detail 全 pin 现状**:每帧常驻成本高,与成本成反比地浪费。
- **一次性全砍(overview+detail+signpost 全去)**:narrating/following 无地图 → 模型盲讲,
  行为风险大;先增量(D4)。
- **narrating/following 什么都不补就删 detail**:模型不知道当前章文件名/路径,无法 view(D3)。
- **给 narrating/following 各补一行「当前章 → 路径」地图(D3 旧案)**:与 channel 级共享清单重复,
  同一件事两套代码,后续 next_chapter/jump_chapter 要跟着维护;上移共享是更优解。
- **给文件清单加「◀ 当前章」标记**:槽的准确性依赖 next_chapter 被调用,on-demand 下模型没理由调,
  槽与真实位置漂移后标记反而误导;且内容仍靠 view 进 history,标记不带来内容(D7)。
- **保留 load_course dump COURSE.md、只给 next/jump 补路径(拓扑不对称)**:命令要么给内容要么不给,
  模型要学两套规则;且 dump 的内容迟早被压缩掉、还得重 view,是不值得的 hedge(D7)。

## Implementation Notes

- **当前代码坐标**(moshi.py,已按 D3+D6+D7 落地):
  - `_context_messages`(as_channel):channel 级共享**单一 provider**——「可加载剧本」清单
    与 `_file_map`(当前课程文件清单)同源合并;未加载课程文件清单返回 `[]`,default 态不挂地图。
  - `_file_map()`(原 `_editable_manifest`,返回纯文本并入 `_context_messages` **单条**消息):
    全量绝对路径(COURSE.md + 各章文件);K8 每轮磁盘重读。(D8:无检索指引,只暴露路径)
  - `load_course`/`create_course`/`create_chapter`:observe 只给「已加载/N章 + 文件→路径」
    (分别指向 COURSE.md + 起始章、COURSE.md、新建章节文件),不 dump 内容、不附读取指引——命令只声明位置(D7+D8)。
  - `_lecture_ctx(state_name)`:只留纪律,不注入任何课程数据(D7 删除 current_chapter 后无 `_detail` 可注入)。
  - `_overview()`:保留(仅 authoring 用),返回课程名 + 章节索引 + `course.body`。
  - `_chapters_index()`:保留(仅 authoring 用),返回章节状态索引。
  - `_narrating_ctx`/`_following_ctx`:只走 `_lecture_ctx`。
  - `_authoring_ctx`:含 overview + index,已移除 manifest 注入(channel 级覆盖)与 `_detail()`(D7)。
  - **已删除(D7)**:`current_chapter`、`_chapter_pos()`、`_refresh_course` 重解析、`next_chapter`/`jump_chapter`、
    `_detail()`、`_read_course_meta()`。
- **实验观察点**(真实讲一节课):(1)模型是否会 `file_editor:view` 认章/自己声明章节位置(无系统槽,
  压缩后靠 view 重新定位);(2)讲之前是否主动 `file_editor:view` 拉正文;(3)压缩丢课程数据/正文后是否重拉。
  若盲讲/反复 view → 记录行为,必要时回退(保留 overview、pin 当前章或恢复 next_chapter);若顺,继续。
- **附注**:`view` 每次返回整文件全文,章节文件特大时单次也不小,但优于 pin 每帧常驻;且天然契合
  「丢失→重拉」。可后续考虑 `view` 的切片/按需页,不在本 feature 范围。
- **验证入口**:真实 show_moshi 课堂 dogfood;纯渲染层改动,可先本地跑 channel 测试保回归。

## Task Breakdown

任务按依赖序编号 T1→T4(会话内 Task 列表同构,本表是持久副本)。每个任务是一个可
独立验证的提交边界;「依赖」= 前置任务,编号即执行顺序。T4 是 gate 任务,只在 T3
dogfood 结论出来后才可开工。

| # | 任务 | 依赖 | 验证 |
|---|---|---|---|
| T1 | `_lecture_ctx`(moshi.py)去掉 `_detail()` 注入与 `with_detail` 参数(narrating/following 不再 pin 章节正文);`_editable_manifest` 上移为 channel 级 `_file_map`(`channel.build.context_messages`),authoring 移除原注入(D3/D4);D7 后续删除 `current_chapter`/`next_chapter`/`jump_chapter`/`_detail`,load_course/create_course observe 改纯指引(D8:只给文件→路径,无读取指引) | — | narrating/following context 无章节正文、无章节命令;channel 级文件清单(全量绝对路径)在所有状态可见;authoring 无正文 pin、无影状态 |
| T2 | 改写 `test_state_machine.py`:`test_narrating_context_has_overview_and_detail` → 参数化 `test_lecture_context_has_file_map_no_chapter_body`(narrating/following);「可编辑文件」→「课程文件」;新增「正文不在 context、路径行在」断言。D6/D7 后续:删除命令可见性/next_chapter/authoring 正文 pin 测试,新增 `test_load_course_observe_points_to_files` 与 `test_file_map_sees_externally_added_chapter` | T1 | `apps/ui/moshi/.venv/bin/pytest apps/ui/moshi/tests/` 全绿(90 passed) |
| T3 | 真实课堂 dogfood:模型是否会 view 认章/声明位置(无系统槽)、讲课前主动 `file_editor:view` 拉正文、压缩丢课程数据/正文后重拉 | T1 | 三项观察记录;产出 T4 决策 |
| T4 (gate) | D6/D7 已提前决定 overview 移出、影状态删除;T3 dogfood 验证盲讲/反复 view 风险,必要时回退(保留 overview、pin 当前章或恢复 next_chapter) | T3 | dogfood 结论落文档 |

### Dogfood 后决策点(U1-U4,不阻塞 T1,T3 产出结论后再定)

- **U1 overview 是否移出**:已决定(D6+D7)——narrating/following 不 pin overview,课程数据按需 view COURSE.md。
  T3 dogfood 若发现盲讲/反复 view,再考虑保留 overview 甚至只 pin 当前章。
- **U2 authoring 是否同样处理**:已决定(D7)——authoring 同步 on-demand,不再 pin 章节正文,编辑前 view。
- **U3 切章命令 Observe 是否附正文**:已随 D7 关闭——next_chapter/jump_chapter 已删除;load_course/create_course
  observe 也只给 file_editor:view 指针,不附任何正文。
- **U4 地图行只列当前章,还是顺带全量章节索引**:已落地为 **channel 级全量清单**(D3 新案)——COURSE.md
  + 所有章节绝对路径,所有状态共享;比单行贵几行小文本,但换来一条机制、authoring/narrating/following
  全覆盖。不再单列。