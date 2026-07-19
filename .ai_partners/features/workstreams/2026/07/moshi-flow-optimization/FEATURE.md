---
created: 2026-07-16
depends:
- outline-five-state-course
description: moshi 备课/换课/上屏全流程优化：修课程身份别名与双草稿标记两个正确性 bug； 编排性不变量沉进代码（回默认自动卸载、建课自动加载、态内换课）；authoring
  纪律重写为"屏幕是第一表达介质"——大纲协商/草演全程画布即兴，嘴=短评、 屏=草稿、盘=定稿。源自 07-16 静夜思备课实机 transcript 复盘。
milestone: null
priority: P1
status: in-progress
status_note: 第二轮落地：详文双轨契约（钉资产不钉API）+ 模板拆 templates/ 懒加载 + narrating/following 消费端接线，68
  测试全过；Decision 1/2/3 全部落地（app + framework + 统一命名），name 唯一身份、description 可选、
  撞车查重删除、建课自动加载、unload 自动卸载、Course.title/CourseMeta.title 删除，69 测试全过；待真机
  验收草演落盘与重讲复现
title: moshi 流程优化
updated: '2026-07-17'
---

# moshi 流程优化

> Use `moss features set-status moshi-flow-optimization <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

07-16 实机备课「静夜思」的 transcript（备课→换课→大纲协商→试讲请求全流程）
暴露出一组系统性问题，按性质分三层：

1. **正确性 bug**：新建课程 description 出现双【备课中】；模型对同一门课
   反复调 load_course 四次（每轮上下文都告诉它"当前课程是另一门"）。
2. **机制缺位**：确定性流程（建课后必 load、回默认必 unload、换课三段跳）
   写成状态纪律散文让模型执行——模型真的忘了 unload，"硬地面态绝不挂课"
   不变量首次行使即被违反；模型大量思考耗在流程合规推演而非课程内容。
3. **交互设计**：人要"从一开始就充分页面交互，不要大段文字讲解"，但大纲
   协商全程是对话 markdown 列表，屏上只有两张装饰图；"演示一遍"在状态机里
   无合法路径（narrating 要详文，详文还没写），模型空转整页 thinking。

三层共同的根因模式：**用展示字段承担身份职责、逼 AI 在无信息时编造参数、
用纪律散文替代码干活、纪律把"画面"窄化成"素材图片"**。

## Design Index


- 前序 feature：`outline-five-state-course`（五状态模型本体，本 feature 是其试运行反馈的第二轮）

## Key Decisions

### 1. 课程身份 = 目录名，杀掉 title 反查（正确性修复）

**根因链**：`create_course(name, description)` 强制要求 description，但建课
时课还没内容，模型只能编造（填了"【备课中】"）→ 模板又自己前置一个标记 →
双标记；课程级 meta `title=description`，`_current_course_name()` 靠 title
反查课程名 → 两门草稿课 title 同为"【备课中】【备课中】"，反查永远命中
列表靠前的那门 → moshi_state / moshi_source / ◀当前 标记全部指错课 →
模型每轮看到"没加载成功"的假证据，防御性重载四次，且差点 edit 错课
（原文视图是另一门课的）。

**修复**：`Course` dataclass 增加 `name` 字段（目录名 = 唯一身份），
`_current_course_name` 删除，所有身份消费点改用 `course.name`；
load/unload/create 的 Observe 一律回显课程名而非 title。

**连带废除**："description 撞车查重"（存在理由是反查承重，随反查一起死）。

### 2. 机制不写草稿标记，description 可选（人拍板加码）

原方案是"模板独占写标记 + 剥掉调用方的标记"。人追加决定：**模板完全不写
【备课中】**——机制不强制任何草稿标记，AI 想标自己写。description 降为
可选参数，留空回退为课程名（.meta.md 的 description 非空校验保留）。
纪律里"备完去标记"改为"备完把 description 从课程名占位补成真简介"。

**教训（可泛化）**：命令参数逐个过"模型在调用那一刻真的掌握这个信息吗"——
不掌握的参数要么可选、要么删除，不要逼模型编造。

### 3. 编排性不变量沉进代码，纪律只管判断

- `switch_state("default")` 自动卸载课程（"硬地面态"从纪律承诺变代码保证）；
- `unload_course` 命令整个删除（自动卸载后无可达用例，少一个提示词表面）；
- `create_course` 落盘即自动装入剧情槽（"建后 load_course"编排消失）；
- authoring 态内直接换课/建课，不绕 default（人拍板：人明确要求就换，不确认）；
- `switch_state` Observe 从回吐整份状态 md 精简为一行（纪律已常驻 moshi_state
  层，transcript 里同一份 authoring.md 被重复注入三次）；
- states/*.md 同步删除全部编排散文（"三次独立调用""落地后 unload"等）。

**效果**：换备新课从 5 次调用 3 个来回降为 1 次调用；default 挂课类不变量
违反从"靠模型记住"变为不可能发生。

**原则**：不变量归代码，判断归纪律。纪律只约束需要理解人话的事
（什么时候该切态），不编排没有分支的固定序列。

### 4. 大纲协商上屏：策略选"纪律配方化"，硬编码渲染撤案

**探索路径**（三次转向）：
- 初案：moshi 窗口（Qt）硬编码"大纲板"，落盘即上屏 → 人质疑"除了硬编码
  还有什么策略"；
- 排查 reflex home 布局发现**能力早就齐了**：stream_texts（流式文本窗）、
  stream_diagrams（Mermaid）、charts、ping/boost/focus。transcript 里模型
  只用 images+boost 不是不能，是 authoring.md"画面优先"条款全是素材语汇
  （"选素材、排布局"），把"画面"定义成了图片——配方缺失，不是能力缺口；
- 人再约束：**纪律不得点名具体布局**（moshi 不与 reflex 布局耦合，理论上
  所有布局都应支持这些语义）→ 最终纪律只写语义动作（文本上屏/结构图/
  指点强调/并排对比/聚焦），具体命令按画布通道当前注入的布局说明现场取用。

**被拒方案**：① Qt 硬编码大纲板（杀即兴，且能力重复）；② moshi 机制钩子
自动投屏（_post_write 后推 reflex——屏幕变文件的死投影，违背"始终在动"；
留作实机漂移严重时的兜底）。

### 5. 三层介质语义：嘴 = 短评，屏 = 草稿，盘 = 定稿

中途曾拍板"提案也直接落盘"（.meta.md 接受中间态版本），画布策略成立后
**撤回**：中间态的载体是屏上大纲，不是文件。提案在屏上迭代，人点头一行
edit 落盘一行——磁盘恢复"写进去的都是确认过的"干净语义。

### 6. authoring.md 重写（07-16 落地）

- 入场先接课："静默待命"→"先立工作台"（接课即把大纲以文本上屏）；
- "画面优先"→"**屏幕是第一表达介质，嘴是旁白**"：硬判据"每轮发言至少
  一个画布动作，说话屏幕不动 = 违反一轮一事"（人确认不算激进）+ 分场景
  配方（大纲协商/指点/结构图）；
- 新增 **草演** 态内条款（填补"演示一遍"的路径空洞）：整体演示意图 +
  详文未写触发；沿大纲行走一行一停；委托模式连续走；**草演即起草**——
  人点头的即兴话术直接落盘成详文（试讲即生产，不是彩排赠品）；
- 出口"完整试讲"加前置判据：详文已落盘才切 narrating，未写走态内草演。

### 7. 详文双轨：钉资产不钉 API（07-16 第二轮，排演可复现）

**问题**：02.md 实录显示草演调教出的节奏编排（图序、轮动、ping、停顿）落盘时
全部丢失——01-all.md 只存了台词散文。根因三处共振：①"草演即起草"措辞里
"话术"把落盘范围窄化成嘴上的话；②详文无格式契约，模板示例节是纯占位；
③narrating/following 纪律只有"素材索引联想选材"，存了指示也没人读。

**格式契约**（一句话）：**正文 = 台词，照念；独立行【…】= 语义舞台指示，
照做不念。** 详细度定位在"桃花源记全钉 CTML"与"静夜思裸台词"之间，
按维度拆：

- **素材：钉死**——指示写 `语义名（locator）`，locator 直接入正文，杜绝重讲时
  随机联想到别的素材；引入动作（上屏/入场）带 locator，操作台上已有素材
  （指点/聚焦）只用语义名。
- **动作/构图：语义**——幕/布局、上屏/入场/并排/指点/聚焦/清场；不写渲染命令
  原文、不用 image:0 位置引用（换布局即悬空）。原则：**钉资产，不钉 API**——
  排演确认的"什么"全钉死，"怎么渲染"交给重讲时的布局说明现场翻译。
- **布局：是排演资产**——课程级写 .meta.md 表演提示，节内换景走【幕】指示。
  （决策 4"不点名布局"的约束对象是状态纪律，不是剧本。）
- **节奏：【停一拍】**——拍不用秒（重讲语速不同，秒是假精度）；narrating 照停，
  following 下节奏类指示无效（节拍器是人）。

**三消费端接线**：authoring 草演落盘"话术+画面动作+停顿"三件套；narrating
"详文即排演定稿"（台词照念、指示照做、locator 直用），无指示段落才回落**本课**
素材索引联想；following 新增"对位跟随"——人念到哪句，把排演配给这句的画面
做出来。素材索引降级为素材总表 + 脱稿兜底范围，退出正确性关键路径
（索引空着课也能复现）。

**连带修复**：模板注释"write 本文件为节骨架"与 authoring 写文件判据
（"没有非 write 不可的时刻"）自相矛盾——立骨架改为一次 edit 替换示例节，
顺带保住章头契约注释（write 全文重写会丢）。素材索引模板表格化
（语义名 | locator | 说明，参照桃花源记素材表）。

**样本澄清**：「我的眼睛」是手工清理过的遗留数据，非五状态管线产物，
不作格式参考；桃花源记/蓝月审判是 pre-五状态形态（frontmatter + 钉死 CTML +
next_chapter），建议标记 legacy 不迁移不兼容（待人最终确认）。契约的第一个
真样本 = 静夜思实机重新草演落盘。

**被拒方案**：①机制自动捕获草演命令流写进文件（死投影镜像：录进 UI 超时
噪声、钉死渲染指令、丧失策展判断）；②指示内嵌 CTML 特效逃生舱（语义词汇
已覆盖实录全部动作，撞上表达不了的效果应补词汇，不开口子）。

### 8. 脚手架模板拆出代码，懒加载（07-16 第二轮）

`_META_TEMPLATE`/`_CHAPTER_TEMPLATE` 从 course_storage.py 拆到
`templates/course_meta.md` + `templates/course_chapter.md`（与 states/ 平级，
性质区分：states 是运行时注入提示词，templates 是脚手架素材）。每次
create_course 懒加载——改模板即生效，不必重启 app，与 states/*.md 的
可编辑性对齐。模板示例节用"叶子"意象（呼应 authoring.md 既有示例），
演示台词/指示织法，写第一个真实节时整节替换。

## Implementation Notes

- 改动文件（第一轮）：`apps/ui/moshi/{course.py, main.py, src/course_storage.py,
  states/*.md, tests/test_course_write.py}`。
  磁盘遗留双标记数据（我的眼睛/静夜思）已手工清为课程名占位。
- 改动文件（第二轮，决策 7/8）：`apps/ui/moshi/templates/{course_meta.md,
  course_chapter.md}`（新建）、`src/course_storage.py`（模板改懒加载）、
  `states/{authoring,narrating,following}.md`（详文双轨/排演定稿/对位跟随）、
  `tests/test_course_write.py`（脚手架断言钉契约）；68 测试全过。
	- 改动（决策 1/2/3，07-17）：
	  - app 侧：`apps/ui/moshi/main.py`（`_course_name()` → `course.name`、
	    `_current_course_name()` 删除、`create_course` 落盘即 `_load_course` 绑定剧情槽 +
	    description 降为可选、`unload_course` 命令 → `_default_startup` 自动卸载钩子）、
	    `tests/test_state_machine.py`（`unload_course` 引用迁移到 `switch_state("default")`）；
	  - 框架侧：`src/framework/resources/course.py`（`create_course` description 可选 +
	    空值回退课程名、撞车查重删除、docstring/注释去反查语汇）、
	    `tests/test_course_write.py`（`test_create_course_duplicate_description`
	    → `test_create_course_same_description_no_longer_conflicts`）；
	- 改动（统一命名 name-only，07-17）：`course.py`（`Course.title`/`CourseMeta.title` 删除，
	  `CourseMeta.description` 新增）、`main.py`（`_overview` 不再读盘取 description 做标题、
	  `_refresh_glyph`/`context_messages` 用 `course.name`、`_scan_from_storage` 存 description）、
	  `src/framework/resources/course.py`（课程级 `title=course_name`、`description` 回退值清空）、
	  `tests/test_state_machine.py`（`CourseMeta` 构造去 title）；69 测试全过。
- **待验证**：真机跑一遍"备新课→大纲上屏协商→草演→按新格式落盘→切
  narrating 重讲→following 对位跟随"，逐条验收；重点看：①模型会不会把
  【指示】念出声；②草演落盘是否真的三件套齐全；③following 对位是否成立。
  narrating/following 均未实测过。验收时注意 reflex context 的观测丰富度——
  若 layout state 只报"text:0 存在"不带内容摘要，模型几轮后会忘记屏上
  写过什么，场景连续性会断。
- **升级路径（不轻易走）**：若实机模型仍念出【指示】，下一档才是机制化
  （渲染视图对【】行折叠/染色）；若语义动词表达不了某效果，补词汇表
  而非开 CTML 逃生舱。
- **已知小缺口**：reflex 文本窗无原地 update（charts 有 update_charts），
  屏上大纲每改一行要关旧开新，会闪。先凑合，实机节奏验证后再决定是否
  给 reflex 提 update_texts（唯一值得动 reflex 的小改动）。
- **后续推广**：narrating/following 的素材偏向已随决策 7 一并修正；
  discussing.md 如有同样"素材语义索引联想"措辞，验证有效后同步。