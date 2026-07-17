---
created: 2026-07-14
depends: []
description: 剧本只写故事走向（大纲+章节），运行时由五个状态（默认/备课/AI讲/跟随讲/自由对话） + 显式口令切换承载；打断是气闸条款不成态。状态×剧情两轴正交：状态专属
  md 管行为纪律 （switch_state 注入），课程章节管剧情。无位置指针，位置由上下文推断。 取代剧本线三 feature 的重格式路线。
milestone: null
priority: P1
status: in-progress
status_note: 07-16 试运行反馈轮：三问题定位。方案 A 已落地（write→text__、edit→
  SEARCH/REPLACE 块单 text__、parse_search_replace_block 切分器、authoring.md 同步、
  16 新测试含真实 CTML 管线）。问题 ①（authoring 入场条款+Layer0 课程观测行）和
  ③（一轮一事条款）方案已议待实施。
title: 大纲 + 五状态课堂模型
updated: '2026-07-16'
---

# 大纲 + 五状态课堂模型

> Use `moss features set-status outline-five-state-course <status> -m "note"` to update state.

## Motivation

把 moshi 从"固定强剧本播放器"升级成"人机协同的讲课系统"。现状两个极端：
桃花源记逐句钉死 CTML（换 layout 全本报废、人没法读），《你说我画》完全无锚点
（节奏不可保证、无法互动切换）。需要中间态。

**前一轮尝试（已废止）**：SCORE 谱重格式路线（`semi-scripted-course-model` 及其两个
依赖 feature），把复杂度放在数据格式上（beat/cue/hard-soft/speaker 逐拍结构化）。
废止原因：过度设计——为未发生的需求定义字段。本 feature 用最小模型重启：
**复杂度从数据格式移到运行时状态纪律**。剧本退到"故事走向大纲"，
讲课的全部动态（谁讲、被打断、岔题、交接）由状态切换承载。
旧线的讨论记录（格式选型、TRACE 撤销的第一性清算）仅作考古参照，见旧 feature 的 design/。

2026-07-14 第二轮打磨（对照 M1 演示锚逐场景推演）将模型修订为 v2：
五态名单重组、气闸条款化、状态×剧情两轴正交。本文及设计文档均为 v2 结论。

## Design Index

- 五状态模型 v2（两轴模型、转移表、状态 md、测试方案）：[design/FIVE_STATE_DESIGN.md](design/FIVE_STATE_DESIGN.md)
- switch_state 指令 + 课程写通道（**单章口径，07-15 参数与格式收口**：单章
  决策与复活扳机、meta/chapter 分工与课程格式定稿（frontmatter 退场、四条
  硬约定）、load 与注入分离、指令显隐矩阵、context 按状态分形、备课原文视图、
  create/write/edit/unload 四命令、写前预检 + 写后自校环）：
  [design/SWITCH_STATE_AND_WRITE.md](design/SWITCH_STATE_AND_WRITE.md)
- Key design documents: `design/`
- Key discussion records: `discuss/`

## Key Decisions

- **剧本 = 故事走向大纲**：一段一行，只管"往哪走"；不写 beat/cue/hard-soft 等逐拍字段。
  素材语义索引保留（渲染的前提）。
  **拒绝**：SCORE 逐拍格式——为想象中的需求设计字段。
  **复活条件**：排练证明"照大纲讲"节奏不满足真实课堂，锚点字段届时从真实需求长出来。
- **状态准入判据 + 五主态（v2 名单）**：context 配方或指令集不同才是状态。
  五主态 = **默认**（地面态，课程纪律的不在场，原"待命"改名重定义）/ **备课**（新增，
  唯一需要全量视图 + 写通道的状态）/ **AI 讲** / **跟随讲** / **自由对话**。
  **拒绝**：默认与自由对话合并——context 配方（拓展注入、位置冻结）与纪律
  （防剧透 vs 无课程语境）双轴撞车，合并态内部仍需"课程是否挂着"开关 = 两态换衣。
  **拒绝**：打断回复成态——两轴皆不变，降级为**气闸条款**内嵌两个主讲态
  （AI 讲入口 = 人开口；跟随讲入口 = 委托应答"这个你答"，源自演示 F2）；
  出口纪律"答完静默等口令"把续讲判断权还给人，AI 永不猜。
  **拒绝**：删自由态单靠气闸——第一性连锁：拓展内容无注入时机、隐式意图检测回魂、
  气闸失去泄压阀致纪律必被破戒；气闸与自由态是 20 秒 vs 十几轮两个时间尺度。
- **状态 × 剧情两轴正交**：状态 md（app 级 `states/` 目录，课程无关共享；四段骨架 =
  纪律 / 可用指令与资源 / 出口表 / 自述模板）管 AI 行为；课程章节管剧情。
  `switch_state`（状态槽）与 load_course/next/jump_chapter（剧情槽）是**不同指令，
  不得混淆**；转移的两轴协作编排写在出口表，AI 做两次独立调用。
  **拒绝**：复合指令（把两轴焊回去）。
  **拒绝并废止**：jump_chapter 状态房间 hack（01-剧本/02-拓展）——单槽装不下两轴。
  代价：v0 让出零代码，switch_state 约 30 行 channel 增量；换来状态文件不随课程复制、
  章节号回归剧情坐标（channel state 与 chapter id 两个观测点各自变纯）、
  换手位置免费保持、Observe 返回纪律全文钉状态解漂移。
- **机制选型推翻：改用框架 StatefulChannel**（2026-07-16，推翻本 feature 原
  "手写命令，不用框架 StatefulChannel"选型；落地见跟进 feature `moshi-stateful-channel`）：
  原反对理由"拆五个 ChannelState 得让剧情数据穿过状态对象边界"不成立——五态用
  `new_channel_state()` 在 `build_moshi_channel()` 里以闭包定义，剧情槽
  （course/current_id nonlocal）照旧共享不穿边界；框架 main_state（公共命令+context）
  + 五 ChannelState（各自纪律 md + 专属命令）恰是两轴正交的结构落地，
  "复活条件（指令集分化）"提前兑现。接受的内建取舍：switch_state 返回固定文案
  （非纪律全文）、同名切换 no-op、内建不可覆盖——上一条"Observe 返回纪律全文钉状态"
  红利**改由激活态 context_messages 每轮常驻注入兼代**（钉状态效果保留，幂等重钉
  探针丢失）；状态清单+当前状态名归框架 `<states>` 块；`stop_current_state` 藏不掉
  靠 md 纪律封印。
- **显式口令驱动转移**：口令有限集合（开始讲 X / 我先讲 / 备一下 X /
  从头走一遍 / 我来讲 / 你来讲 / 这个你答 / 聊聊 X / 我们聊聊 / 继续讲 /
  退出课程 / 今天到这），写进出口表。
  **拒绝**：隐式话筒检测。唯一例外：AI 讲状态下人开口（非口令）即触发气闸条款——
  不判意图，先闭嘴，社交上永远正确。
- **备课态"边改边讲"态内条款 + 三层试讲粒度**（2026-07-15 讨论定稿）：
  逐节填详文是备课高频工作流，"改一句听一句"需求真实。解法分三层——
  ① **边改边讲**（态内条款，日常）：局部指示词"讲讲这段/听听效果"触发，
  AI 从原文视图取刚改的一小块讲出来 + **画布同动**（画面是讲解内容的表达，
  不是可选装饰），两轴皆不变（停原文视图、不加新指令）→ 是条款不是转移，
  与气闸同判据；② **完整走查**（#11）："从头走一遍/完整试讲"切真 narrating
  验整门课节奏；③ **叫停回改**（#12）：走查中人叫停即回 authoring。
  分层信号：**局部指示词 → 态内；整体 → 切态**。
  **拒绝**：把"改一句听一句"也做成切态试讲（太重，且丢逐拍导演手感）。
  **拒绝**：备课中"想聊这门课"去 discussing——备课态本就是共创对话，聊天是
  母语；discussing 留给正式讲课途中的暂停（有断点、有拓展）。
- **default 硬地面态：绝不挂课**（2026-07-15，推翻 #13 旧"不卸载"决定）：
  不变量 `默认 ⟺ 剧情槽空`——进 default 必伴随 unload（#13"退出课程"、
  #14"今天到这"均卸载）。#4 重写为"聊聊 X"（总带 load）后，旧 #13"不卸载
  让课挂槽"失去唯一理由。**"备课暂停"是伪场景删除**：备课中人不说话＝沉默，
  状态机停在 authoring 待着，不构成出口；想验证走边改边讲/#11，想收工走 #13。
  代价：备好的课回 default 出内存（已存盘不丢），下次"开始讲 X"重新 load（便宜）。
  **拒绝**：挂着课的 default（薛定谔课程，两观测点不同步）。
- **load / switch 不合一，load 是独立轴**：load_course 服务四目的地
  （#1 narrating / #2 following / #3 authoring / #4 discussing）+ authoring
  态翻参照，被多处复用。"聊聊 X"是**一个口令→两次独立调用**（load + switch），
  编排写在出口表。**拒绝**：把 load 焊进某状态入口（同段逻辑抄四遍 = M×N 枚举
  回魂；且砸掉"只 switch 不 load"的换手红利与"只 load 不 switch"的翻参照）。
- **无位置指针**：位置由上下文按需推断——语义对到常驻大纲即定位。
  v2 补强论证：**位置和内容是两样东西**——定位靠大纲常驻 + 对话史 + 过渡发言锚点，
  剧本详文只是续讲内容，详文离场（如自由态）不伤定位。三种回归难度：
  气闸后（最易，距离近 context 未切）< 自由态后（长岔题截断是唯一真风险，
  过渡发言习惯为第一道缓解）< 跟随讲交回（难在"人讲到哪"，人可能跳段）。
  探针是排练测量仪表，不是运行时机制。
- **试点课单章**（2026-07-15）：一门课 = `.meta.md`（坐标系：大纲 + 素材索引，
  全状态常驻）+ `01-all.md`（内容载荷：详文全文，状态门控；内部按大纲行分节，
  排版不是机制）。章节坐标也交给推断——"无指针"的逻辑终点；单章是现有机制
  合法子集，遗留分章课照常（原"零机制改动"表述随格式收口作废，见下条）。
  三种"回来"机制上统一成 switch_state + 语义定位一种。三个代价（AI 讲节奏锚
  消失/防剧透降纯纪律/剧情观测点消失）全部转为纪律 + 探针承接。
  **复活扳机**：排练配速失控（探针答得出位置但配速烂 = 缺机械节拍），
  或课程时长 40 分钟+（context 渐进披露成真需求）。
  **拒绝**：meta/chapter 再合并成单文件——两文件边界是 context 配方的物理
  形态（discussing 撤详文不能连大纲一起撤），是下限。
- **课程格式收口（2026-07-15，写通道参数讨论顺带定稿）**：01-all.md
  **零 frontmatter** 纯 markdown（id/title/order 文件名回退 ~6 行——缺 id
  静默消失、坏 YAML 崩全局扫描、id 撞车三个失败模式全灭）；.meta.md
  frontmatter 仅剩 `description`（列表/标题/反查/草稿标记四处承重）；
  `performance.*` 退场进 body `## 表演提示`（机制零结构性消费；须立规
  状态纪律压过课程表演提示）；`name/interaction/staging` 死字段禁令（机制
  不读、渲染不见）。作者面硬约定收敛到四条且全有代码拦截（脚手架/白名单/
  **写前预检**）。判断原则：**硬约定住低频文件**——高频 edit 的 01-all.md
  格式失败面归零，复杂度分布与编辑频率对齐。
  **拒绝**：content 拆 frontmatter 传参（同一文件两种表示，搅浑原文视图）；
  **拒绝**：write .meta.md 时机制顺手重生成 01 骨架（隐式动另一文件 = 复合指令）。
- **章级元数据不注入，行为指导只有两个来源**（2026-07-15，实现第 6 项时定稿，
  超出格式收口原稿）：context 里的行为指导 = 状态 md（纪律）+ 课程文本本身，
  机制不从 frontmatter 抬结构化行为提示当第三个声音。章头的主题/建议布局/时长
  三项及章节索引布局列全部不注入；next/jump Observe 同步删"本章需要布局/时长"
  （同一语义同一命运）。随之按死字段禁令拆数据端：`Chapter.theme/
  suggested_layout/duration`、`CourseResourceInfo` 对应三字段 + `performance_*`
  三字段、`Course.performance` 全部删除，扫描侧不再解析这些键（遗留课
  frontmatter 保留但机制不读，与 name/interaction/staging 同待遇）；原"三键
  全空渲染守卫"方案作废——不是守卫空值，是整条通道拆除。核查依据：四门遗留课
  body 全部自描述（桃花源记有"第一步铁律"整段、蓝月审判每章明确"不调
  switch_layout"），唯一薄弱点《你说我画》布局提示只在 frontmatter——拍板
  暂不处理。保留的结构化字段收敛到真承重的 `id/order/title`（索引/排序/定位/
  edit 报错坐标）；多章课详文章头保留 `第N章「title」` 一行——那是定位不是
  行为提示。
- **备课态承认、落地后置**：模型进转移表（含与 AI 讲的试讲子循环——零专属机制
  复活旧线逐拍导演体验），工程不为它阻塞讲课侧（ghost 无写通道，v0 产物开发态誊写）。
- **测试方式**：转移表逐行即用例，**气闸环先行**（试点课可先无拓展/自由态——
  状态模型是能力上限，课程用子集合法）；迷路自述探针高频使用；
  压力项 = 乱序跟随、口令边界、气闸摩擦观察（长岔题随自由态启用恢复）。

## Open Questions

- 气闸出口摩擦：琐碎打断全等口令是否别扭——纯口令 vs 操作/问题两分 vs
  两问升级（条款 c），排练实测。
- 跟随讲的剧情槽：详文留槽（保换手位置红利）靠纪律不抢戏是否够，还是需要屏蔽。
- 长岔题截断：过渡发言习惯是否足够（随自由态搁置带走，启用时恢复压力项）。
- 拓展内容的产出方式：备课态 AI 按大纲生成人过目，还是人工整理（随自由态搁置）。
- 指令显隐硬矩阵：排练若发现妨碍跨态救场（AI 需要调用被隐藏的指令自救），单条放开。
- 状态 md 是否需要课程级覆盖/扩展（v0 app 级统一一份）。

## Progress（2026-07-16 快照，下个 session 从这里接）

已落地：

1. **设计 v2 定稿**：`design/FIVE_STATE_DESIGN.md`——两轴模型、五态 + 气闸条款、
   14+4 转移表、context 配方矩阵、测试方案，全部拍板（细节以该文档为唯一权威）。
2. **五个状态 md 已写完**：`.moss_ws/apps/ui/moshi/states/`——
   default / authoring / narrating / following / discussing + README（状态一览、
   口令表、一致性规则）。四段骨架（纪律/指令资源/出口表/自述模板），
   状态名与 switch_state() 调用全英文；已核对与全局转移表一一对应。
   discussing.md 纪律写全，仅拓展内容层等试点课再备。
3. **switch_state + 写通道设计定稿（单章口径）**：`design/SWITCH_STATE_AND_WRITE.md`
   （2026-07-15 按单章决策整体重写）——单章决策与三代价解法、meta/chapter
   分工（坐标系 vs 载荷）、load 与注入分离（概述台阶取消）、机制选型（手写
   命令，不用框架 StatefulChannel）、指令显隐硬矩阵、context 按状态分形
   （备课 = 全量原文视图，讲课 = 渲染视图）、写通道四命令
   （create/write/edit/unload）+ 写后自校环、三种"回来"统一、"备一下 X"
   脚手架先行编排。
4. **写通道命令参数 + 课程格式收口（2026-07-15 第二轮）**：原待议五问全落定
   （两参 create(name, description) / 签名保留 str-replace 形态 / content
   全文不拆 / 节标题坐标系报错 / 写前预检），课程格式 frontmatter 退场定稿
   （见 Key Decisions）。过程中代码核查三个发现：**坏 YAML 会崩整个 scan()**
   （yaml.safe_load 异常裸奔，course_storage.py:43 → refresh 全局炸）→
   写前预检 + per-file 容错双防线；`course.py:scan_courses` 是死代码
   （main.py 未引用）；`.meta` 的 name/interaction/staging 机制不读渲染不见
   （《你说我画》frontmatter rules 表演时模型看不见）。
   SWITCH_STATE_AND_WRITE.md 第二、七、十一节已按收口重写。

5. **状态 md 单章口径清理 + 本轮设计增量（2026-07-15 第三轮讨论定稿）**：
   五个状态 md + README 全部按单章口径清理并增补，三份设计文档同步回写。
   本轮讨论新增/修订的设计结论（已进 Key Decisions + 设计文档）：
   - **加载一步确认**：load_course 一步到位（无"已加载未进入"中间态）；
     "开始讲 X" = 一个口令、两轴各动一次（load + switch），加载不经过 default。
   - **load / switch 不合一**：load 服务四目的地（#1/#2/#3/#4）+ authoring
     翻参照，是独立轴；焊进任一状态入口 = M×N 枚举回魂 + 砸掉换手/翻参照红利。
   - **备课"边改边讲"态内条款 + 三层试讲粒度**：①边改边讲（态内、局部指示词
     "讲讲这段/听听效果"、画布同动、不切态，日常主力）②完整走查（#11
     "从头走一遍"切 narrating 验整门课）③叫停回改（#12）。备课中"想聊这门课"
     走边改边讲不切 discussing。
   - **#4 重写为"聊聊 X"**：default → discussing 动作从纯 switch 改为
     load + switch（与 #1/#2 同构，点名 + 两轴）；X 不存在报错不自动建课。
     顺带统一口令："先聊聊"退场，default 入口叫"聊聊 X"，讲课途中进讨论叫"我们聊聊"。
   - **default 硬地面态：绝不挂课**（推翻 #13 旧"不卸载"决定）：不变量
     `默认 ⟺ 剧情槽空`，#13"退出课程"与 #14"今天到这"均卸载。"备课暂停"
     判定为伪场景删除（沉默即留在 authoring，不构成出口）。
   - 具体清理：五 md 清 next/jump 与"当前章"表述；narrating 补配速纪律
     （逐行讲不跳行不提前收尾）+ 气闸防剧透特化（不引后文详文）；authoring 补
     原文视图/write-edit 判据/表演提示写作判据；default 改两种到达方式分述。
   - **踩坑修正**：状态 md 是运行时注入提示词，不得泄漏设计文档转移编号
     （AI 无转移表看不懂 #13）——已全部翻译成口令，记入项目记忆
     `state-md-is-runtime-prompt`。

6. **switch_state + 扫描侧格式增量已实现（2026-07-15 第 6 项落地，
   unload_course 提前进批）**：`main.py` / `course.py` / `src/course_storage.py`
   三文件，16 个既有测试全过 + 端到端脚本验证（四门遗留课扫描加载不变、
   单章文件名回退、坏 YAML 容错、_meta 原文视图）。落地内容：
   - **main.py**：状态槽（`current_state` 启动即 default）+ `switch_state`
     （只校验状态名、Observe 返回纪律全文、md 现读热生效）；context_messages
     按状态分形（Layer 0 状态槽置顶带【当前状态】观测点 / authoring 全量
     原文视图 `_source_view` / narrating+following 概况+详文 / discussing
     详文退场）；单章课详文 = body 原文零装饰，多章课章头一行定位；
     概述台阶取消（load 一步入首章 + 中性文案）；Layer 2b"立即推进"块、
     `instruction()`"禁止自动加载"删除；`unload_course` 新增（提前进批：
     气闸环收尾 #13/#14 依赖它，仅 ~5 行不依赖 storage.put）；显隐矩阵
     （load 限 default/authoring、unload 限 default、next/jump 限 narrating
     且多章、switch_state 恒可见）；零章节 IndexError 守卫。
   - **course.py**：`Course.performance`、`Chapter.theme/suggested_layout/
     duration` 拆除；`scan_courses` 死代码删除。
   - **course_storage.py**：id/title/order 文件名回退（零 frontmatter 章节
     以词干入册）；scan per-course + 章节 per-file 双层容错（坏 YAML 跳过
     不崩全局）；`_meta` 注册文件路径（`get(_meta).get()` 返回磁盘原文，
     原文视图地基）；`performance_*` 与章级三字段及 theme query 匹配拆除。
   - 过程新决策"章级元数据不注入"见 Key Decisions；实现口径与设计文档
     第二/六/十一节的偏差已同步回写。

7. **写通道已实现（原第 8 项，2026-07-15 提前于试点课实施；32 测试全过）**：
   与试点课的阻塞关系核查后调换顺序——写通道不依赖试点课，反而根治它的两个
   人工小心点（"目录须启动前建好"随 refresh 进环消失、"description 勿撞名"
   变双查重机制拦截）。落地内容：
   - **course_storage.py**：`write_file`（写前预检 → 落盘 → refresh）、
     `read_file`、`create_course` 脚手架（name + description 双查重、
     【备课中】草稿标记、meta + 01-all 模板同生）、`CourseWriteError`
     结构化异常（storage 抛、channel 转 Observe）、`precheck_content`
     （`---` 开头必须合法 frontmatter；.meta.md 附加 description 非空）、
     显示助手 `section_titles`/`match_sections`（纯显示不进索引，零标题合法，
     标题前位置记「文首」）。
   - **契约 put() 缓实现**：无通用搬运场景，YAGNI——保持 NotImplementedError
     + 注释；"走资源体系正路"的真实诉求（写能力在 storage 类）由 write_file
     满足。见设计文档第七节。
   - **main.py**：create/write/edit 三命令（available 限 authoring）+
     `_post_write` 自校环（重扫 available → 索引消失显式警告 → 条件 reload
     （被写课程==槽内课程）→ 节结构报告）；edit 报错节标题坐标系
     （0 匹配纠行为、多匹配列位置）。
   - **状态 md 同步**：authoring.md "你没有写文件通道"摘帽（写文件判据 +
     三命令 + edit 逐字复制纪律 + 去草稿标记收尾）；default.md 资源清单
     修正——原把 create_course 挂在 default 名下与显隐矩阵矛盾（create 仅
     authoring 可见；出口表"先 switch 后 create"编排本身无误）。
   - **tests/test_course_write.py**：16 用例（预检拒写、白名单、路径穿越、
     拒写不动磁盘、refresh 可见性、脚手架、双查重、显示助手）。
   - **07-16 增补**：脚手架素材索引占位 `文件名 — 一句话语义` → `locator — 一句话
     语义`（原提示是错的：画布消费的是带 scheme 的 locator，光文件名渲染不动）。
     更多引导（格式范例/发现路径）经讨论收窄：范例档暂缓，authoring.md 禁止引用
     具体剧本（人拍板），list-assets 机制不上。

进行中（2026-07-16 试运行反馈轮，方案已议、落地待终确认）：

7.5. **状态机迁移到框架 StatefulChannel（2026-07-16，独立 feature 跟进）**：
   本 feature 的"机制选型：手写命令"决策推翻（见 Key Decisions），迁移实施、
   取舍记录与真链路状态机测试（tests/test_state_machine.py，12 用例）全部由
   `moshi-stateful-channel` feature 承载；SWITCH_STATE_AND_WRITE.md 第四节
   选型结论已重写，原手写实现小节标注考古。

8. **试运行三问题与写通道传输层修正**（试点课起跑前的拦路修缮；
   问题 ①③ 方案已拍板待实施，问题 ② 推荐方案待终确认）：
   - **① "备一下 X"停在 authoring 不建课**：根因——三连编排（switch → create →
     load）只写在 default.md 出口表，switch_state 后 Layer 0 换成 authoring.md，
     剩余两步的指令随 default.md 一起离场；authoring.md 又无"刚进来该干什么"。
     **拍板方案（双侧）**：authoring.md 加"入场先接课"条款（无已加载课程：点名课
     在列表 → load；不在 → create + load；未点名 → 先问）+ Layer 0 加剧情槽常驻
     观测行【当前课程】（机制 ~2 行，让"手里没课"这个事实可见）。
   - **② CTML 属性传参静默丢换行——edit/write 多行主路径从未可用**（07-16 真实
     管线实测，test_channel 四案）：属性里**字面换行被 XML 属性值规范化折成空格**
     （静默损坏，不报解析错误）；`&#10;` 实体保真但逆先验；两字符 `\n` 原样送达
     不解转义；`text__` 开闭标签正文（±CDATA）完整保真。含义：write content 全文、
     edit old/new 含换行（节骨架锚点 = 标题+空行+待填）在真实 CTML 调用下必坏——
     storage 层单测直传 Python 字符串，测不到传输层。
     **方案 A 已落地（07-16 终确认）**：
     - `write_course_file`：`content: str` → `*, text__: str`（框架保留名，
       绑定开闭标签正文，多行完整保真）；逻辑零改动。
     - `edit_course_file`：`(old_text, new_text)` → `*, text__`，内放
       SEARCH/REPLACE 块（aider 标准格式，强先验）；命令入口加
       `parse_search_replace_block()` 切分器（三标记各占独立行、SEARCH 段
       空/标记不成对/正文含标记/顺序错全部显式报错 + 可操作修复指引），切分后
       接原有 `match_sections` 唯一匹配判定 + 节标题报错坐标系 + `_post_write`
       自校环——零改动。
     - `course_storage.py` 新增 `parse_search_replace_block()`（纯函数，单测
       自足），`__all__` 同步导出。
     - `authoring.md` 同步：edit 纪律从"逐字复制 old_text"改为 SEARCH/REPLACE
       块格式说明 + 插入/删除示范（插入 = SEARCH 段写锚点，REPLACE 段写锚点 +
       新内容；删除 = REPLACE 段为空）。
     - `test_course_write.py` 新增 16 用例（13 解析器单测 + 4 CTML 真实管线
       test_channel 运输测试）——弥补了 storage 单测直传 Python 字符串测不到
       传输层的结构性盲区。全量 66 测试通过。
     已排除方案清单（含本两轮讨论新增）：
     - old 走 `&#10;` 属性 + new 走 text__（最需字节保真的参数放最脆通道，方向反了）；
     - 两步有状态命令（撞"写操作不依赖定位"）；
     - `\n` 命令侧自解（JSON 先验可用但发明方言）；
     - **行号编辑**（07-16 讨论排除）：行号天然避免"两段多行抢一个 text__ 槽"，
       但四个致命伤——①位置寻址无法校验意图，同轮多 edit 行号漂移致静默写错位置
       （方案 A 的内容寻址对位移免疫）；②原文视图被迫带行号前缀（污染备课视图 +
       边改边讲素材 + write 全文时 cat -n 污染高发）；③LLM 数行数是弱项、逐字
       复制是强项（aider/Claude Code Edit 均选 str-replace 形态）；④与项目
       "无位置指针、坐标即节标题"哲学相抵。若排练暴露逐字复制摩擦高频，升级路径
       是混合锚定 `edit(file, start, end, anchor, text__)` 而非纯行号；
     - **insert 不单列**（07-16 讨论）：str-replace 形态下插入天然可表达
       （SEARCH 段 = 锚点，REPLACE 段 = 锚点 + 新内容），训练语料先验完整；
       若排练发现锚点引用摩擦高频，与 `replace_section` 共用一个复活扳机
       （节级操作对 `replace_section / insert_after_section`）。
     原"签名保留 str-replace 形态"决策不推翻，加限定：先验在参数语义层，
     SEARCH/REPLACE 块是它在 CTML 传输层的正确投影。
   - **③ 备课态回复太长**：authoring.md 加"一轮只推进一件事"条款——问一个问题 /
     提一版大纲 / 改一处，说完即停；提案先骨架后展开；长内容写进课程文件不口头念。
   - **④ 新课默认 layout 引导**：本轮不上（人拍板）。
   - **ProfileStore 对比结论（identity/profile_store.py，借鉴两点待拍板）**：
     (a) edit 的读-改-写今天原子是"三步同步、中间无 await"的**巧合不是设计**——
     待选：加不变量注释 vs 把 RMW 下沉 storage.edit_file（顺带薄化 channel 门面）；
     (b) "唯一写入口统一盖 updated 时间戳"的形状值得学，现无消费场景（YAGNI 观察）。
     不学的三点：typed model 拆 frontmatter（撞"content 全文不拆"收口）、语义化
     领域方法（SCORE 谱回魂）、写后无校验（预检+自校环本就更强，不用动）。

未动工：

9. **试点课（原第 7 项，路线调整为生产/消费两段验证；被第 8 项拦路修缮前置）**：
   写通道已落，不再手写——
   - **生产段**：从 default 走"备一下 X"编排（switch → create → load），
     在备课态把单章试点课备出来（write .meta.md 大纲 → write 01-all.md
     节骨架 → 逐节 edit 填详文 → edit 去草稿标记），验脚手架/写前预检/
     自校环/原文视图全链路。
   - **消费段**：拿产出的课跑气闸环基础轮（默认 → AI 讲 → 气闸 → 跟随讲）
     + 配速专项 + 防剧透专项。
   素材语义索引照《你说我画》样本补。

## Implementation Notes

- **switch_state + 写通道规格权威**：`design/SWITCH_STATE_AND_WRITE.md`——
  本节只留坑位备忘，机制细节（Layer 0 注入、显隐矩阵、context 分形、
  自校环）以该文档为准。
- **jump_chapter 状态房间 hack 已废止**（v2）：不再用 01-剧本/02-拓展 当状态切换器，
  章节文件回归按幕/段分章的剧情内容。
- ~~零章节课程 bug~~（已修，第 6 项）：next_chapter 空 `ordered_ids` 守卫 +
  load_course 入首章判空已落；create_course 脚手架（meta + 01 章同生）落地后
  正常流程更不可达。
- ~~`available` 课程列表只在 app 启动时扫一次~~（已根治，第 7 项）：写通道
  自校环 `_post_write` 与 create_course 均重扫 available——备课态可从零建课，
  课程目录不必启动前建好。
- `_current_course_name` 靠 description 反查（`main.py`）——description
  是格式收口后全课唯一结构化字段，反查 + 双查重全压它身上；三道防线
  （脚手架生成 + 预检非空 + 撞名拦截）已随第 7 项全部机制化。
  若将来 description 也想退场，先给这两处换地基。
- ~~坏 YAML 崩全局扫描~~（已全修）：`scan()` per-course + 章节 per-file
  try/except（第 6 项，人手改坏降级为跳过 + 日志）+ **写前预检拒写**
  （第 7 项，磁盘永不出现扫不动的文件）双防线齐了。
- ~~`course.py:scan_courses` 死代码~~（已删，第 6 项）；格式回退落
  `course_storage._scan_course` 一处。
- ~~渲染层两处清理~~（已落且超额，第 6 项）：原计划"【表演纪律】空值守卫 +
  单章章头去装饰"，实际按"章级元数据不注入"决策整体拆除 performance 通道与
  章头 detail 三项（见 Key Decisions）。
- ~~两处"强制开讲"文案~~（已拆，第 6 项）：Layer 2b 指令块删除，
  load_course Observe 改中性文案，开讲节奏归 narrating.md 管。
- 现有素材 description 普遍很薄（等于文件名），《你说我画》meta 里的人工语义索引
  是参照样本；试点课素材照此手工补语义。
- 当前测试载具是文本输入条（`input_bar → add_input_signal`），人打字必然有意——
  "人开口即气闸"暂无背景噪音误触发问题，语音接入时再处理该边界。