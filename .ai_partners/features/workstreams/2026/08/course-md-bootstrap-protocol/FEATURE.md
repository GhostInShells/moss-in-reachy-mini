---
title: Course Md Bootstrap Protocol
status: completed
priority: P2
created: 2026-08-07
updated: 2026-08-11
depends: []
milestone:
status_note: 设计定案并全部落地（经 course-resources-injection + chapter-structure-protocol 两个依赖 feature 实现）。最后一项在范围内任务 total_duration 空值悬挂逗号已修复（113 测试全绿）。遗留的 authoring 态创作流程、长会话状态持久化等归后续专项 feature，不阻塞本 feature 关闭。
description: >-
  重新设计 COURSE.md 模板：从「课程百科全书」收敛为「启动协议」——load_course 一次性披露
  「定位 / 价值 / 情景设定 / 准备」四小节，系统通用约束交给系统注入，执行细节下放章节文件。
  资源依赖声明落在章节 frontmatter（ChapterMeta.resources），由 next_chapter / jump_chapter
  进章时按当前章注入【当前章资源】，course 层不再持有资源。设计已定案并落地。
---

# Course Md Bootstrap Protocol

> Use `moss features set-status course-md-bootstrap-protocol <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

`next_chapter` / `jump_chapter` 已在 moshi.py 中删除（测试 D7 断言任何状态都不并入）后，
course 章节推进机制变为「模型读下一章文件 + `switch_state(default)` 卸载」。清理「新的眼睛切分」
course 的 next_chapter 引用时，暴露出 COURSE.md 模板本身的结构问题：

当前 COURSE.md 的「表演提示」把口令动线、打断/委托、布局用法、应变等**系统已注入的通用约束**
全部重复抄进来，又混着**属于章节文件的执行细节**（第5章两回合约束、素材兜底）。它的本质职责
——「load_course 后一次性披露 course 身份与开课前准备」——被淹没在大量伪 prompt 里。

目标：把 COURSE.md 重设计为**精准简洁的启动协议**，类似 `.ai_partners/features/TEMPLATE.md`
的哲学：固定小节、一节一职、指针非内联、可选项不强迫填满。

## 讨论轨迹

1. **起点**：读「新的眼睛切分」全部 7 个 md（COURSE.md + 六章分镜表文件），对齐修改。
2. **发现推进机制已变**：读最新 moshi.py —— 命令面只剩 `load_course` / `create_course` /
   `create_chapter` / `switch_state`；章节正文按需读（narrating 纪律：讲某章前必须先读该章 md）；
   终章 `switch_state(default)` → `_default_startup` 清空 `current_course` 即卸载。
3. **清理落地（已完成）**：
   - 六章文件收束注释 `调 next_chapter` → `读取 0N-*.md 进入下一章`。
   - COURSE.md 大纲脚注 + 「分镜表格读法·章序即剧本轴」改为新推进措辞。
   - 06 终章收束 → `switch_state(default)`。
   - 删除「布局与图表」小节（LAYOUT.md 已权威覆盖 chart/boost/ping 用法），
     两句表演纪律（屏幕不空转 / 台词直白贴屏）并入「分镜表格读法」。
   - 修复「应变」里「（见布局与图表节）」悬空引用。
   - 删除「大纲」小节（moshi.py `_course_overview` 已从各章 frontmatter 动态拼接【章节大纲】进 context）。
4. **升级思考**：用户指出 COURSE.md 的表演提示大多属系统通用约束或伪 prompt；
   真正该做的是预备动作清单；应变大部分无用；第5章约束应下放第5章。
5. **摸清系统注入覆盖度**：状态纪律（default/authoring/narrating/following）+ instruction.md +
   LAYOUT.md + app 功能描述 + `_course_overview`，判断哪些约束不该在 COURSE.md 重复。
6. **分镜表格 vs 【舞台指示】**：回答"分镜表格解决了什么问题"——三列（嘴/屏/身）结构化、
   行序即时间轴、`①②③` 跨列并发、触发标记，适合多主体并发协调的现场演示；
   纯口播课用【舞台指示】更轻。
7. **参考 TEMPLATE.md / TOPOLOGY.md**：features 目录模板"精准简洁、一节一职、指针非内联、可选"。
8. **本质问题确认**：COURSE.md = `load_course` 一次性披露 → **认知 + 预备动作**。
9. **模板草案**：`认知 / 预备动作 / 资源` 三节。存本版本，非最终结论。
10. **资源方案定论**：评估"拆独立 yml vs 放 COURSE.md"。结论——信息等价（都是语义名+locator+说明），
    选 md 因**单一真相源 + AI 是主要消费者**；打包便利是弱论据（打包收集的是 locator，md 表格可解析）；
    真正要定的不是文件格式，而是 **locator 抽象与可分发性约束**（见 Key Decisions #6）。
11. **格式声明否决**：曾想给认知节加「正文格式声明」（分镜表格读法）。分层分析后确认——
    表格结构模型天然能解析，无需声明读法；真正需要定义的只有 [触发标记] 一类专有记号，
    属轻量约定而非格式声明。用户结论「COURSE.md 不管这个」——正文格式的读法约定落在系统层
    （narrating/following 纪律的轻提示），认知节不再重复。
12. **场景覆盖压力测试**：用户追问"三节能否涵盖所有——幼儿教育/高年级/健身/情景类游戏/后宫"。
    逐类试填三节，全部能落进去：

    | 内容 | 认知 | 预备动作 | 资源 |
    |------|------|----------|------|
    | 幼儿教育（认数字） | 教 3-6 岁认数，玩偶+图形，玩中学 | 数字卡片窗口、ReachyMini 待命 | 卡片图、童声音色 |
    | 高年级（光的折射） | 给初中生，演示实验建直觉 | 图表窗、演示 app | 示意图 |
    | 健身课 | 5 分钟晨间拉伸，ReachyMini 领做你跟随 | ReachyMini 到空地、计时 | 动作示范图 |
    | 后宫情景剧 | 你穿越成冷宫皇后，面前是皇帝… | 场景窗、角色音色加载 | 各角色音色+场景图 |
    | 陪伴型（虚拟女友） | 你是小美，陪聊陪伴 | 无（或轻） | 角色音色 |

    结论：**三节描述的不是"怎么教"而是"装载那一刻披露什么"**——
    教学/演绎/情景的差异全被挡在 COURSE.md 之外：谁驱动→状态机（narrating/following），
    内容结构→章节文件，现场怎么演→系统注入。两个软点防走形：认知容量别锁死成硬性 2-3 句
    （5W1H 是压缩透镜不是字数上限，量随需要）；模板措辞别带教学味（"学生/讲课"清掉，
    用"加载的内容/给谁/以什么形式"）。陪伴型一度列进来，后被排除（见下条）。
13. **course 边界判据**：用户指出陪伴型不该归 course——那是 ghost 持久身份，属 soul.md 范畴。
    判据：**有装载有卸载的临时节目 = course；无始无终的持久身份 = soul.md**。
    场景剧（进情景→出情景）是 course；虚拟女友是 soul。course 的起止由 `load_course` 与
    `switch_state(default)` 天然界定。
14. **撤「红线/边界」**：曾担心场景剧尺度、儿童课安全、健身风险无落位。细想后撤回——
    系统层已有内容边界注入；「尺度」是 AI 无法可靠判断的含糊伪 prompt；真需要的执行级边界
    （安全用语、姿势提示）下放各章。边界不成为 COURSE.md 的一节或认知元素。
15. **演进状态与 history/compaction**：场景剧的好感度/分支状态是唯一真实的第四需求。
    关键认知——**会话窗口内 history 即状态**：load_course 的 course.md 进 history，
    好感度在对话历史里可推导，设大 history 边界即覆盖单次 course 互动，无需显式机制。
    越过窗口（长会话 compact 后早期失真）才需要系统层**状态摘要/重注入**机制，
    那是另一条 workstream，不是模板问题。推论：资源 locator 是双载的（章节内联 +
    资源总表），compact 消亡不致命；**唯一只靠会话窗口兜底的是 认知**——与
    「course=临时节目」定义自洽（一次性披露，立住心智即可）。跨会话多轮 course
    （后宫玩三天）才真正撞状态持久化，标记未来项。
16. **5W1H 定位澄清**：用户指出 5W1H 是给设计者的思考透镜，不是模板措辞——
    认知节回到自然语言（2-3 句：这是什么、讲什么、给谁、要达成什么、以什么形式），
    不出现 What/Who/Why/How 标签。
17. **认知节再精简**：撤掉两条 meta 引导——「时长与舞台不写」（负向防御句，模板不该
    教人别写什么）与「情景/角色类可在此补一句世界设定」（世界设定就是"这是什么"本身，
    不需要条件句，情景类自然写进公式即可）。认知节只剩纯公式，标题与内容不再错位。
18. **模板头部加元描述**：模仿 feature TEMPLATE.md 的头部块引用，在 course.md 顶部写清
    「本文件是什么 + 开讲流程」——它是启动协议、一次性披露，不含正文；开讲靠按章读
    `0N-*.md`（讲某章前先读该章全文），读到本文件不会自动进入讲课/创作状态；
    终章 `switch_state(default)` 卸载。
19. **资源节按资源体系分列**：资源节用 `### <scheme> · <说明>` 子标题按**资源体系**（locator
    scheme，如 `pil-image`）分组、每个体系一张表，体系**可扩展**——一眼要能看出是哪个资源系统；
    扩展以「示例 + 空表模板」体现（末尾留一张 `### {scheme} · {说明}` 空表，新体系按同样式加）。
    文件类 scheme 的 locator 可分发性硬约束不变。
20. **音色不是资源**：用户指出音色既非资源（可加载的素材才算资源；音色是输送/内容设定）、
    独立成标题也怪。结论——资源节只装**媒体文件素材**；角色/音色归**认知**（世界契约的一部分，
    How 的一句话，如"小灵以第一人称自述，爽朗少年音色"），或由系统 TTS 通道默认映射、course 仅在
    特指时覆盖。Key Decision #6 的"配置资源（音色/角色）"范畴收窄——泛资源只剩媒体。
21. **多角色课：角色表放认知**：单角色课认知里一句带过音色即可；多角色课（A 音色说 x、B 音色说 y）
    在认知里附一张「角色 | 音色 | 一句话人设」表，作为世界契约的一部分——谁在台上、用什么声音、
    是什么人，本就是建立上下文心智该披露的。音色仍是角色表的一列，不占资源节、不成独立标题。
22. **「新的眼睛切分」COURSE.md 落地重写（2026-08-08）**：按 course_meta.v2 模板重写完成——
    三节（认知/预备动作/资源）落盘，表演提示整体删除。去向核对：口令动线/打断/委托 → 系统层
    （following.md 委托应答已覆盖）；分镜表格读法主体 → 系统层（narrating/following 纪律）；
    窗口生命周期（眼睛/棋盘各章置顶/移底）→ 逐章承接 note 已完整携带，无损失；窗口预拉起沉底
    入预备动作。**重写暴露三处缝隙**（均已记入 Open Questions）：①原「应变」5 条素材容错
    （第1章眼睛不可用→无眼的我剪影 / 第3章三图失败→字幕 / 第4章架构图→home 重绘 /
    第5章棋盘不可用→"棋盘今天请假"+ 最多两回合硬约束）暂无处安放，需各章补兜底；
    ②[触发标记] 提示当前不在系统层（narrating/following.md 未写，决策 #3 说要落但未落地）；
    ③moshi.py `_course_overview` 第186行「（大纲/素材索引/角色音色/表演提示）」标签过时。
23. **资源 ground truth 重构：移出 COURSE.md（2026-08-08）**：v2 重写落地后用户质疑资源表——
    COURSE.md 资源表与章节内联 locator 是同一信息的双份维护，必然漂移；「简化的眼睛」悬空引用
    （感知/思考/执行三图注解称与「简化的眼睛」共用，该课不存在）即为已发生的漂移实例。诊断：
    同一信息两份独立维护 = ground truth 分歧。调查真相源结构——jsonl/png 注册表为资源实体权威，
    reflex viewkit `registry.get(locator)` 运行时硬校验（not found 即报错），md 投影只是文档视图；
    且 9 张 course 图的生成提示词唯一副本在 COURSE.md 资源表（jsonl description 为空），删表前须补进
    jsonl。用户方案定论：资源实体归注册表，course 层只留一份**纯 locator 依赖声明**（course.resources.yml，
    非模型文档），章节只给 locator——类比网页地址是行业共识、无需额外解析，表格简化为 locator +
    简略说明。双视图框架：**jsonl = 资源实体真相源；course.resources.yml = course 依赖声明（纯 locator
    列表，无需 note，resource_channel 持有）；章节内联 locator = 使用点**。装载流程：moshi
    `load_course` 读 yml → publish topic → resource_channel 订阅持有 → context_messages 注入
    【当前 course 资源】。另一 AI 建议的「定位/价值/边界」三元被收编为**设计透镜**而非模板节——
    定位 = 双视图中各视图的角色，价值 = 单一真相源不漂移，边界 = 不重复维护同一信息。
24. **模板结构定案：认知拆分为四小节（2026-08-08）**：资源移出后用户重审认知节——一坨装太多
    （定位/价值/台上契约/形式），违背「一节一职」。从「定位/价值/边界」三维切入，最终定案四小节：
    **定位（这课是什么）/ 价值（这门课的价值亮点）/ 情景设定（角色/音色/世界设定/互动风格）/
    准备（开课前需就绪的）**。关键收敛：
    - **边界不成立**：独立「约束/边界」节被否——模型需要**建立准确的上下文**而非靠堵场景约束
      （负面清单占心智、对否定指令响应弱）；负向适用/禁忌不写进模板，兜底归各章。
    - **互动契约入情景设定**：课级「怎么互动」（连续讲解/提问式/投票/跟节奏）全课适用又课特有
      （following.md 只覆盖通用打断/委托），原无槽、易写成每章漂移；并入情景设定「互动风格」。
    - **价值 ≠ 达成目标**：价值引导放「这门课的价值/亮点」（为什么值得），而非「要达成什么」——
      后者是限制预期（设达成上限），前者是引导（叙述有底气）；终点由章节推进天然承载。
    - **注释写作哲学：引导式而非限制式**：每节注释问「放什么」并以「等。」开放收尾（定位=讲什么
      给谁以什么形式；价值=价值亮点；情景设定=角色音色世界互动风格；准备=需就绪动作）；
      撤「可选/仅当…才写/省略」等限制预期措辞——模板不教人别写什么。
    - **10 课压力测试**：知识课/幼儿/健身/情景剧/演示/手作/对弈/冥想/绘本/面试逐格试填四小节
      全部覆盖。两处潜在卡点——负向适用禁忌（定位正向带过即可，兜底归各章）、用户侧物料
      （并入准备：系统侧动作 + 提醒用户）。
25. **v2 渐进迁移与配置开关（2026-08-08）**：模板四小节定案后，用户暂缓代码落地——**chapter
    文件的 v2 形态尚未设计**（章节仍走旧分镜表），此时改 COURSE.md / 资源机制可能和未来的 v2
    章节不协调。策略：**默认走 v2，支持配置切回当前**——moshi 加配置开关控制模板/资源机制
    走 v2 还是 legacy（当前行为），默认 v2；v2 未完整落地（尤其 chapter v2）期间可切回当前，
    避免半成品破坏现有 course。资源移出落地（建 yml / 改 COURSE.md / moshi.py topic /
    resource_channel 注入 / 提示词补 jsonl）**暂缓，任务先记录**。
26. **术语决策：课程/课 → course 中英混用（2026-08-08）**：用户指出中文"课程/课"承载学术包袱——
    判据 #13 定义 course="临时节目"，但中文标签"课程"只命中英文 course 多义（课程/过程/一道菜/航线/疗程）
    最窄的义项，对情景游戏/冥想/说书家族跳戏（"后宫也是课？很怪"）。方案：**中文面一律用英文 "course"**——
    course 就是代码单一真相源（load_course/create_course/COURSE.md/CourseMeta），中英混用删掉翻译层，
    不再有"课程 vs 节目"措辞分叉，与文档既有用法（`load_course 装载时`、`switch_state(default) 卸载`）一致；
    判据 #13 的"临时节目"只作中文概念解释，不作术语。动词家族同步去教学味：备课→创作、
    讲课/开讲/试讲等保留「讲」、课堂状态机→course 状态机。course 含义的定义落进 moshi channel instruction。
27. **价值节注释点破（2026-08-08）**：价值节占位「（这门课的价值、亮点等。）」描述不清，creator 不知
    "价值"放什么。定性：**价值 = 对受众的收获与体验**（为什么值得经历——后宫=玩游戏的快乐，健身=唤醒身体，
    认数字=数感），非教学卖点、非达成目标（#24 已定"为什么值得"，此处在措辞上点破）。
    注释由用户改为「（这门课的亮点、愿景、对受众的收获和体验等。）」——以"亮点/愿景/对受众的收获和体验"
    引导 creator 往体验与收获上写。
28. **资源移出转独立 feature + 否决 resource_channel 联动（2026-08-08）**：落地讨论后用户拍板——
    不接 resource_channel topic 联动（#6 的 publish/subscribe 设计作废）。理由：resource_channel 是
    搜索/近期使用 LRU 桶，与 course 生命周期绑定的依赖声明是不同关注点；纯 locator 列表不值得
    跨 app topic 协议；且 moshi 已拥有 load/unload 生命周期，卸载即 `current_course=None`，
    注入块自然消失，零显式 unload。资源移出实现移入独立 feature `course-resources-injection`；
    本次只搭架子（moshi 读 yml + 校验 + 注入机制 + 测试），具体 course 迁移（建 yml / 删资源节 /
    jsonl 补 description）留后续。校验行为定为警告不阻断（未注册 locator 标注 ⚠️，不阻塞 load_course）。
29. **状态纪律升维：五维架子（2026-08-08）**：优化 narrating.md 时用户指出状态纪律「散、无章法」——大量「不要X」负向约束、无正向指引、无层级。升维定架子，模板落 `templates/state_discipline.md`：
    - **架子 = 身份 / 使命 / 做法 / 边界 / 出口 五维**：身份（一句：我在这个状态里是谁、在干什么）；使命（这个状态的正果，所有条款服务于它）；做法（达成使命的流程，按「装载 → 执行 → 收尾」组织，正向可执行）；边界（少数反向条款——先给正向承诺、再划不做的线，不凑数）；出口（怎么进怎么出）。
    - **升维三点**：正向优先（做法是主体、边界是尾巴，不是约束清单）；使命驱动（每条问「服务哪个正果」，答不上删）；流程而非清单（行为组织成动线，不是静态规则堆）。
    - **「不要X」多数可翻成正向承诺**：不搜索素材 → 只用 course 素材；不跳行 → 完整走完每一行；不剧透 → 按顺序展开。只有真反面留边界（如禁止编造未列主体）。
    - **应用范围**：default / narrating / following 已按架子重写（97 测试全绿）；authoring 暂缓（内容太乱，待单独处理）。following 顺带解耦：去掉对【舞台指示】/素材索引的格式引用，改「按该段描述做画面」。
    - **两个落点**：①边界节保留，但做成守护使命的少数硬线；②共享条款（switch_state 等）暂不抽公共层——等架子内容稳定后再抽，避免过早抽象（当前各状态自包含）。
    - **与解耦原则一致**：narrating/following 只认 COURSE.md + N 章节文件，不预知内容、不教格式——分镜表格读法 / ①②③ 靠 course 自描述，格式一致性归 authoring 层（决策 #3 的完整落地）。
30. **元指引链 + course 纯内容解耦（2026-08-08）**：用户提出本 feature 的三层心智模型——**元指引（模板）→ 创作者AI → course prompt → 分身AI → 人类想要的效果**。两个 AI 层：元指引教创作者AI怎么写，course 是创作者写给另一个从未见过作者的分身冷启动执行的 prompt。推论：
    - **写的人和执行的人不是同一个** → 设计判据从「load_course 披露什么」变成「陌生分身拿到这份东西能否原样执行出人类要的效果」。这反向验证了既有砍法（执行细节下放章节、删「若渲染吃力可」伪 prompt、兜底归各章）都是「陌生分身可执行」纪律。
    - **course = 纯内容 artifact，元指引按状态住 state md**：course.md 真的会被分身拿到，所以任何写作姿态的元指引（如「你写的东西会被另一个 AI 冷启动执行」）都不能写进 course.md——它会成为分身的噪音。写作姿态 → authoring.md；读取纪律 → narrating/following.md。**同一份 course，不同状态拿到，表现不一样——解释权在状态 md，不在 artifact**。
    - **顺延待定**：course_meta.v2.md 里两类「元指引住 artifact」同问题——头部元描述（「本文件是启动协议…」）与各节引导注释（`（这课是什么…等。）`）。要么全移 authoring.md（模板=纯骨架），要么 authoring.md 立「替换所有括号注释」硬纪律。
31. **术语 course 字面替换落地（2026-08-08）**：决策 #26/#11 的「待做」项执行完成，执行中的最终裁定与边界：
    - **动词家族最终裁定（执行中用户两次修正）**：备课→创作（用户："备课用创作 不是编排"）；讲课/开讲/试讲/AI 讲/跟随讲/边改边讲保留「讲」（用户："还是用讲"）；课堂状态机→course 状态机；五状态机→四状态机（moshi 实际只注册 default/authoring/narrating/following 四态）。
    - **替换范围**：代码中文面（moshi.py / main.py / course_bundle.py / course.py / regions.py / toolbox.py / window.py / configs.py）、状态纪律 + 模板 + instruction（default / following / narrating / README；course_meta.v2 / course_meta / course_chapter / state_discipline）、测试断言与注释同步。**100 测试全绿**。
    - **刻意保留「课程」**：course 内容文件（`.moss_ws/assets/moshi_courses/` 三个目录）不动（用户指令）；测试 fixture 的 course 描述数据（"单章课程" 等）；决策记录里引用的旧术语（"课程/课""课程 vs 节目"）；对照义（"学校课程""课程百科全书"）。
    - **遗留不一致（未决）**：states/README.md 仍写「五个状态」+ discussing 行（moshi 实际四态，无 discussing 态）；states/authoring.md 空文件（HEAD 260 行，对应 #29「authoring 暂缓」）。
32. **各章补兜底不做（2026-08-08）**：原「应变」5 条素材容错（第1章眼睛不可用→「无眼的我」剪影过渡 / 第3章三图加载失败→字幕·流程图 / 第4章架构图渲染吃力→home 重绘 / 第5章棋盘不可用→「棋盘今天请假」+ 最多两回合硬约束）**不再下放各章**。Key Decision #4 后半「具体兜底下放各章」作废——素材失败的处理不再逐条预设进章节文件。
33. **`_course_overview` 元数据标签整段删除（2026-08-08）**：修过时标签时初拟替换为新节名
    （定位/价值/情景设定/准备）——用户两次纠正：先否掉「资源声明 → frontmatter」（与 load_course
    frontmatter 剥离设计冲突，资源已由【当前 course 资源】块注入），再否掉「四小节名」本身。定论：
    **元数据行删掉整个括注，只留纯指针 `元数据 → {COURSE.md 路径}`**。理由：v2/legacy 模板切换下
    COURSE.md 小节随版本变，索引硬编码任何一套都会过时；小节内容由 load_course 正文/按需读取自然呈现，
    索引不重复披露。同时印证 load_course 泄漏 frontmatter 待做项——泄漏使模型正文里已见 frontmatter，
    剥离后须靠注入块兜住资源披露。
34. **course 定义语义澄清（2026-08-08）**：落地「moshi channel instruction 补 course 定义」待做项时，
    用户两次纠正措辞：
    - 初拟「可装载/卸载的临时节目或体验」→ 用户否决："这是我们现在 course 的意思吗？"——「临时节目/体验」
      不是 course 的准确描述。
    - 定稿语义：**course 是知识内容的载体**。英文 course 本义是航线、航道——不只是一门「课程」；
      知识装进 course，就能基于 moshi 创作、分发、呈现（呼应管线：创作内容 → 分发内容 → 呈现内容）。
    - 边界修正：定义不扯装载卸载、不扯 soul.md。判据 #13 的「有装载有卸载的临时节目」是 course 判定的一部分，
      但属 feature 决策层概念解释，不是 moshi prompt 里该出现的定义——moshi 只见语义，不见判定机制。
    - 落点：instruction.md 第 1 条。
35. **资源下放章节 + next_chapter/jump_chapter 重新引入（2026-08-10）**：course-resources-injection 把
    resources 挂在 COURSE.md frontmatter（CourseMeta.resources），随 load_course 一次性注入【当前 course 资源】。
    本轮**反转**：资源按使用点实际分属各章，聚合在 course 层与「COURSE.md 只做一次性身份披露、执行细节下放
    章节」哲学不符，也丧失了「资源随讲到的章节变化」的能力。改动：
    - **resources 移到章节 frontmatter**（ChapterMeta.resources）——`course_chapter.v2.md` 加 `resources:`
      声明，`course_meta.v2.md` 删掉 resources；模板随 template_version 切 v2/legacy（legacy 无声明 → []）。
    - **next_chapter / jump_chapter 重新引入**（D7 曾删除，见 moshi-course-context-on-demand）：作为「进入某章」
      的显式命令，**返回值直接带该章正文全文**（给了模型调用动机），同时把 current_chapter 指向该章，
      驱动 context 的【当前章资源】随章切换动态变化。两命令只注册在 authoring/narrating/following 三态
      （default 无），受 available 门控（未 load_course 不露面）。
    - **course 层不再持有资源**：load_course 只返回 COURSE.md 正文（course 身份披露），不注入资源块；
      CourseMeta.resources 删除，CourseMetaTemplateConfig 文档同步。
    - 落地：course.py / moshi.py / 模板 / 测试 / 「新的眼睛切分」8 资源迁移到各章 frontmatter
      （按使用点，02 章无素材不写）。108 测试全绿。资源落点演进：course.resources.yml → COURSE.md
      frontmatter（course-resources-injection）→ 章节 frontmatter（本轮）。
36. **收尾关闭（2026-08-11）**：最后一项在范围内任务 `total_duration` 空值悬挂逗号修复
    （moshi.py 列表渲染空时长只渲染章数，补两条测试，113 全绿）。设计已全部落地，feature 升
    completed。去向盘点——authoring 态创作流程 → 专项 feature（创作流程）待设计；长会话越
    history 边界状态摘要/重注入、跨会话多轮 course 状态持久化 → 未来项（非本 feature 职责）；
    摩托车/新的眼睛的 COURSE.md 重构 → 用户拍板暂缓。后续工作承接在
    chapter-structure-protocol（chapter 三元素/模板 v2 默认）。

## 决策方式

- **系统注入覆盖度核对**：每一条"约束"先问——它是否已由系统注入（状态纪律 / LAYOUT.md /
  `_course_overview` / app 描述）？已注入即删，不在 COURSE.md 重复。
- **披露时机分析**：把模型的 course 信息来源按时机列全（一次性 load_course / 每轮 context /
  按需读章节 / 切布局 / 运行时注入），推断 COURSE.md 只承载"装载后立即需要的一次性信息"。
- **格式去留看系统是否通用**：authoring.md 已定义【舞台指示】→ 通用，不写；
  分镜表格虽非系统通用格式，但表格结构模型天然解析，COURSE.md 也不声明读法——专有记号
  （[触发标记]）此前拟走系统层轻提示，2026-08-08 架子定案改判：状态纪律不教格式，
  靠 course 自描述 + authoring 层保证格式一致（见讨论轨迹 #30）。
- **逐点收敛**：关键分叉用 AskUserQuestion 与用户确认（布局删除粒度、分镜表格读法去留、
  模板小节结构）。

## Key Decisions（讨论中，非最终）

1. **COURSE.md 本质职责 = 四小节启动协议（定位 / 价值 / 情景设定 / 准备）**，只在 `load_course` 时披露一次。
2. **系统通用约束不写进 COURSE.md**：口令动线 / 打断委托（状态纪律覆盖）、布局用法（LAYOUT.md）、
   大纲（`_course_overview` 动态拼接）、【舞台指示】格式（authoring.md 定义）。
3. **COURSE.md 不管正文格式（重要决策）**：模型天然解析表格结构，无需「格式声明」；
   分镜表格的专有记号（[触发标记]）是轻量约定，落在系统层（narrating/following 纪律的轻提示），
   不写进每门课认知，也不重复声明读法。
4. **应变伪 prompt 删除**：「若现场渲染吃力可」等 AI 无法判断的词删掉。
   ~~具体兜底下放各章~~ **作废（2026-08-08 拍板：各章补兜底不做）**——素材容错不再逐条预设下放各章。
5. **模板形态：`定位 / 价值 / 情景设定 / 准备` 四小节（重要决策）**：一节一职、引导式、指针非内联。
   定位 = 这课是什么（讲什么/给谁/以什么形式），必填；价值 = 这门课的价值与亮点（为什么值得，
   非达成目标——终点由章节推进天然承载）；情景设定 = 角色/音色/世界设定/互动风格（含课级互动契约）；
   准备 = 开课前需就绪的（系统侧动作 + 提醒用户）。资源节移出见决策 #6。
   每节注释**引导式**（问「放什么」）并以「等。」开放收尾；不写「可选/省略/仅当」等限制预期措辞，
   模板不教人别写什么。5W1H 只作设计时的思考透镜，不作为措辞写进 COURSE.md。
   模板顶部仿 feature TEMPLATE.md 加元描述：course.md 是启动协议、不含正文、资源清单指向 yml，
   开讲靠按章读 `0N-*.md`，读到它不会自动进入讲课/创作状态；
   占位符沿用 feature 体系的 `$UPPER_SNAKE` 约定（`$COURSE_NAME`，H1 同）。
6. **资源移出 COURSE.md → course.resources.yml + 双视图（重要决策，推翻原 #6）**：
   - 原「资源放 COURSE.md」决策被推翻：COURSE.md 资源表与章节内联 locator 双份维护必然漂移
     （「简化的眼睛」悬空引用是已发生实例）；「单一真相源」的宣称与实现脱节。
   - **双视图框架**：**jsonl 注册表 = 资源实体真相源**（权威；reflex viewkit
     `registry.get(locator)` 运行时硬校验，not found 即报错）；**course.resources.yml =
     course 依赖声明**（纯 locator 列表，非模型文档，无需 note）；**章节内联 locator = 使用点**。
     三个视图各司其职，不再重复同一信息。
   - yml 由 **moshi 读**：`load_course` 解析 + 校验 locator，moshi 直接注入【当前 course 资源】
     进自己的 context_messages（channel 级全状态可见）；卸载（`switch_state(default)`）→
     `current_course=None` → 资源块自然消失，零显式 unload 协议。
     **否决 resource_channel 联动**（2026-08-08 拍板：resource_channel 是搜索/近期使用 LRU 桶，
     与 course 生命周期绑定的依赖声明是不同关注点，纯 locator 列表不值得跨 app topic 协议）。
     实现归独立 feature `course-resources-injection`。yml 不进模型。
   - 资源实体（媒体：图片/视频/pdf/ppt/网页/文件 → 可迁移 locator）的生成提示词唯一副本在
     jsonl description——原 COURSE.md 资源表是 9 张 course 图提示词的唯一副本，删表前必须补进 jsonl。
   - **可分发性硬约束**（与存 md/yml 无关）：资源引用必须落在可迁移的 locator 抽象上
     （`xxx://域/路径` 相对寻址），禁 OS 绝对路径（`/Users/...`）。
   - 泛资源 = 媒体资源；音色/角色**非资源**，归认知或系统通道配置，不进资源表（见讨论轨迹 #20）。
   - **资源落点定案为章节级（2026-08-10 修订）**：course-resources-injection 落地时落点是 COURSE.md
     frontmatter（CourseMeta.resources）；本轮下放到章节 frontmatter（ChapterMeta.resources，见讨论轨迹 #35）。
     双视图中的「course 依赖声明」视图从 course 层下移到章节层——资源按使用点声明，随 next_chapter /
     jump_chapter 进章时按当前章注入【当前章资源】，course 层不再持有资源。
7. **course 边界 = 临时节目判据（重要决策）**：course 管「有装载有卸载的临时节目」；
   持久身份（陪伴型/虚拟女友）归 soul.md，不归 course。场景剧是 course，虚拟女友是 soul。
8. **不设「红线/边界」节**：系统层已有内容边界注入；course 特有执行边界下放各章；
   「尺度」类含糊词与「若现场渲染吃力可」同性质，一律不写。
9. **演进状态不在模板解决**：会话窗口内 history 即状态（设大 history 边界覆盖单次互动）；
   越过窗口需系统层状态摘要/重注入机制——独立 workstream，非 COURSE.md 职责。
   跨会话多轮 course的状态持久化标记未来项。
10. **v2 渐进迁移：默认 v2、配置可切回当前（重要决策）**：moshi 加配置开关控制模板/资源机制
    版本（默认 v2，可切 legacy），迁移期兜底——v2 半成品不破坏现有 course。
11. **术语：course 中英混用（重要决策，2026-08-08）**：中文面一律用英文 "course"，不用"课程/课"——
    根除翻译层，course 是代码单一真相源；"临时节目"只作概念解释不作术语（判据 #13 保留）。
    动词家族去教学味（备课→创作、讲课/开讲/试讲等保留「讲」、课堂状态机→course 状态机）。
12. **course = 给分身冷启动执行的 prompt；元指引按状态住 state md（重要决策，2026-08-08）**：
    course.md 是创作者AI写给另一个分身（表演态）冷启动执行的 prompt，不是给创作者自己看的指引文档。
    因此：写作姿态的元指引（「你写的东西会被另一个 AI 执行」）进 authoring.md，读取纪律进
    narrating/following.md，course.md 只留纯内容。同一份 course不同状态表现不同——解释权在状态 md。
    模板头部元描述与各节引导注释同属「元指引住 artifact」问题，待定去留（移 authoring 或硬纪律替换）。

## Open Questions / 下一步

- ✅ 四小节结构定案（定位/价值/情景设定/准备），注释引导式、以「等。」开放收尾（见讨论轨迹 #24）。
- 模板落盘：`templates/course_meta.v2.md` 已定稿四小节版（定位/价值/情景设定/准备），待资源移出落地后替换 course_meta.md。
- 四小节命名（定位/价值/情景设定/准备）与各节措辞是否最终——待资源移出后用真实 course 重写验证。
- ✅ 重写「新的眼睛切分」COURSE.md 为启动协议形态（2026-08-08 完成，见讨论轨迹 #22，
  当时为三节版）。模板随后演进为四小节（见 #24）——四小节改写已随 course-resources-injection
  首批迁移完成（2026-08-08，见其 FEATURE.md「首批 course 迁移」），现为定案的四节版。
- **资源移出落地（独立 feature：`course-resources-injection`，先搭架子后迁移）**：
  ①新建 `course.resources.yml`（纯 locator 列表）；②COURSE.md 删资源节并按四小节
  （定位/价值/情景设定/准备）改写；③moshi.py `load_course` 读 yml + 校验 +
  直接注入【当前 course 资源】进 context_messages（**不走 resource_channel**，2026-08-08 拍板）；
  ④~~resource_channel 订阅 topic + 持有清单 + context 注入~~（已否决）；
  ⑤9 张 course 图生成提示词补进 `pil-image.jsonl` description（删表前唯一副本在资源表）。
  实现轨迹与决策见 course-resources-injection。
- ✅ **配置开关（2026-08-08 落地）**：`course_meta_template` ConfigType（v2 默认/legacy 可切）控制建课模板——
  仅模板版本，资源机制不切（v2 已完整落地、天然向后兼容，legacy 正文 `## 资源` 解析已删不重建）。
  实现归 course-resources-injection。
- ~~**各章补兜底（待做）**~~ **不做（2026-08-08 拍板）**：原「应变」5 条素材容错不再下放各章
  （第1章眼睛不可用→「无眼的我」剪影过渡；第3章感知/思考/执行三图加载失败→字幕/流程图兜底；
  第4章架构图渲染吃力→home chart/diagram 现场重绘；第5章棋盘不可用→「棋盘今天请假」口播 +
  最多两回合硬约束）。Key Decision #4 后半已同步作废。
- ✅ **[触发标记] / 分镜表格读法去向定案（2026-08-08）**：架子 + 解耦原则定案后，决策 #3 的
  「系统层轻提示」改判——narrating/following 是纯状态纪律，**不教格式**。分镜表格读法
  （① ② ③ 并发 / [触发] 门控 / 舞台纪律 / 主体前缀）靠 course 自描述（列头语义 + 编号惯例对模型自明）
  + authoring 层保证格式一致（写的时候自洽、读的时候天然解析，见讨论轨迹 #30、Key Decision #12）。
- ✅ **moshi.py 过时标签（2026-08-08）**：`_course_overview` 元数据行旧标签
  「（大纲/素材索引/角色音色/表演提示）」**整段删除**，不替换为新节名（定位/价值/情景设定/准备）——
  v2/legacy 模板切换下 COURSE.md 小节随模板版本变，索引硬编码任何一套都会在另一版本过时；
  小节内容由 load_course 正文/按需读取自然呈现。资源依赖也不在此披露（已由【当前 course 资源】块
  注入 context，frontmatter 剥离设计下不再指 frontmatter）。行变成纯指针 `元数据 → {COURSE.md 路径}`。
- 其它 course（摩托车 / 新的眼睛）的 COURSE.md 是否同步重构——暂缓（用户"先不用管"）。
- ✅ 价值节注释点破（2026-08-08 用户已改）：course_meta.v2.md 价值注释改为「亮点、愿景、对受众的收获和体验」
  （见讨论轨迹 #27）。
- **课程/课 → course 字面替换（✅ 2026-08-08 完成）**：moshi.py 中文面~30 处（`已打开课程`/`课程两轴`/`绝不挂课`/
  `备课状态`/`按课程大纲`/`课堂状态机` 等）+ 模板 + 三个 course 文件头部 + 本 FEATURE.md/CLAUDE.md +
  测试断言；`load_course`/`COURSE.md`/`CourseMeta` 等英文标识符零改动（决策 #11）。
- ✅ **moshi channel instruction 填充 course 含义（2026-08-08 落地）**：instruction.md 已加 course 定义句
  （第 1 条）：「course 是知识内容的载体。英文 course 的本义是航线、航道——不只是一门「课程」。知识装进
  course，就能基于 moshi 创作、分发、呈现。」原待做文案（可装载/卸载的临时节目或体验 + soul.md 边界）被
  用户否决——定义不扯装载卸载、不扯 soul.md；判据 #13 的「临时节目」只留作 feature 决策层概念解释
  （见讨论轨迹 #34）。
- **未来项（非模板职责）**：长会话越过 history 边界的演进状态（系统层状态摘要/重注入机制）；
  跨会话多轮 course的状态持久化。
- ✅ **load_course 泄漏 frontmatter（2026-08-08 落地）**：`moshi.py` `load_course` 改读解析后
  `course.course.body`（`_parse_course` 已剥离 frontmatter），【COURSE.md 正文】不再含 YAML
  frontmatter——resources 由【当前 course 资源】块显式披露，description/total_duration 由列表/
  定位节承载。测试 `test_load_course_observe_strips_frontmatter` 断言 frontmatter 键值不泄漏
  （101 测试全绿）。
- ~~**frontmatter `description` vs 定位节 双份维护（待做）**~~ **不做（2026-08-10 用户拍板不用管）**：
  `新的眼睛切分` 的 description 与定位节近乎逐字重复（列表视图用 description、演出用定位）——
  接受既有分工，不统一措辞、不生成，放任现状。
- ✅ **`total_duration` 空值渲染（2026-08-11 修复）**：`_context_messages` 列表渲染空时长不再输出
  「（2章, ）」悬挂逗号——`moshi.py` 空 duration 只渲染章数，有则「（N章, 时长）」；补两条测试
  （空时长无悬挂逗号 / 有时长正常渲染），113 测试全绿。
- **两套正文格式并存（待做）**：authoring.md 教【舞台指示】行内格式（`【先·上屏】…` + `→ "台词"`），
  现有课（新的眼睛切分）用三列分镜表格——creator AI 在 authoring 态被教 A 格式、读现有课见 B 格式。
  格式约定在系统层缺位，authoring 重写时需统一。
- **✅ 资源落点章节级（2026-08-10 落地，见讨论轨迹 #35）**：course 层资源（原【当前 course 资源】块 /
  CourseMeta.resources）已下放到章节 frontmatter——【当前章资源】块随 next_chapter / jump_chapter 按当前章
  注入，course 层不再持有资源。原「资源移出落地」Open Question 中③「load_course 读 yml/注入资源块」被
  章节级注入取代（load 只披露 course 身份，不注入资源）；资源依赖声明视图从 course 层下移章节层。
