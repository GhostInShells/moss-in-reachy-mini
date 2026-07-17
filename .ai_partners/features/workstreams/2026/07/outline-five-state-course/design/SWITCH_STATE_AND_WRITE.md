# switch_state 指令与课程写通道设计（单章口径）

> 2026-07-14 初稿（分章口径），2026-07-15 按"试点课从写入到展示都单章"决策整体重写；
> 同日第二轮讨论收口命令参数与课程格式（frontmatter 退场），第二、七、十一节为收口后定稿。
> 姊妹篇：FIVE_STATE_DESIGN.md（两轴模型与转移表，唯一权威）。
> 本文覆盖：单章决策、meta/chapter 分工与课程格式定稿、load 与注入分离、
> switch_state 机制、指令显隐、context 按状态分形、写前预检与备课写通道全流程。

## 一、单章决策：章节机制降级为遗留兼容 + 复活项

试点课从写入到展示都按**单章**设计：一门课 = `.meta.md` + `01-all.md` 两个文件，
全部剧本详文在一个章节文件里。这是"无 beat 级位置指针"哲学的逻辑终点——
章节 id 这个粗粒度剧情坐标也交给推断。

**单章课程是现有扫描/加载/注入机制的合法子集**，next/jump_chapter 对它自然失活
（next 进唯一章后永远"最后一章"，jump 无处跳）；《你说我画》《桃花源记》等遗留
分章课照常工作。原"零代码增量"卖点随 07-15 格式收口作废：章节文件去
frontmatter 需 ~12 行扫描侧增量（见第二节），买断的是高频写入文件的全部格式
失败面——遗留课全兼容、随时可反悔的性质不变。

**换来的连锁简化**：

- 三种"回来"（气闸后/自由态后/跟随讲交回）统一成一种：任何回到 narrating 的
  转移 = switch_state 一次调用 + 语义定位（对话史 × 大纲）。没有章节指针可
  陈旧，没有"先 switch 再 jump"的两支编排，没有章内/越章两种难度。
- 剧情轴指令收敛到 load / unload（课程在/不在），两轴正交更干净。
- 显隐矩阵、试讲编排、写通道场景全部变简单（见各节）。

**付出的三个真代价与解法**（各自带复活/回退扳机）：

1. **AI 讲失去节奏锚**（最重）：next_chapter 曾是 20 分钟表演里唯一的机械节拍
   （停顿点 + Observe 重钉 + "这段讲完了"仪式）。解法：narrating.md 纪律改为
   "按大纲逐行讲，讲完一行自然过渡下一行，不压缩、不跳行、不提前收尾"——
   大纲行取代章节做节拍单位；01-all.md 节标题与大纲行一一对应给视觉边界；
   迷路自述探针做仪表。**鉴别诊断预写进测试方案**：探针答得出位置但配速烂
   = 缺机械节拍 → **复活分章**（切分点从排练录音的真实断点长出来）；
   位置都答不出 = 纪律/context 配方问题，分章救不了。
2. **narrating 防剧透降纯纪律**：分章时后文物理不在场，单章后全文在场。
   解法：narrating.md 气闸条款加一句"被打断答问时不引用大纲当前行之后的
   详文原文；问题指向后文则'这个后面会讲到'带过"；测试方案加压力项
   （气闸中故意问后文，看预告还是开讲）。discussing 态不受影响——
   详文退场由状态分形控制，与章节粒度无关。
3. **剧情观测点消失**：chapter id 对单章课恒为 01，位置观测全部落在迷路自述
   探针上（问才知道，没有免费仪表）。对称地，测试项"状态切换不惊动剧情位置"
   平凡化删除，替换为配速专项 + 防剧透专项。

**章节复活条件**（明确写死）：排练发现配速失控/提前收尾（代价 1 的鉴别诊断
走到"复活"分支），或课程时长上到 40 分钟+（context 渐进披露成为真需求）。

## 二、meta / chapter 分工与课程格式定稿

单章下两文件分工变纯：

| | .meta.md | 01-all.md |
|---|---|---|
| 本质 | **坐标系 + 索引**：大纲（一段一行故事走向）、素材语义索引、表演提示（body 一节） | **内容载荷**：剧本详文全文（零 frontmatter 纯 markdown） |
| 常驻性 | 课程加载后**全状态常驻** | **状态门控**：narrating/authoring 在场，discussing/default 退场 |
| 消费方式 | 定位（位置推断基准面）、联想（素材索引） | 讲述（续讲的内容来源） |
| 剧透风险 | 无——大纲行本来就是预告级 | 有——discussing 态它退场的原因 |

**两文件是下限，不能再合并**：这个文件边界恰好就是 context 配方需要的那条线
（"位置和内容是两样东西，详文离场不伤定位"的物理形态）。合成单文件后
discussing 态撤详文就得连大纲一起撤，位置推断的基准面就没了。

**01-all.md 内部按大纲行分节**（`## 光反应` 式 markdown 标题，与大纲行一一对应）。
这是排版不是机制——标题不进索引、不产生 id、机制不解析。消费者两个：
备课 edit 的 old_text 引用锚点；AI 讲的节拍视觉边界。

### 课程格式定稿（2026-07-15，"字段退场、语义进文本"走到底）

- **01-all.md 零 frontmatter**——纯 markdown。`id/title/order` 由扫描从文件名
  回退推导（`01-all.md` → id `01-all`，title 取词干，order 取文件名排序位次），
  唯一性由文件系统白送。缺 id 静默消失、坏 YAML、id 撞车三个失败模式一次性
  全灭，高频 edit 目标文件的格式失败面归零。回退逻辑 ~6 行，只落
  `course_storage._scan_course`（`course.py` 的 `scan_courses` 未被任何处引用，
  是死代码，不同步改、可顺手删）。
- **.meta.md frontmatter 只剩 `description`**——课程列表 / Layer 2 标题 /
  title 反查三处消费 + 草稿标记载体，全课唯一的结构化字段（单字段承重，
  防线：脚手架生成 + 预检非空 + create 双查重）。`performance.rhythm/
  continuity/fallback` 退场进 body `## 表演提示` 一节——机制对它零结构性消费
  （只拼一句话注入），是内容不是结构；`total_duration` 可写可不写。
  **实现升级（07-15 第 6 项，超出本稿原口径）**：原"遗留课字段照读照渲 +
  三键全空守卫"作废——performance 通道整体拆除（`Course.performance` 与
  扫描侧 `performance_*` 字段删除，机制不读不渲），遗留课 frontmatter 保留
  但与 name/interaction 同为死字段。同批把**章级元数据全部划入不注入**：
  章头的主题/建议布局/时长、章节索引布局列、next/jump Observe 的"本章需要
  布局/时长"一并拆除，`Chapter.theme/suggested_layout/duration` 字段删除。
  判断原则：**context 里的行为指导只有两个来源——状态 md（纪律）+ 课程文本
  本身**，机制不从 frontmatter 抬结构化行为提示当第三个声音。核查：四门
  遗留课 body 全部自描述（布局指令都写在 body 里），《你说我画》布局提示
  仅在 frontmatter——拍板暂不处理。结构化字段收敛到真承重的 `id/order/
  title`；多章课详文章头保留 `第N章「title」` 一行（定位，不是行为提示）。
- **死字段禁令**：现存课程 `.meta.md` 里的 `name:`、`interaction:`、`staging:`
  机制不读、渲染不注入（《你说我画》frontmatter 里的跟随纪律 rules 表演时
  模型根本看不见）——脚手架不生成，编排与状态 md 不引用。
- **表演提示优先级纪律**：performance 进 body 后随 meta 全状态常驻（原来只
  渲染进 Layer 2）。须立规：**状态纪律（Layer 0）压过课程表演提示**；
  `## 表演提示` 只写课程特有且不与状态纪律冲突的内容（配速细节、素材容错），
  不写"谁讲、何时停"这类状态管辖的事。写进 authoring.md 写作判据。
- **单章详文注入无章头装饰**：现渲染层会给单章课渲出"第0章「01-all」主题：
  （空）"空壳（main.py:195-198）——context 分形实现时定死：单章课详文注入 =
  body 原文。并入分形规格，零额外工作量。

**作者面硬约定收敛后只剩四条**（判断原则：**硬约定住低频文件**——复杂度
分布与编辑频率分布对齐，最常改的文件零约定，唯一有约定的文件低频且预检兜底）：

| # | 约定 | 谁遵守 | 谁拦 |
|---|------|--------|------|
| 1 | 课程目录含 `.meta.md`；章节文件名 `0*.md` | 脚手架（AI 不手工碰） | write filename 白名单 |
| 2 | `.meta.md` frontmatter：`---` 成对、YAML 可解析、内部无字面 `---` | AI（仅 edit .meta.md 时暴露） | 写前预检，拒写 + 报具体行 |
| 3 | `description` 非空 | 脚手架生成，AI 只在去草稿标记时碰一次 | 写前预检 |
| 4 | 任何文件以 `---` 行开头 ⇒ 必须是合法 frontmatter；否则内容完全自由 | AI | 写前预检 |

第 4 条是统一规则：01-all.md 不是"禁止 frontmatter"而是"不需要"——正常写法
（`# 标题` 开头）走零约定路径；一条预检同时罩住新课纯 markdown 与遗留分章课
的 edit，不按文件类型分叉。

## 三、load 与注入分离：概述台阶取消

现状两段式（load 进"概述层"→ next_chapter 进第一章）是分章渐进披露的产物，
单章下纯属摩擦。拆成两个概念：

- **加载（load_course）**：整门课一次读进内存（meta + 全文详文）。剧情槽二值：
  课程在/不在。单章课加载后 `current_id` 直接置为唯一章，
  **不存在"已加载但未进入"的中间态**。
- **注入（context 分形）**：内存里有什么 ≠ 模型看见什么，每状态配方决定投影
  （第六节）。

**load 管"有没有"，状态管"看什么"**——披露控制权从剧情轴的台阶整体移交状态轴
配方，两轴正交在加载问题上的贯彻。原"强制开讲"两处文案（main.py Layer 2b
"立即调用 next_chapter"指令、load_course Observe 的"直接推进"）随概述层消失而
自然拆除：load_course Observe 改中性文案（"已加载 X"），开讲节奏归 narrating.md 管。

遗留分章课兼容：load 本来就全读（`_load_course`），next/jump 只是 narrating
投影里"详文 = 哪一章"的选择器；单章课选择器恒指唯一章——机制统一无特例。

## 四、机制选型与 switch_state 命令

### 选型：框架 StatefulChannel（2026-07-16 推翻手写选型）

> **本节结论已推翻**，改用框架 `with_state` + 内建 `switch_state`。落地记录见
> 跟进 feature `moshi-stateful-channel`；本节下方保留原手写论证作考古。

**推翻理由**：原论证的核心反对——"拆五个 ChannelState 得让剧情数据穿过状态对象
边界"——不成立。五个状态用 `new_channel_state()`（PyChannelBuilder）在
`build_moshi_channel()` 里以**闭包**定义，剧情槽（`course`/`current_id` nonlocal）
照旧共享，从不穿越对象边界。而框架的 **main_state（公共命令 + 公共 context）+
五个 ChannelState（各自纪律 md + 专属命令）** 恰好把"状态 × 剧情两轴正交"落成
结构：状态槽 = `switch_state`（框架内建），剧情槽 = load/next/jump，天然两轴。
"复活条件（指令集分化到互不相干）"提前兑现——五态指令集本就互不相干。

**接受的框架内建取舍**：
- `switch_state` 返回固定文案（非纪律全文）、同名切换 no-op（"already running"）、
  内建命令不可同名覆盖。原"Observe 返回纪律全文钉状态"的幂等重钉探针**丢失**——
  纪律改由激活态的 `context_messages` **每轮常驻注入**兼代（钉状态的效果保留，
  探针副产品接受丢失）。
- 状态清单 + 当前状态名由框架 `<states>` 块常驻显示，手写【当前状态】观测行删除。
- 内建 `stop_current_state` 在非 default 态可见且不可隐藏（清空为无态、脱离五态
  模型）——靠状态 md 纪律封印"回默认态一律 switch_state(default)"。

---

### （考古）原选型：手写命令，不用框架 StatefulChannel

框架自带 `blueprint/states_channel.py`（每状态一个完整 ChannelState，排他切换）。
不用：五状态共享同一份剧情运行时（course，main() 的 nonlocal），拆成五个
ChannelState 得让剧情数据穿过状态对象边界，重构远超增量本身，且把两轴重新搅在
一起。我们要的三样手写极便宜：md 注入 = 一条 context message；显隐 = 框架原生
`available=`；观测点 = 一个字符串变量。
**复活条件**：各状态指令集分化到互不相干时再迁移。

### （考古）原 switch_state 手写实现

> 已由框架内建 `switch_state` 取代，下方代码不再是现状。

```python
current_state: str = "default"          # 启动即默认态
states_dir = Path(__file__).parent / "states"

@channel.build.command()
async def switch_state(name: str) -> Observe:
    """切换课堂状态。name ∈ default/authoring/narrating/following/discussing"""
    nonlocal current_state
    path = states_dir / f"{name}.md"
    if not path.exists():
        return Observe.new(f"未知状态 '{name}'。可用：...")
    current_state = name
    return Observe.new(f"已进入状态 {name}。本状态纪律：\n\n{path.read_text()}")
```

- **Observe 返回纪律全文**（钉状态解漂移）。副产品：幂等——重复切同名状态 =
  重新钉纪律，排练可当探针。
- **不校验转移合法性**：合法路径靠出口表纪律。转移表是纪律权威，焊进代码改表
  就要改代码；排练也需要人工强制切态的自由度。机制只校验状态名存在。
- **状态 md 每次现读不缓存**：排练中改纪律热生效不重启——"纪律从排练长出来"
  的迭代节奏关键。

### 状态槽注入（Layer 0）与观测点

`context_messages()` 头部：

```python
# ═══ Layer 0: 状态槽 — 始终可见 ═══
state_md = (states_dir / f"{current_state}.md").read_text()
messages.append(Message.new("moshi_state").with_content(
    f"【当前状态】{current_state}\n\n{state_md}"
))
```

- 放最前：纪律是解释后续内容的框架。
- 首行 `【当前状态】xxx` 即状态观测点（单章后唯一的机制观测点，见第一节代价 3）。
- 状态槽永远非空（启动即 default.md）；现有 `instruction()` 的"禁止自动加载"
  让位给 default.md，避免双头。

## 五、指令显隐：硬矩阵管可用性，纪律管用途

框架原生：`@channel.build.command(available=fn)`，fn() False 时命令从模型可见集
动态消失（ctml_shell `available_only=True` 过滤）。

| 指令 | default | authoring | narrating | following | discussing |
|---|---|---|---|---|---|
| switch_state | ✓ | ✓ | ✓ | ✓ | ✓ |
| load_course | ✓ | ✓（翻参照/备课加载） | ✗ | ✗ | ✗ |
| unload_course | ✓ | ✗ | ✗ | ✗ | ✗ |
| create_course | ✗ | ✓ | ✗ | ✗ | ✗ |
| write_course_file | ✗ | ✓ | ✗ | ✗ | ✗ |
| edit_course_file | ✗ | ✓ | ✗ | ✗ | ✗ |
| next/jump_chapter | ✗ | ✗ | 仅遗留分章课 ✓ | ✗ | ✗ |

- next/jump 不删（伺候遗留分章课），但 available 做准：
  `lambda: current_state == "narrating" and course and len(course.ordered_ids) > 1`
  ——单章课加载时对模型直接不可见，连失活残留都没有。试点课的状态 md 不再提它们。
- 选**硬隐藏**的理由：指令边界是状态的定义性特征（准入判据"context 配方**或
  指令集**不同才是状态"），机制化 = 让配方矩阵成真；失败模式可观察（矩阵设计
  错则 AI 幻觉调用不存在的命令，报错一眼可见，比"可见但违纪"易归因）。
- **显隐二值，用途约束仍是纪律**：authoring 态 load_course 可见，"仅翻参照"
  靠 authoring.md 管——矩阵不表达用途语义。
- 对立方案（记录）：全可见纯纪律软边界。更符合"一切皆提示词"，但放弃框架白送
  的机制。排练若发现硬隐藏妨碍跨态救场，单条放开。

## 六、context 按状态分形（配方矩阵的机制落点）

FIVE_STATE_DESIGN 第七节配方矩阵的实现 = `context_messages()` 里按
`current_state` 的一个分发（~20 行），不是给备课加 if 特例：

| 状态 | Layer 0 | 剧情内容 |
|---|---|---|
| default | default.md | 无（硬地面态：剧情槽空，绝不挂课——"课程纪律的不在场"） |
| authoring | authoring.md | **全量原文视图**（.meta.md + 01-all.md 磁盘字节原样） |
| narrating | narrating.md | 概况（渲染）+ **详文**（单章课=全文；遗留课=当前章） |
| following | following.md | 概况 + 详文留槽（纪律不抢戏，v0 保留） |
| discussing | discussing.md | 概况 + 拓展（搁置）；**详文退场** |

"详文在场/退场"这个开关从来是状态分形管的，不是章节机制管的——单章化只影响
"在场时是多少"（当前章 → 全文），不影响"哪些状态在场"。

**概况与详文的实现形状（07-15 落地口径）**：概况 = 标题 + 章节索引（仅多章课，
`order. title` 两项无布局列）+ meta body；详文 = 单章课 body 原文零装饰、
多章课 `第N章「title」` 一行定位 + body。章级元数据（主题/布局/时长）不注入，
理由见第二节"章级元数据全部划入不注入"。

### 备课态 = 全量原文视图（source view）

从 edit 可靠性需求反推出的准确含义：

- 现状 Layer 2 是**渲染后的消费视图**（`【表演纪律】xxx` 格式化产物）——对着
  渲染视图引用 old_text 与磁盘字节永远对不上，edit 根本不可用；
- 故备课态注入已加载课程全部文件的**磁盘原文**（单章下恰好就是两个文件，最小）。

**备课 = 原文视图（所见即所改）；讲课 = 渲染视图（所见即所讲）。**
三个红利：old_text 保证与磁盘一致（配合写后 reload 闭环）；写前不需要定位动作
（原文常驻在场）；frontmatter/节标题格式范例永远在 context 里。
体量：单课全量原文 10–20KB，只有备课态吃。

## 七、写通道：storage 实现 write_file + channel 命令做门面

现状两层皆断：`CourseResourceStorage.put/delete` 抛 NotImplementedError，
ghost 在 show_moshi mode 下无写通道。写能力放 storage 类上：

- **storage 层**：实现 `write_file(course_name, filename, content)`（写前预检 →
  落盘 → refresh）与 `create_course` 脚手架。写能力在类方法上，任何构造路径
  出来的实例（含 mode resources.py 注册的）都有，不另开后门。
- **契约 `put(item)` 缓实现（07-15 实现时收口）**：今天没有任何通用搬运流程
  写课程（toolbox 的 put 走素材 storage），说不清使用场景的插座不装——
  保持 NotImplementedError + 注释"有 hub 装课/跨库复制场景再实现"（届时
  ~10 行薄封装转调 write_file）。原稿"实现 put() 走资源体系正路"的真正诉求
  （写能力在 storage 类、channel 只做门面）由 write_file 满足。
- **channel 层**：moshi 写命令做 ghost 门面，内部走 storage——与 load_course
  同构。storage 校验失败抛结构化异常 `CourseWriteError`（message 面向 AI），
  channel 捕获转 Observe 报错——防线在最底层，门面只管翻译。

### 命令集四条（2026-07-15 收口定稿）

```python
create_course(name, description)   # 脚手架：.meta.md + 01-all.md（格式示范级占位）
write_course_file(course_name, filename, content)            # 整写：磁盘全文，一个字节不差
edit_course_file(course_name, filename, old_text, new_text)  # 局部改：唯一精确匹配替换
unload_course()                    # 卸载剧情槽（转移 #14 的剧情轴半边）
```

签名决策记录：

- **create 两参 `(name, description)`**：目录名与简介都由 AI 起——起名是语言
  任务，归 AI 不归机制（一参推导意味着机制做音译/翻译，方向反了）；中文目录名
  是仓库惯例（你说我画/桃花源记），完全合法。第二参对应 `.meta.md` 的
  `description` 字段（"name — 一句话简介"惯用写法），沿用现有字段零机制改动，
  故叫 description 不叫 title。唯一性归机制：name + description 双查重。
- **old_text/new_text 形态不动**：这是 LLM 训练语料里 str-replace 编辑器的
  标准形状，模型对"逐字复制、唯一匹配"有强先验，自创形态 = 放弃免费的可靠性。
- **content = 磁盘全文，不拆 frontmatter**：备课态原文视图所见即所写，同一
  文件只有一种表示；防写坏靠写前预检 + 自校环，不靠参数形态。
- **filename 自由字符串**（伺候遗留分章课与未来拓展.md），机制校验两条：
  拒路径穿越（含 `/` 或 `..` 即报错）；write 限 `.meta.md` 或 `0*.md`——写个
  扫描通配罩不住的文件名 = 静默消失的新形态，必须在门口拦。

### create_course：脚手架放机制侧

- **模板由机制渲染**，不让 AI 手写初始骨架——确定性交给代码，AI 的创作从
  "填模板"开始。生成 `.meta.md`（frontmatter 仅 description + body 的大纲/
  素材索引/表演提示占位）+ `01-all.md`（`# 标题` + 格式说明注释 + 一个示例
  节占位，零 frontmatter）。
- **脚手架的节占位是格式示范级，不是真实节骨架**——create 发生在大纲商定之前，
  机制不可能从尚不存在的大纲推节标题（初稿"脚手架含节标题占位"的时序矛盾，
  07-15 挑明）。真实节骨架是大纲定稿后 AI 的一次显式 write（编排见第九节）。
  **拒绝**"write .meta.md 时机制顺手重生成 01 骨架"：写命令隐式动另一文件 =
  复合指令，且大纲后期微调会冲掉已填详文。
- 01-all.md 与 .meta 同生 → `ordered_ids` 永不为空（id 文件名回退后任何
  `0*.md` 都计数，更不可达），零章节 IndexError 正常流程绝迹（守卫仍加 2 行保险）。
- **撞名即报错**（name + description 双查重），报错列出现有课程、引导走
  load_course——"title 勿撞名"从纪律提醒变机制拦截。
- 草稿标记落在 description（`【备课中】X — …`）：半成品在课程列表一眼可辨；
  备完最后一步 edit 掉标记。v0 无 delete，半成品人工清理。

### write vs edit 分界：不在文件类型，在改动形状

单章口径的场景 × 文件 × 操作矩阵：

| # | 场景 | 目标文件 | 操作 | 频率 |
|---|------|---------|------|------|
| 1 | 脚手架（新课） | meta + 01-all | create_course | 每课一次 |
| 2 | 大纲商定后初稿落盘 | .meta.md | write（占位大半要换） | 每课一两次 |
| 3 | **节骨架落盘（大纲定稿后）** | 01-all.md | **write**（示范占位推翻：N 个 `## 大纲行标题` + `（待填）`） | 每课一次 |
| 4 | 大纲微调/挂素材缺口 | .meta.md | edit | 中 |
| 5 | 素材语义索引补条目 | .meta.md | edit | 中 |
| 6 | **逐节填详文** | 01-all.md | **edit**（old_text = `## 节标题` + `（待填）`，短且必然唯一） | 每节一次 |
| 7 | **试讲改稿（一条意见一处改）** | 01-all.md | **edit** | **高——主导** |
| 8 | 全本推翻 | 01-all.md | write | 低 |
| 9 | 表演提示微调（body 一节） | .meta.md | edit | 低 |
| 10 | 备完去草稿标记 | .meta.md | edit | 每课一次 |

判据一句话（写进 authoring.md）：**文件不存在 → write；存在且改一处 → edit；
存在但大半推翻 → write**。edit 的适用边界 = 引用成本 < 重写成本。

相对分章版的重心变化：原"新章节初稿 = write 新文件"变成"逐节填详文 = edit"
——**edit 占比进一步上升**，可靠性重心更向 exact-string 匹配倾斜，反向加固
两个决策：节骨架先行落盘（占位即锚点）；备课态原文视图是 edit 的前提。

### edit 用 exact-string 替换，不用行号

- 行号编辑不做：LLM 对行号不可靠，文件一变行号全漂，context 注入也不带行号。
- exact-string（old_text 唯一精确匹配）：原文视图在场，引用零成本；失败自愈
  （没匹配/多匹配 → Observe 报错，AI 对着 context 原文重试）；未触及部分逐字节
  保真——**静默回归被机制排除**（LLM 重写全文顺手"改进"未被要求动的段落，
  是比写坏 frontmatter 更难察觉的失败模式）。
- 不做 replace_all、不做批量——一次一处，节奏与试讲环"提一条改一条"对齐。
  排练见批量需求再加。

### edit 失败 Observe 报错形态（节标题坐标系）

- **0 匹配**：`old_text 在 01-all.md 中找到 0 处。请对照 context 中的原文视图
  逐字复制（注意空行、全角/半角标点），勿凭记忆转述。`——不回显文件内容
  （原文视图本来就在 context 里，且 reload 后必然新鲜），只纠正行为。
- **多匹配**：`old_text 出现 3 处（位于：## 光反应、## 暗反应、## 收束）。
  请扩大引用范围（多带前后各一行）使其唯一。`——位置用**所在节标题**报，
  不用行号（注入视图无行号，行号帮不上锚定）；节标题是 AI 视野里真实存在的
  锚点，报错坐标系与注入视图同构。
- **成功**：自校环格式 + 改动定位——`已改 1 处（## 光反应）。重扫：课程有效，
  节结构：开场 → 光反应 → 暗反应 → 收束。`
- **节标题提取是纯显示、标题非必须（07-15 实现时明确）**：提取只服务上述两个
  Observe 显示面，不进索引、不产生 id，"标题是排版不是机制"不变量不破。
  零 `##` 标题的文件完全合法——报告退化为只报"课程有效"，多匹配报错退化为
  报次数 + 扩大引用建议；匹配位置在首个标题前记为「文首」。

### 写前预检（比自校环更早的一道门）

07-15 代码核查发现比"静默消失"更坏的失败：`yaml.safe_load` 解析失败抛的异常
无人接（`_scan_course` → `scan()` → `refresh()` 一路裸奔）——写坏一个文件的
YAML，自校环 refresh() 当场炸，**所有课程一起不可用**。静默消失（缺 id）与
全局崩溃（坏 YAML）是两种失败，自校环只防得住前一种。故写命令在落盘**前**
先在内存里校验（与 3b14080 manifest import 预检同款思路：门口预检，不事后收尸）：

- 统一规则（硬约定 #4）：内容以 `---` 行开头 ⇒ `_split_frontmatter` +
  `yaml.safe_load` 必须通过；否则内容任意。
- `.meta.md` 附加：description 非空。
- 不过则拒写，Observe 报具体违反哪条（"frontmatter 第 3 行 YAML 解析失败：…"）
  ——磁盘永远不会出现扫不动的文件。
- `refresh()` 仍加 per-file try/except（~4 行）兜底人手改文件的场景：坏文件
  降级为"跳过 + 计入报告"，不崩全局。

### 写操作不依赖任何定位

写命令目标是显式参数（course_name, filename），不依赖 current_id——单章下
这一条更彻底：全课就两个文件，"写哪"的歧义连产生的土壤都没有。

### 写后自校环（防"静默消失"的第二道门）

`scan()` 遇缺 id 章节静默跳过（`if not ch_id: continue`，course_storage.py:261）
——id 文件名回退后新课不再可达此路径，但遗留课 + 人手改文件仍在。写命令规格
五步一体：

**写前预检 → 写 → storage.refresh()（更新 available 索引）→ 若被写课程 ==
当前加载课程则 reload（同步派生视图）→ Observe 报告扫描结果 + 节标题列表**

```
Observe: "已写入 光合作用/01-all.md（覆盖）。重扫：课程有效，
节结构：开场 → 叶绿体 → 光反应 → 暗反应 → 收束。"
```

若重扫发现文件从索引消失（人手改坏的兜底场景），Observe **显式警告并给修复
指令**（"01-all.md 已从索引消失，请检查 `---` 分隔与 frontmatter"），不许静默。
报告节标题列表顺带核对 edit 有没有改坏节结构。refresh 进环根治"available
只扫一次、课程目录必须启动前建好"的坑——备课态可从零建课。

条件 reload 的准确表述：**被写课程 == 槽内课程才 reload**。不是特判，是一般
规则"磁盘变了 → 同步派生视图（若存在）"的自然退化：主路径（备课编排保证被备
课程在槽里）恒真；唯一例外是翻参照（槽里是参照课，写的是新课）——无条件 reload
反而变隐式 load（写命令悄悄动剧情槽 = 复合指令，拒绝）。

### unload_course

转移 #14 "今天到这" = switch_state + 卸载两轴动作。switch_state(default) 机制内
自动卸载 = 状态指令动剧情槽，破坏正交。故补剧情轴指令，仅 default 可用 →
编排自然是先 switch 后 unload，写进 default.md 出口表。
#13（备课"退出课程/备完了"→默认）**同样卸载**：default 是硬地面态
（`默认 ⟺ 剧情槽空`），凡进 default 必伴随 unload，#13 与 #14 一致。备好的课
已存盘，卸载只是出内存，下次"开始讲 X"重新 load（便宜，不丢）。
**无"挂着课的 default"**——旧稿"#13 不卸载让课挂槽"随 #4 重写为"聊聊 X"
（总带 load）而失去理由：备课暂停不去 default（沉默即留在 authoring），
"备完想聊"走边改边讲态内条款，都不需要 default 挂课。

## 八、位置推断：三种"回来"统一成一种

单章最大的连锁简化。原三种回归难度（气闸后 < 自由态后 < 跟随讲交回）的差异
一半来自"Layer 3 是否陈旧/在场"；单章后没有指针可陈旧、详文全文在场：

- **统一规则**：任何回到 narrating 的转移 = switch_state 一次调用 +
  语义定位（对话史里最近课程发言 × 大纲行）+ 半句承接。
- **跟随讲交回**："你来讲" → switch_state(narrating)，完事。没有指针物化、
  没有先 switch 后 jump 的编排、没有章内/越章分支。乱序跟随（人跳段）不再有
  机制惩罚，纯粹是推断质量问题——探针测它。
- **following 态为何始终不需要 next/jump**（分章版遗留问题，单章下彻底消解）：
  跟随渲染消费的是大纲 + 素材语义索引（meta 常驻，课程级不分章），不消费位置；
  边听边"同步指针" = 隐式位置指针换马甲回魂。单章下这两个指令对试点课
  根本不可见，问题不复存在。
- **气闸后续讲**：v0 靠对话史推断（距离两三轮，最易）。若将来运行时提供
  **命令级执行进度回流**（上轮 CTML 哪些命令真正执行成功/被取消），气闸条款
  一行增量即可受益（"以成功清单定续点"）——那是测量不是记账（运行时自动记录
  的执行事实，AI 零维护），不违反"无位置指针"决策；它管轮级续点，不管场级
  位置，也不管配速（配速失控不产生打断信号，第一节代价 1 的扳机原样保留）。
  本设计不依赖该机制。

## 九、"备一下 X" 完整编排（写进 default.md 出口表）

```
"备一下 X" →
  switch_state(authoring)
  → X 在课程列表？ load_course(X)                    # 已有课：加载改稿
  → 不在？        create_course(X) → load_course(X)  # 新课：脚手架 → 立即加载
```

三次独立调用，纪律编排，不做复合指令。

新课建立后的标准写入序列（写进 authoring.md）：口头商定大纲 → write .meta.md
（初稿落盘）→ **write 01-all.md 节骨架**（N 个 `## 大纲行标题` + `（待填）`，
推翻脚手架示范占位）→ 逐节 edit 填详文。节骨架先行使后续每节 edit 的
old_text = `## XX` + `（待填）`——短、唯一、必然匹配。

**不变量：进入备课流程后，被备课程始终在剧情槽里**——写→改→试讲全程有文件
可读。脚手架先行三红利：格式知识不悬空（模板即范例在 context 里）；edit 从
第一刻可用（有文件才有 old_text）；零章节 bug 天然绕开。

**试讲三层**（单章简化版，粒度见 FIVE_STATE_DESIGN 第二节 ②）：

1. **边改边讲**（态内条款，日常）：人"讲讲这段/听听效果" → 不切态，AI 从
   原文视图里取刚编辑的那一小块讲出来 + **画布同动**，讲完回共创对话。零切换、
   零新指令——备课中一切"就着内容聊/验证"都走这里，**不切 discussing**。
2. **完整走查**（#11）："从头走一遍/完整试讲" → switch_state(narrating) 一步
   （无 jump——位置在人的口令里，AI 开口时语义定位到节标题）；出口条目写明
   "**讲完该大纲行的内容即停**，不自动往下一行走"——续讲本能与气闸"答完即停"
   同族纪律。
3. **叫停回改**（#12）：走查中人叫停/提意见 → switch_state(authoring) 回来改。

## 十、端到端流程（《光合作用》推演，单章口径）

1. **默认态**：Layer 0 = default.md；Layer 1 = 课程列表。
   人"备一下光合作用" → switch_state(authoring) → create_course → load_course 三连。
2. **备课态**：Layer 0 = authoring.md；剧情内容 = 全量原文视图（.meta.md +
   01-all.md 脚手架示范，磁盘字节原样）。大纲先行：口头商定后 write .meta.md；
   微调 edit。
3. **节骨架 + 填详文**：write 01-all.md 节骨架（`## 大纲行标题` × N +
   `（待填）`）；再逐节 edit 换详文（每节一次）；每笔 Observe 报告节结构核对。
4. **试讲环**：人"从头走一遍"（整体）→ switch_state(narrating) 走查，或
   "讲讲叶绿体这段"（局部）→ 态内边改边讲不切态；走查中人叫停提意见 →
   switch_state(authoring) 翻回原文视图 → 一处 edit → 再演。**每圈一处 edit。**
5. **收工**：edit 去草稿标记 → "退出课程" → switch_state(default) + unload_course
   （#13 卸载，回硬地面态）。剧情槽空，改天"开始讲 X"重新 load。

## 十一、体量、落地顺序与收口记录

- **switch_state 增量**：本体 ~15 行 + available 矩阵 ~6 行 + context 分形 ~20 行
  + 概述台阶取消/文案拆除 ~8 行 ≈ **50 行**（讲课侧前置，排练依赖）。
  **已落地（07-15，连同 unload_course 提前进批 + 章级元数据拆除）**。
- **扫描侧格式增量**（可与 switch_state 同批，**手写试点课依赖它先落**）：
  id/title/order 文件名回退 ~6 行 + scan per-course/per-file 容错。
  原"【表演纪律】渲染守卫 ~2 行"随 performance 通道整体拆除作废（见第二节）。
  **已落地（07-15）**：16 个既有测试全过 + 端到端验证（遗留课不变、
  文件名回退、坏 YAML 容错、_meta 原文视图）。
- **写通道**：storage.write_file/create_course + create/write/edit 三命令 +
  写前预检 + 自校环（unload_course 已随第 6 项提前落地）。
  **已落地（07-15 第 8 项，提前于试点课实施）**：storage 侧 write_file/
  read_file/create_course/预检/CourseWriteError + 显示助手 section_titles/
  match_sections；channel 侧三命令（available 限 authoring）+ `_post_write`
  自校环（重扫 available → 索引消失显式警告 → 条件 reload → 节结构报告）；
  contract put() 缓实现（见第七节）；authoring.md 写通道段落已摘帽，
  default.md 资源清单同步修正（create_course 归 authoring，见下）；
  16 个写通道测试 + 16 个既有测试全过。
  顺带修正：default.md "可用指令与资源"原把 create_course 挂在 default 名下，
  与显隐矩阵（create 仅 authoring 可见）矛盾——出口表"先 switch 后 create"
  的编排本身无误，仅资源清单是矩阵定稿前的遗留表述，已改。
- **状态 md 清理**（switch_state 实现前做）：五个 md 里 next/jump、章节相关
  表述按单章口径清理；narrating.md 补配速纪律与防剧透特化条款；
  authoring.md 补 write/edit 判据、试讲边界与表演提示写作判据（状态纪律压过
  课程表演提示）；default.md 补"备一下 X"编排与 unload 出口。README.md 口令表同步。

### 07-15 收口记录（原待议清单五问全部落定）

1. **create_course 两参 `(name, description)`**——起名是语言任务归 AI，唯一性
   归机制双查重；中文目录名合法（仓库惯例）；第二参沿用现有 description 字段。
2. **节标题占位 = 脚手架格式示范级**；真实节骨架 = 大纲定稿后 AI 一次显式
   write（初稿"脚手架含节占位"与"create 早于大纲"的时序矛盾由此解开）。
3. **write/edit 签名保留草案形态**；old_text/new_text 沿用 LLM 先验最强的
   str-replace 形状；filename 白名单 + 路径穿越校验。
4. **content 不拆 frontmatter**——磁盘全文一个字节不差，与原文视图同构；
   防写坏靠写前预检 + 自校环，不靠参数形态。
5. **edit 失败报错用节标题坐标系**；写前预检拦坏 YAML（否则 refresh 全局
   崩溃）；索引消失显式警告。
6. （超出原清单）**课程格式定稿**：01-all.md 零 frontmatter、.meta.md 仅
   description、performance.* 退场进 body——见第二节。

仍开放：

- 指令显隐硬矩阵：排练若妨碍跨态救场，单条放开。
- 章节复活扳机的判读细则：配速专项 + 探针鉴别诊断，随排练迭代。
