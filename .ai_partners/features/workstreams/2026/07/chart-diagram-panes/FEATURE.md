---
created: 2026-07-15
depends:
- reflex-home-layout
- home-layout-stagecraft
description: HomeLayout 新增两类内容 pane：diagram（Mermaid 结构图，真流式）与 chart（ECharts 数据图，原子投放
  + 动画即流感）。折线/饼图/流程图/思维导图 等 AI 画图能力，走既有多实例内容模型与体量三级制。
milestone: null
priority: P1
status: completed
status_note: 收口 completed —— 实机复验通过(diagram/chart 全链路 + 三轮实机 bug 修复,orb.js VER21);剩余
  Open Questions 均属可后调项
title: Chart & Diagram Panes
updated: '2026-07-16'
---

# Chart & Diagram Panes

> Use `moss features set-status chart-diagram-panes <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

用户想让 AI 能画图：折线图、饼图这类**数据图**，和 Mermaid 流程图、思维导图
这类**结构图**，并且「流式地渲染出来」（图长出来的过程可见）。

按 reflex-home-layout 沉淀的**开窗判据**（语音说不清 / 语音维持不住 / 交互闭环，
三占一才配一扇窗）检验：数据形状与结构关系是典型的「语音说不清」——表达力互补
性比 text/image 更硬，判据通过，立项成立。

现状：HomeLayout 已有 text/image/video/web/folder/agenda/email/timer 八类 pane，
唯独没有「AI 生成的图」。stream_texts 的 markdown 能覆盖表格/清单，但代码围栏
里的 mermaid 不渲染，数据图更是无从谈起。

## 探索还原指引（给下一个分身，按此路径几分钟还原全部上下文）

1. **先读两个姊妹 feature 的 FEATURE.md**（同目录 `../`）：
   - `reflex-home-layout/`——内容多实例模型（State 每类内容一个 `list` 字段，
     元素即窗口）、focus 语义 `"kind:index"`、事件全链路
     （Append/Stream/Remove/Replace/Clear）、开窗判据；
   - `home-layout-stagecraft/`——体量三级制（stage/tile/float + `_stage_ids()`
     纯函数推导）、boost/ping/scroll 命令、卫星环带、瞬时强调原语。
2. **代码全部在 `.moss_ws/apps/ui/reflex/viewkit/layouts/home/`**：
   - `panes.py`——`PaneSpec`（含 `tier` 字段）、`DEFAULT_PANES` 注册表、
     `PANE_CONTENT_FIELDS`（pane id → state 列表字段的映射，冒头/角标/辅点
     全由这张表推导）。**新 pane = 注册表加一行 + 映射表加一行 + State 加一个
     list 字段**，命令面（`stream_/append_/remove_/clear_`）由
     `viewkit/runtime/event_generator.py` 的 `build()` 按注解自动生成，零手写。
   - `layout.py`——HomeLayout State + AI 隐身 mixin 们（OrbMoodMixin /
     FolderViewMixin / SceneMixin）+ `apply_event` 联动（冒头/钳位/arrival 同步）。
   - `components.py`——各 kind 的窗体渲染（`_stage_cell` 舞台格 / `_aux_card`
     辅点卡按 kind 分发）；新 kind 要在这两处各加一个渲染分支。
   - `orb.js`（VER 18）——每帧幂等 tick 体系（tickClock/tickTimer/tickScroll/
     tickPing…），**改 JS 必须递增 `__mossHomeOrbVer`**。
   - `LAYOUT.md`——原样注入模型上下文的使用说明（reflex-layout-md 体系），
     新命令的语义、CTML 全路径示例、禁忌写这里；MD 中出现的命令名有一致性
     单测守护（必须 ∈ `build()` 生成集）。
   - `home.css`——窗体尺寸分型（`data-focus-kind` / `--cw/--ch` 格变量）。
3. **流式管道现成**：`stream_texts` 的路 = `AppendEvent(data="")` 开窗抢焦点 +
   后续 `StreamEvent` 追加不抢焦点。`stream_diagrams` 完全同构。
4. **测试**：`tests/test_home_layout.py`（126 个，离线纯快：组件编译、handler
   齐全性、hook 纯逻辑鸭子测试、映射表一致性）。新 pane 照抄测试模式。
5. **已知坑（都踩过，别再踩）**：
   - react-helmet + QtWebEngine 隐藏页 = 脚本注入死亡 → 注入 JS 用现成
     `_HelmetSync`（defer=False），渲染逻辑挂进 tick 体系继承 watchdog 自愈；
   - 调试别长期占 3000/8000 端口（MOSHI 固定连 3000）；
   - docstring/LAYOUT.md 即 prompt，命令示例必须写全路径 CTML
     （`<apps.ui_reflex:cmd .../>`），只给正确用法；
   - reflex 纪律：**不允许新增点击交互**，一切操作走 AI 命令。

## Key Decisions

（2026-07-15 与用户首轮讨论的初步共识，实现前可再挑战）

- **拆两个 pane，按内容本性分，不按图表类型分**：
  - `diagram`（`diagrams: list[str]`，Mermaid 源码）——流程图/思维导图/时序图/
    甘特/timeline/四象限，tier=tile；
  - `chart`（`charts: list[str]`，ECharts option JSON）——折线/饼/雷达/热力/
    仪表盘/桑基，tier=tile。
  - 否决「按图表类型拆一堆字段」：命令面与轨道 chip 爆炸，且 ECharts spec 的
    `series.type` 与 Mermaid 首行声明本来就自描述类型；
  - 否决「合成一个字段靠格式嗅探」：违反「结构清晰的专用字段」原则，两者流式
    语义不同，LAYOUT.md 也写不清。
- **流式：两种内容本性两种流法**：
  - Mermaid = 文本，走真流式（`stream_diagrams`）。客户端**乐观重渲染**：
    chunk 到达 debounce 重 parse，**parse 失败保留上一帧合法 SVG**（半截源码
    必然非法，ChatGPT 式 mermaid 流式的标准解法）；
  - ECharts = JSON，半截不可渲染，流式追加是伪需求。`append_charts` 整 spec
    原子投放，**入场动画即流感**（折线从左往右画、饼图展开，免费且更好看）。
    实时数据更新（监控类）后置：ReplaceEvent 值寻址换 spec + `setOption`
    增量过渡动画，等真实需求。
- **渲染走 orb.js 同款 tick 模式**：pane body 渲染藏源码的 `data-diagram-src` /
  `data-chart-spec` 节点，JS 幂等探测、按内容 hash 判重渲染——免费继承隐藏页
  watchdog 自愈，避开 helmet 坑。
- **mermaid.min.js / echarts.min.js 本地 vendored，不走 CDN**：实机设备可能
  离线，CDN 抖动 = 玄学 bug。
- **主题定制是「fancy」的主要来源**：ECharts 透明背景 + 暗色主题 + 发光线条
  贴星河/毛玻璃气质；Mermaid dark theme 变量。比堆图表类型划算。
- **大图独占舞台不加新机制**：思维导图要放大走现成 `boost`。
- **LAYOUT.md 先只推荐 4~5 种 ECharts series 类型**控 prompt 复杂度
  （line/pie/bar/radar/gauge 起步），其余类型能用不宣传。

## 候选扩展（讨论中提过，非本期承诺）

- 日历热力图（GitHub 式，「过去 30 天聊天量」有人格感）、桑基图（流向叙事）、
  力导向关系图（人物/概念网络）、水球图（liquidfill 插件，气质贴心核）、
  Mermaid gitgraph / user journey。
- text pane 的 markdown mermaid 围栏渲染（stream_texts 里顺手画小图）——
  与独立 diagram pane 不冲突，属锦上添花，缓。
- 明确不开：表格/清单类（stream_texts 已覆盖）、大数字卡片（语音一句话说清，
  不过开窗判据）。

## Open Questions

- diagram/chart 的轨道 ring 归属（内环 0 = 流式内容 / 外环 1 = 窗口工具）——
  倾向内环，与 text/image 同族。
- Mermaid 乐观重渲染的 debounce 参数、mindmap 等 beta 语法的版本锁定。
- ECharts 暗色主题具体参数（透明底 + 发光线）实机调。
- 平铺格内的尺寸策略：沿用「窗随内容自适应、格为上限」两级制即可？
  SVG（Mermaid）有内在尺寸，ECharts 需要显式容器尺寸——后者可能要充满格
  （与 web/panel 同款）。
- vendored JS 的体积（echarts.min ~1MB）对 QtWebEngine 首屏的影响。

## Implementation Notes

<!-- Gotchas, non-obvious behaviors, reasons for rejecting simpler alternatives. -->

（2026-07-16 实现完成,待实机验收）

- **vendored 版本**:`assets/vendor/mermaid.min.js`(mermaid@11.9.0,IIFE,
  暴露 `globalThis["mermaid"]`,~2.6MB)、`assets/vendor/echarts.min.js`
  (echarts@5.6.0,UMD,~1.0MB)。注入走 layout.py 的 `_HelmetSync`
  (defer=False),tick 函数每帧探测 `window.mermaid` / `window.echarts`
  存在性,天然容忍脚本异步加载。
- **orb.js VER 18→19**,新增 `tickDiagram` / `tickChart`:
  - tickDiagram:src 变化只记时间戳,**稳定 160ms** 后才 `mermaid.render`;
    失败保留上一帧 SVG 并清 body 残留错误节点(`#id` / `#did`),标记该 src
    已试过,等下次变化。debounce 值待实机调(Open Question 收编);
  - tickChart:尺寸>0 才 `echarts.init`(实例挂 `el.__ecChart`),spec 字符串
    比对变化才 `setOption(notMerge)`,JSON 非法静默保留旧图;尺寸变化 resize;
    断连节点集中 dispose(防泄漏)。
  - 主题 `moss-dark` 在 tickChart 首次运行时 registerTheme:透明底 +
    冷色系(sky/violet/green/amber/pink)+ 低对比轴线,参数实机再调。
- **尺寸分型**:diagram 同 text(定宽 min(100%,860px)、高随内容);chart
  充满格(`.chart-body` 100%,echarts 需要显式容器尺寸)——Open Question
  按预判落地。辅点卡:diagram 截取 220px 渐隐(aux-clamp 模式),chart 170px
  定高小图。
- **ring 归属**:按倾向落内环 0(与 text/image 同族)。
- **update 命令面**:diagrams 是 `list[str]`,不生成 `update_X`,换图走
  remove + 重新投放;charts 迁 `list[dict]` 后自动获得 `update_charts`
  (见下文三验迁移),LAYOUT.md 指引两者已分别写清(一致性单测会抓)。
- 测试:126 个全绿(handler 齐全性、kinds/tiers/rings 断言、FakeState 均已
  收编 diagrams/charts)。

（2026-07-16 实机首验两 bug 修复,orb.js VER 19→20）

- **chart 实机空白根因:QtWebEngine 6.11 GPU 加速 canvas 2D 光栅化损坏**
  (`SkSurface` 初始化失败 / `Context lost during MakeCurrent`)——JS 层完全
  正常(echarts.init 成功、canvas 已创建、setOption OK),就是画不上屏。
  PySide6 offscreen 复现实验四象限定案:GPU on 全黑,`--disable-gpu` 下
  canvas/svg renderer 都完美。修法:**ECharts 换 SVG renderer**
  (`echarts.init(host,'moss-dark',{renderer:'svg'})`)——SVG 走 DOM 合成
  路径,实机已被 mermaid 验证可靠;不动 MOSHI 的 GPU 开关(全 shell 掉帧
  不可取)。展示型图表数据量小,SVG 性能无虞。
- **mermaid 实机黑块根因:dark 主题默认 `primaryColor≈#1f2020` 近黑**,
  暗底上 mindmap 首段/flowchart 节点全成黑块。修法:initialize 显式
  themeVariables 调色板(primaryColor #4a57b8、nodeTextColor/mainBkg/
  nodeBorder/cScale0-11 全套),repro 截图两轮迭代定稿(v1 mindmap 修好但
  flowchart 仍暗,v2 调亮 primaryColor + 显式 nodeTextColor)。
- tickChart 的 `JSON.parse`/`setOption` 失败从静默吞改为
  `console.warn('[moss-chart] ...')`——QtWebEngine JS console 落 MOSHI
  stderr,实机排查不再抓瞎。

（2026-07-16 实机二验三 UI 问题修复,orb.js VER 20→21）

- 用户实机反馈:mindmap 配色丑、甘特图缩成不可读细带、flowchart 节点末字
  被裁 + 竖长图超一屏。headless Chrome + vendored mermaid 搭 repro 复现
  (`/tmp/mmrepro`,临时不入库),截图迭代定稿后落地:
- **末字被裁根因:`fontFamily:'inherit'`**——mermaid 测量文本宽度的临时容器
  挂 body(浏览器默认字体),最终 SVG 显示在 `.home-root`(PingFang SC),
  测量≠显示 → 节点框画窄(CJK 度量差异在 QtWebEngine 尤甚;Chrome 回退好
  所以 repro 不显形)。修法:initialize 顶层 + themeVariables 双处钉
  app 同款字体栈。
- **甘特细带根因:render 不传容器时按 viewport 全宽测量**——gantt intrinsic
  特宽扁,再被 CSS 缩到窗宽,字号等比缩没。修法:`mermaid.render(id,src,
  container)` 传与 host 同宽的隐藏测量容器(挂 home-root 内,字体也一致),
  画出即所见;另调 gantt barHeight/fontSize 让少行 gantt 不至 razor-thin。
- **mindmap 丑根因:rainbow cScale(含橙红绿)扎眼**。修法:调色板收敛为
  冷色同族(靛/紫/蓝/青/teal),贴星河毛玻璃气质。
- **超一屏根因:SVG 只限宽不限高**。修法:`.diagram-svg svg` 加
  `max-height: calc(var(--ch,9999px) - 56px)` + `width/height:auto
  !important`(覆写 mermaid 内联尺寸)→ 等比 contain 缩进格内;
  `.diagram-scroll` 改 flex 居中。
- **repro 拦住的坑:flex 居中 + `.diagram-svg` 不定宽 = 塌缩空白**——
  flex item shrink-to-fit 与 svg `max-width:100%` 互指成循环,SVG 缩为 0。
  `.diagram-svg { width:100% }` 定宽断循环。
- 测试用户自跑;实机复验待做(mindmap 观感、甘特可读性、末字完整、一屏包住)。

（2026-07-16 实机三验:柱状/雷达空白根因与 `charts: list[dict]` 迁移）

- **只有饼图能渲染的根因是框架层类型强转,不是 ECharts**:CTML 对属性值
  `ast.literal_eval`(token_parser),合法 JSON 属性到达命令时已是 dict;
  旧 `charts: list[str]` 生成的 `append_str_command(t: str)` 注解触发
  `prepare_kwargs_by_signature` 的 `annotation(value)` 强转 → `str(dict)`
  产出 Python repr(单引号)→ 前端 `JSON.parse` 必挂。饼图碰巧含 `\n`
  使 literal_eval 失败保持 str,纯属运气。VER 20 加的
  `console.warn('[moss-chart]')` 直接命中此根因——可观测性投资立刻回本。
- **修法:字段类型顺协议,`charts: list[str] → list[dict]`**,否决下游
  literal_eval 兜底(用户拒:太丑陋)。dict 路的 append/update 走 `text__`
  通道参数——**框架契约:接收 CTML 元素正文,恒为 str**,不经属性
  literal_eval,`json.loads` 校验后原样入队,mixin `apply_event` 对
  str/dict 双态都收。前端绑定 `cls.charts[i].to_string()`(JSON.stringify,
  合法双引号 JSON)。红利:list[dict] 自动获得 `update_charts`,换数据
  原窗原地更新,LAYOUT.md 指引已同步。
- **坑:按旧前提(以为 text__ 收 dict)写的单测向 `_func` 传 dict**,
  `json.loads(dict)` 抛 TypeError 后测试内 `queue.get()` 无超时永等,
  挂死整个测试套(pytest 无输出无 CPU)。已重写为按 text__ 真实契约测
  (JSON str 透传 + 非法 JSON 报 CommandError,全带 wait_for 超时)。
  128 个全绿 0.7s。
- 实机验证通过(柱状/雷达/饼图全渲染),用户确认收口。

## Related

- Depends on: reflex-home-layout（内容多实例模型、事件链路、开窗判据）、
  home-layout-stagecraft（体量三级制、boost/ping、tile 平铺几何）
- Related: reflex-layout-md（LAYOUT.md 即 prompt 的写作纪律与一致性单测）