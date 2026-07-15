---
created: 2026-07-13
depends: []
description: show_moshi 导演 App 的原生桌面壳：PySide6 无框窗口 + Apple 式极简风格， 内容流式渲染嵌 Reflex webview，外围状态流/字幕/工具箱用纯
  Qt 控件。
milestone: null
priority: P1
status: completed
status_note: PiP 接通 8088 视觉流 + 字幕/时间线左下列布局定稿,核心范围闭环
title: Moshi Shell UI
updated: '2026-07-15'
---

# Moshi Shell UI

> Use `moss features set-status moshi-shell-ui <status> -m "note"` to update state.

## Motivation

`apps/ui/moshi` 是 show_moshi 演示模式的**导演 App**，双重身份：

1. **Matrix Channel（导演逻辑）**：扫描 `assets/moshi_courses/` 下的课程剧本，通过
   context_messages 三层叠加（课程列表 → 课程概况 → 当前章节）被动推送给 Ghost，
   Ghost 用 `load_course / next_chapter / jump_chapter` 三个命令逐章推进表演。
2. **桌面壳窗口（本 workstream 的主体）**：演示场景需要一块"演出屏幕"。
   之前直接开浏览器访问 Reflex 前端，问题是：没有品牌感、没有 Ghost 状态可视化
   （观众看不到 Ghost 在"想"什么、"听"到什么）、没有字幕、启动期白屏难看。
   于是做一个原生壳窗口把这些都包起来。

目标读者场景：演示现场一台屏幕全屏跑这个窗口，观众能看到——中央的 Reflex 演出内容、
左下角 Ghost 的意识流转写、右上角视觉感知画面、底部字幕。操作员能从右下角 Dock
唤出工具箱导入素材、启动周边 app。

## Key Decisions

### 1. 内容流式渲染 = Reflex，moshi 只嵌 WebView（核心架构分工）

**最重要的决策**：动态内容的流式渲染（图片墙、视频、布局切换等演出内容）**不在
moshi/Qt 里做**，由独立的 Reflex app（`apps/ui/reflex`，Python 全栈 web 框架，
自带 WebSocket 状态同步）负责。moshi 用 `QWebEngineView` 内嵌 Reflex 的 URL
（默认 `http://localhost:3000`），配 1s 间隔的 HEAD 健康检查轮询——Reflex 服务
就绪前显示原生 loading 页（一词三义轮播字标 + 呼吸副标，无进度条，对称构型：
每帧都是「字标 + 同一位置的呼吸副标」——`MOSHI` / 正在启动 ↔ `魔师` / 会魔法的老师
↔ `もしもし` / moshi moshi · 喂，听得见吗？三态渐隐轮播 1.5s 一换，节拍谐波对齐：
副标呼吸 1.5s 一循环兼作节拍器，每次呼吸驱动一次换帧，字标淡出/淡入各占
半个呼吸——字标与副标最暗点重合、换字在最暗点发生，两条动画永远同拍
（2026-07-13 用户反馈频率对不齐后改）。
末帧的"接通前问候"呼应等待连接——品牌叙事即加载动效，
2026-07-13 用户提议、文案经三方案对比定稿"极简对仗"）。
切换做了**轮播节拍兜底**：健康检查通过只做 webview 后台预热，真正切入舞台由
loading 的 round_completed 信号（每完整播完一轮发射）触发——就绪早也等本轮播完，
未就绪则继续轮转，保证观众至少看完一轮完整品牌叙事。

理由：
- 内容流式/布局能力 web 生态碾压 Qt；Reflex 已有 show_moshi 的布局实现；
- Qt 壳只负责"壳"：窗框、状态可视化、字幕、工具箱——职责清晰，两边独立演进；
- 健康检查 + loading 兜底解决了 Reflex 冷启动慢（编译前端）导致的白屏/连接失败。

### 2. 外围 UI 纯 PySide6 原生控件（web-shell 方案已否决）

曾提出 web-shell/QWebChannel 方案（外围状态 UI 也用 web 渲染，追求 identity 视觉），
**已否决**（2026-07-12 用户定调）：**主打功能性，动效炫酷不重要，"稍微好看就行"**。
席位/Feed 机制与渲染层解耦，web-shell 保留为将来的升级路径，不删设计。

### 3. 视觉风格：Apple 式极简（macOS / tvOS 隐喻）

用户嫌卡片仪表盘风"土"，最终定调 Apple 式：
- **无框优先**：层次靠间距、字号、透明度，不靠边框和盒子。"设计不要被框束缚"
  是用户反复强调的审美准则；
- **状态极小化**：核心比喻是"macOS 菜单栏时间"——状态指示器极小、无框、常在；
- **配色**：中性近黑底（`#0a0a0e`）+ 白字灰阶 + Apple 系统色点缀
  （蓝=Logos、青=Voice、橙=Vision）；body 字体不指定 family，
  继承系统 SF/PingFang。
- 所有 token 集中在 `src/theme.py`。

### 4. 布局构型（v2.2 现行）与各区块内容

```
┌──────────────────────────────────────────────────┐
│ ●●● MOSHI                               session  │ ← StatusBar 38px
├──────────────────────────────────────────────────┤
│                                          ┌────┐  │
│                                          │PiP │  │ ← 视觉流悬浮小窗
│              Stage（Reflex webview 边到边） └────┘  │
│ ● Logos 正在解析剧本…（渐隐时间线，贴底向上）  ┌──┐    │
│ ● Voice 你好，你是谁？                     │🧰│    │ ← MiniDock
│           ╌╌ 字幕（tvOS 风）╌╌            └──┘    │
└──────────────────────────────────────────────────┘
```

| 区块 | 模块 | 展示内容 |
|---|---|---|
| **StatusBar**（38px 顶栏） | `regions.StatusBar` | 红黄绿窗控点、MOSHI 字标、session 诊断；兼作无框窗口拖拽区。（曾放 TEXT 席位极小指示器"点+名"，2026-07-13 用户定调没必要、整体去掉——时间线行首的点+名已足够标识来源） |
| **Stage**（中央边到边） | `window.StageContainer` | loading/webview 栈；Reflex 演出内容 |
| **FlowTimeline**（舞台左下浮层） | `regions.FlowTimeline` | TEXT 流**正文**：各席位输出按时间交织的合并时间线，行首 accent 点+名，无背景框、自动换行、最多 6 行、最新行贴底向上生长、老行渐隐至 0.25、鼠标穿透（控制台日志隐喻）。（源自 AETHER CORE 参考图定调："流内容要在 Reflex 上层半透明展示"；v1 顶栏 ticker、v2.1 左上浮层已废弃——左上压舞台标题区且顶部拥挤，2026-07-13 移左下） |
| **PiPCard**（右上悬浮） | `cards.PiPCard` | 视觉流画中画小窗（200px 16:9），直嵌 vision_debug_server（8088）MJPEG 流，identity app 同款接法：自带 `/present` 就绪探测（2s 轮询），在线亮起嵌 `/stream`、离线回暗态"待接入"，不依赖 matrix |
| **SubtitleOverlay**（左下贴底） | `regions.SubtitleOverlay` | Ghost logos 流字幕（tvOS 无框半透块），已接通 `matrix.session.get_logos()`。原底部居中 0.62 宽，2026-07-15 用户反馈横向太宽，收窄至与时间线同列同宽（0.32 宽/最大 460）并移到左下角；输入条不动、保持底部居中 |
| **MiniDock**（右下） | `regions.MiniDock` | 竖排 44×44 图标胶囊：工具箱按钮 + app 启动器（五子棋/ai-eyes，带运行状态点）。用户嫌状态栏小字入口"没注意力"，三选一选定右下 Dock |
| **ToolboxDrawer**（右缘滑出） | `toolbox.py` | 音频/图片/视频素材导入三件套（目录/host/进度表单） |

废弃方案：~~v1 意识带/感知列/底部状态线三区网格~~、~~顶栏 ticker~~、
~~identity void 色系卡片风~~。

### 5. 状态流 = 固定席位 + Topic 绑定（席位机制）

`panel_spec.StreamSlot(id, title, kind, topic, accent)`——席位表启动时定死，
会话期间**不增不减**；kind 决定落位（TEXT → FlowTimeline，
VISION → PiP），区域对席位数量零假设、等分自适应、禁止滚动。
当前 `DEFAULT_SLOTS` = 2 文本（Logos←logos 流 + Voice←SpeechTopic）+ 1 视觉
（Vision，`topic=""` 占位呈"待接入"暗态）。命名沿革：初版 Mind Flow/Hearing
带编号占位（用户明确嫌"大脑流"难听），2026-07-13 实装真实绑定后用户嫌
Mind Flow/Hearing 本身不行，改为英文功能名 **Logos / Voice**，并裁掉未绑定的
占位席（新流出现再加席）。席位表保持硬编码（`panel_spec.DEFAULT_SLOTS`），
配置化到 panel.yaml 已否决——没必要（2026-07-15 用户拍板）。

### 6. Qt 与 Matrix 共享单一事件循环（qasync）

`qasync.run` 让 Qt 事件循环和 MOSS Matrix 的 asyncio 跑在同一主线程，
`app.aboutToQuit → matrix.close` 联动退出。channel 逻辑、logos 消费、
UI 全在一个进程一个循环里。

### 7. 工具箱导入直连 storage，不走 Matrix

`toolbox.py` 复用 `tools/*_importer` 的导入逻辑（同 storage 类 + file_name 去重），
但在 moshi 进程内后台线程 `asyncio.run` 执行、Qt signal 回主线程，
**直接 `storage.put()` 绕过 matrix ResourceRegistry**——所以工具箱不依赖
matrix 存活。moshi `pyproject.toml` 为此引入根项目 editable 依赖
（`moss-in-reachy-mini = { path="../../../..", editable=true }`，
用户 2026-07-13 拍板允许）以使用 `framework.resources.*`。

### 8. 交互组件：语音对话上屏 + 文本输入条（2026-07-13 落地）

席位机制的**首个真实 Topic 绑定**，两条链路：

- **语音上屏**：`_stream_speech` 经 `matrix.session.topics.subscribe_model(SpeechTopic)`
  流式订阅（listener 发 role="human" 的完整句段），喂 `voice` 席位
  （时间线，带 speaker_name 前缀）。**SpeechTopic 的 ghost role 忽略**
  ——Ghost 输出已由 logos 流承载（字幕 + `logos` 席位），避免双显。
  qasync 单事件循环，async 任务直接调 Qt 方法，无需跨线程封送。
- **文本输入**：`src/input_bar.py` InputBar 悬浮胶囊（字幕条上方，默认隐藏），
  Cmd+K（ApplicationShortcut）或 MiniDock ⌨ 按钮唤出，回车 →
  `matrix.session.add_input_signal(text, priority=WARNING)`（chatroom 同款注入路径，
  **不依赖 listener/audio_capture 是否在跑**）+ 本地回显 voice 席位，Esc 收起。
  用途：测试、不便说话的场合打字对话。
  已知限制：webview 抢焦点时 Cmd+K 可能被吞，Dock ⌨ 按钮兜底。

否决项：独立聊天面板（气泡对话历史）——偏离 Apple 极简/舞台定位，
对话显示统一走席位机制。

## Implementation Notes

- **独立预览**（不起 matrix）：app 目录下 `uv run python -m src.window`，
  自带 mock feeder 演示活跃态；`--toolbox` 自动展开抽屉；
  离屏截图 `QT_QPA_PLATFORM=offscreen uv run python -m src.window --grab out.png`。
- **真机启动的坑（pre-existing）**：`moss apps test ui/moshi` 在 default mode 崩于
  `KeyError: ResourceRegistry no binding`。根因链：default mode 的 providers.py →
  `audio.mixer` → `import reachy_mini`，moshi 精简 venv 没装该 extra →
  整个 providers 模块加载失败 → 连 InMemoryResourceRegistryProvider 都没注册。
  **解法：`moss --mode experiment apps test ui/moshi`**（experiment mode 不
  import 硬件栈）。default mode 仅实机可用。
- 文本 append 50ms 合并节流（`_TL_FLUSH_MS`）；FlowTimeline 行保尾部 280 字符、
  自动换行（原 96 字符单行 ElideLeft 刷得太快，2026-07-13 用户反馈后改）；
  时间线浮层从 y=48 起（让开状态栏下缘）；视觉帧计划 10–15fps 上限（未实现）。
- FlowTimeline 字号面向观众距离：正文 17px、席位名 13px（原 12px/10px 观众
  看着痛苦，2026-07-14 用户反馈后调大）；宽度沿革 560 → 680（给大字留换行空间）
  → 0.32 宽/最大 460（2026-07-15 用户反馈太宽收窄），现场屏更大/更远字号可再往 20px 走。
- 左下列布局动态让位：时间线底缘只给**实际可见**的字幕让位
  （`StageContainer._layout_overlays` + eventFilter 监听字幕 Show/Hide）——
  字幕关闭时时间线直接贴到左下角，不再空悬（2026-07-15 用户反馈
  "字幕偏上"后改，根因是底缘无条件预留了隐藏浮层的纵区）。
  输入条底部居中、与左下列完全独立互不让位（2026-07-15 用户定调）。
- `main.py` 数据面现状：logos → 字幕条 + logos 席位；SpeechTopic(human) → voice 席位；
  Vision PiP 自带 8088 探测直嵌 MJPEG（不走 main.py 数据面）。

## 未来工作（按节奏排序）

1. **新流加席**：出现新数据流（如第二路文本/视觉）时在席位表加席
   （硬编码 `DEFAULT_SLOTS` 即可，配置化已否决）。
2. **PiP 打磨**：MJPEG 直嵌已接通（8088，identity 同款）；
   LIVE/待接入区分度、帧率上限等待实机观感再调。
3. 字幕打磨：已收窄+移左下（2026-07-15）；垂直居中 + 高度自适应待做。
4. **app 启停控制**：AppRail 铭文已呈现运行中 app（`_poll_apps` ×
   `get_alive_cells`，2026-07-14）；点击启停（`<apps:start/stop>`）未接，
   是否要做待定（无点击原则倾向不做）。
5. （远期）web-shell 升级路径：若功能稳定后要追视觉，把外围渲染层换成
   QWebChannel + web，席位/Feed 机制不动。