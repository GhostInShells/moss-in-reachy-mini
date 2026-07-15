---
created: 2026-07-13
depends: []
description: 心核 + 轨道 + 毛玻璃窗的主布局：多实例内容窗（内容即实例）、 主窗与心核同心、辅点槽位散布、单窗关闭（RemoveEvent 全链路）。
milestone: null
priority: P1
status: completed
status_note: 主体范围全部落地:多实例内容模型、focus 语义、辅点槽位、web 座位模式、panel 范式接入(agenda/email)、calendar
  淘汰。遗留:稳定实例 id(索引 key remount + MRU 栈搁置)、orb_mood 待 Topic 原生驱动;焦点模型演进移交 home-layout-stagecraft
title: Reflex Home Layout
updated: '2026-07-15'
---

# Reflex Home Layout

> Use `moss features set-status reflex-home-layout <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

HomeLayout 是 AI 驱动 UI 的主舞台（心核 orb + 轨道图标 + 毛玻璃内容窗）。
初版每类内容只有一份全局字段（`text_md` / `web_url` 单值），pane 是字段的固定视图，
无法多开；焦点模式下辅点窗挤在右侧死列，主窗中心偏离心核；玻璃窗入场动画残留
`filter: blur(0)` 导致四角露灰。本 feature 把内容模型升级为多实例，并重构布局几何。

## Key Decisions

- **内容即实例，不引入 PaneInstance**：State 每类内容一个列表
  （`texts` / `images` / `videos` / `web_urls`），每个列表元素就是一个窗口。
  AI 命令面由 `event_generator.build()` 按注解自动生成，列表化后天然获得多实例能力
  （`stream_texts` 追加即开新窗）。否决过独立的 PaneInstance 注册表——会绕开命令生成器，
  需要手写一整套增删改命令。
- **focus 语义 `"kind:index"`**：`"text:2"` 指向 `texts[2]`；裸 id（`"text"` / 自定义
  `"calendar"`）= 空窗/shell pane。`_on_content_event(field)` hook 承担两个职责：
  无焦点时新内容冒头（focus = 最新实例）、remove/pop/clear 后焦点索引悬空时钳位或清空。
- **RemoveEvent(field, index) 全链路**：events.py → moss_in_reflex `_apply_event_to_state`
  → event_generator 生成 `remove_*` 命令 + UI ✕ 按钮，AI 与用户走同一条 QUEUE 路径。
- **辅点窗「槽位 + 种子抖动」**：6 个固定槽位（右上/左上/右下/左下/右中/左中）保证不重叠，
  `data-pane` 字符串 FNV-1a hash 做 ±24px 固定偏移 + 各自相位 sin 漂浮 ±6px——
  随机感来自 jitter，同一实例位置稳定（空间记忆）。否决纯物理/力导向布局：不可预测、抖。
- **主窗居中 = 心核同心**：`.home-focus-area` inset:0 + flex 居中，删掉右侧 aux 死列；
  辅点卡在绝对定位层由 JS 每帧摆位（与 orbit chip 同模式）。
- **PIL Image 体系不动**：`images: list[Image.Image]` 是 Reflex 特性依赖，外部 locator
  转换已有，不折腾。
- **docstring 即 prompt，命令示例必须写全路径 CTML**（2026-07-13 实机 bad case 后改）：
  HomeLayout 的类 docstring 被 `event_generator.build()` 经 `inspect.getdoc` 当作
  channel state description 原样注入模型上下文。曾用 Python 调用风格的裸名示例
  （`set_orb_mood("speaking")`），实机 Ghost 照抄成 `<set_orb_mood/>`（空 channel），
  而 CTML 解释器按 channel 精确匹配无回退（MOSShell `ctml/elements.py` `_find_command`），
  报 `INTERPRET_ERROR: command not found` 且不提示正确名字 → 模型反复重试同一错误。
  现在 docstring 示例统一为 `<apps.ui_reflex:cmd .../>` 完整路径，且只给正确用法、
  不写错误示例。
- **最新即主窗（2026-07-14）**：`_on_content_event` 增加 event 参数，AppendEvent 到达时
  焦点无条件切到最新实例（此前只在无焦点时冒头）。实机 bad case：B 站聚焦中打开百度，
  百度进了辅点、主窗还是 B 站，与「AI 正在展示的内容 = 注意力中心」直觉相反。
  stream_texts 先发 `AppendEvent(data="")` 开窗即抢焦点，后续 Stream chunk 不再抢
  ——用户中途手动切走不会被流式内容拉回。
- **辅点 web 窗显示缩放预览（2026-07-14）**：辅点网页卡从「图标 + URL 文本」改为
  live iframe 缩略图：900px 设计宽、scale(0.2978) 缩到卡片内容宽 268px、
  `pointer-events: none`（点击落在卡片上触发聚焦而非页面交互），URL 一行放预览下方。
- **视频自动播放 + 循环 + 辅点视频实预览（2026-07-14，2026-07-15 补循环）**：
  焦点视频窗 `playing=True loop=True` 有声循环自动播放；辅点视频卡从
  「图标 + 提示文字」改为静音循环自动播放的实预览
  （`pointer-events: none`，点击聚焦，与辅点 web 预览同思路）。配套 MOSHI 壳
  webview 显式关掉 Chromium 的 `PlaybackRequiresUserGesture`——AI 驱动的窗口
  没有"用户手势"，不关则有声 autoplay 被内核拦截。
- **web 拒嵌 = 异步后置探测 + blocked:// 标记（2026-07-14）**：很多站点用
  X-Frame-Options / CSP frame-ancestors 拒绝 iframe 内嵌，表现为白屏/灰屏。
  方案：`append_web_urls` 后窗口立即打开（loading 蒙层下），`_on_content_event`
  spawn 异步探测（`layouts/home/webembed.py`，GET 跟随跳转后只信显式拒嵌头，
  网络错误一律放行）；确认拒嵌后经 `ReplaceEvent(field, old, new)`（值寻址替换，
  探测完成时列表可能已增删，按值定位免疫索引漂移——这是不用 UpdateEvent(index)
  的原因）把元素改写为 `blocked://原URL`，前端渲染拒嵌降级卡（字形 + URL +
  浏览器打开链接），AI 经快照可见前缀、LAYOUT.md 说明其语义。
  否决过：① 命令侧前置探测——用户要等 3.5s 才见窗口，且需改 event_generator；
  ② getattr 字符串拼名的隐式 validator 钩子（`_validate_append_{name}`）——
  用户否决（"好脏"），协议必须显式。实现足迹收敛在 `viewkit/layouts/home/` 包内，
  共享层只加了通用的 ReplaceEvent（与 RemoveEvent 同级的事件词汇）。
- **orb_mood 对 AI 完全不可见（OrbMoodMixin，2026-07-13）**：心核状态不再由 AI 切换
  （后续接 Topic 原生驱动）。实现用 Reflex mixin：`OrbMoodMixin(rx.State, mixin=True)`
  持有 `orb_mood`，mixin 字段不进子类 `__annotations__`，而 `build()` 命令生成、
  `LayoutSnapshot` 快照采集、`_apply_event_to_state` 事件应用全部按 annotations 扫描
  ——命令面和状态快照两条暴露路径同时切断，通用逻辑零改动，前端渲染
  （`cls.orb_mood`）不受影响。否决过：改 `event_generator.build()` 加排除机制
  （不想动通用逻辑）。注意副作用：事件队列的 `SetEvent(field="orb_mood")` 也会被
  `_apply_event_to_state` 忽略，Topic 驱动落地时需走 mixin 自己的 handler /
  Reflex 状态更新，别走 AI 命令队列。
- **日历/计时器/常驻时钟全客户端渲染（2026-07-14）**：三者挂进 orb.js（VER 7）
  的 `drawFrame` 尾部幂等 tick（tickClock / tickCalendar / tickTimer），免费继承
  QtWebEngine 隐藏页 watchdog 自愈。页面连续跑数天，"今天"不能冻结：日历按
  `dataset.day` 键跨天/跨月自动重建网格。计时器用 **deadline 制**
  （`Date.now()+秒*1000` 存 `window.__mossHomeTimer`）而非逐秒递减——免疫隐藏页
  setInterval 节流，焦点切走重开续显剩余。timer 字段 = 标量 `timer: str`，格式
  `"秒[:标签]"`，经 `#home-orb-data` 的 `data-timer` 桥给 JS（沿用避免 websocket
  洪泛的既有约束）；set 非空即弹窗（`_on_content_event` timer 分支），clear 不动焦点。
  否决过复用 courtroom 的 `countdown_timer.py`（专用元素 id、递减制），只借鉴数据桥模式。
- **folder 条目对 AI 不可见（FolderViewMixin + layout_poller，2026-07-14）**：
  AI 面只有路径列表 `folders: list[str]`（append 即开实时目录窗）；条目与 diff 状态在
  `FolderViewMixin.folder_views: dict[str, FolderView]`——OrbMoodMixin 同款隐身模式。
  轮询走新的通用协议 hook：`moss_in_reflex.py` 的 `layout_poller` background event
  （2.5s）调用 layout 的 `_on_poll()`，不塞进 moss_listener（会破坏 QUEUE
  get/task_done 配平）。**diff 衰减在服务端**（`viewkit/helpers/folder_scan.py` 纯函数）：
  本轮标 added/modified，下轮无变化归 normal；removed 幽灵条目活一轮；客户端只做
  一次性 CSS 动画，不承担状态机。AI append 后 `_sync_folder_views()` 同步首扫，
  不等 poller 周期。
- **轨道 ring 分类（2026-07-14）**：内环(0) = 流式内容（text/image/video），
  外环(1) = 窗口/工具（web/folder/calendar/timer）。calendar/timer 无内容列表、
  不进 `PANE_CONTENT_FIELDS`：永不产生辅点，shrink 即收回轨道。
- **FolderView 不能整体作 Reflex var**：`ObjectVar` 自带 `.entries()` 方法，
  `cls.focus_folder_view.entries` 属性访问返回 bound method 而非字段（编译期
  TypeError）。拆成 `focus_folder_path` / `focus_folder_missing` /
  `focus_folder_entries` 三个 var 绕开——给 BaseModel var 起字段名时避开
  ObjectVar 方法名（keys/values/entries/merge）。
- **timer 辅点续显 + 末位晋升（2026-07-14）**：timer 是持续状态，焦点被抢时降级为
  辅点卡续显（此前直接蒸发）。数据来源层特判（标量无列表：`_aux_panes` 循环外补
  `index=-1` 哨兵项，关闭走 ClearEvent 而非 RemoveEvent），推导成 AuxItem 后与
  列表辅点完全同构（渲染/摆位/聚焦同一条路）。倒计时显示元素从 id 改
  `data-timer-display` 属性寻址，orb.js（VER 9）tickTimer 全量刷——焦点窗与辅点卡
  互斥渲染但 data 属性天然免疫共存。连带修焦点塌方：主窗被关且同类清空时不再直接
  回全景，而是**晋升 `aux_panes` 末位**当新主窗（实机 bad case：倒计时降辅点后
  关掉主窗网页，倒计时跟着蒸发），无辅点才回全景。否决过晋升规则给 timer 开小灶
  （辅点同构，统一末位即可）；严格 MRU 焦点历史栈被搁置——需处理 RemoveEvent
  索引漂移，等稳定实例 id 动内容模型时一并考虑。
- **web iframe 座位模式：切焦点永不重载（2026-07-14）**：iframe 重载只有两个
  浏览器级触发点——卸载与换父（React 视角即 remount / reparent）。旧实现焦点窗与
  辅点卡各渲染一份 iframe，焦点⇄辅点切换必然 remount 重载。方案：**iframe 全部
  住进常驻层** `#home-web-layer`（`web_layer(cls)`，无条件挂载），焦点窗/辅点卡
  只渲染空座位 `[data-web-seat=<index>][data-seat-mode=focus|aux]`；orb.js（VER 8）
  `layoutWebFrames` 每帧把容器 translate/resize 到座位几何（带低通滑移），找不到
  座位（全景/拒嵌）则 `visibility: hidden`——**永不卸载**。数据源
  `web_slots`（`WebSlot(index, url)` 推导 var）：`src` 恒为剥掉 `blocked://` 前缀的
  真实 URL，ReplaceEvent 打拒嵌标记时 src 不变、不重载；拒嵌只切换座位侧渲染
  （卡片替代座位 → 座位消失 → iframe 隐藏）。否决过「加载蒙层计时掩盖重载」
  （太 trick）。已知接受的边：`rx.foreach` 按索引作 React key，关掉靠前的 web 窗
  会让后面的 iframe 索引漂移而 remount（稳定实例 id 需要动内容模型，暂缓）。

- **图片窗自适应 + 尺寸夹取（2026-07-14）**：实机 bad case——固定 1080×640 玻璃窗
  框住小图（大框小画），辅点缩略图又过小。图片焦点窗改「窗随图走」：
  `.focus-slot[data-focus-kind=image]` fit-content（`focus_area` 给槽位挂
  `data-focus-kind` 属性），图片 `min-width: 460px`（高于辅点卡宽一档，
  360 实测仍偏小）、
  `max-width/height` 取原图与全尺寸焦点窗的中间档（58vw/50vh 封顶 760/480）；
  不用 object-fit——img 盒即画面,min/max 冲突时浏览器按替换元素规则保比例，
  阴影/圆角不含 letterbox 空边。辅点卡整体放大 300→360、图片缩略图 160→220。
  连带 orb.js（VER 10）layoutAux 改为优先量实际 `.focus-slot` rect
  （公式仅 fallback）——辅点槽位贴着实际窗缘而非假想大矩形，其余 pane 行为不变。
  2026-07-15 续调：web 焦点窗收一档（920px/72vw × 560px/60vh，满幅对网页过大）；
  timer 焦点窗改 fit-content（min 420×220）+ 数字字号 clamp 上限 128→96
  ——`data-focus-kind` 通道成为各 pane 尺寸分型的统一挂点。

- **辅点卡去 chrome（2026-07-14）**：辅点卡删掉整个头部——类型图标、标签、
  ✕ 关闭、展开按钮全部移除，纯内容 + 点击聚焦（用户去框化偏好的延续：
  内容即界面，不加操作装饰）。窗口关闭自此只剩 AI 命令一条路
  （`remove_*` / `clear_*`），`close_instance` handler 连同其测试删除，
  早先「RemoveEvent 全链路 + UI ✕ 按钮」决策中的用户侧按钮路径就此废止
  （事件链路本身不变，AI 仍走同一条 QUEUE）。

## Implementation Notes

- **玻璃窗四角灰底**：入场动画 keyframes 里的 `filter: blur(0)` 残留会强制合成层，
  破坏 backdrop-filter 的圆角裁剪。修法：keyframes 只留 opacity + transform，
  `.glass-win` 加 `isolation: isolate` 兜底。
- **react-helmet + QtWebEngine 隐藏页 = 脚本注入死亡**（本 feature 最大的坑）：
  `rx.script` 经 react-helmet 注入 `<head>`，而 react-helmet 默认 `defer=true`，
  head 变更在 **requestAnimationFrame 回调**里提交（Helmet.js:358）。MOSHI 壳在
  QStackedWidget 里后台预热 webview 时页面 `document.hidden=true`，QtWebEngine 挂起
  rAF → 心核脚本永远进不了 head → 球不见、图标堆左上角（CSS 正常，因为 CSS 走
  `rx.html` 在 body）。概率性 = 取决于 hydration 完成时页面是否还被遮挡。
  复现方法：Playwright `add_init_script` 把 rAF 替换为空函数。
  修法三层：① `_HelmetSync`（`defer=False` 的 Helmet 组件）替代 `rx.script`，同步提交；
  ② 脚本内 watchdog 不看 `document.hidden`，停摆时直接驱动 `drawFrame`（timer 在
  隐藏页照跑），并监听 visibilitychange/pageshow/focus 踢一脚；③ MOSHI 侧切入舞台后
  `eval_js("window.__mossHomeOrbKick && window.__mossHomeOrbKick()")` 兜底。
- **JS 版本化单例**：`window.__mossHomeOrbVer` 守卫 + 每帧重查 DOM，hot-reload /
  layout 切换不用刷新页面；改 JS 必须递增 VER。
- **焦点窗弹出起点**：layoutOrbit 每帧记录 chip 屏幕坐标（CHIP_POS），实例焦点
  `"kind:index"` 回退到类型图标位置：`CHIP_POS[pane] || CHIP_POS[pane.split(':')[0]]`。
- 离线单测在 `tests/test_home_layout.py`：组件编译、handler 齐全性、hook 纯逻辑
  （鸭子类型 FakeState 借用 HomeLayout 方法体，不依赖 Reflex 运行时）、映射表一致性、
  orb_mood 对 AI 隐身的回归守护（`test_orb_mood_hidden_from_ai`：不在 annotations、
  不生成命令、仍在 `state_cls.vars`）。
- 调试时别用本地 dev server 长期占 3000/8000——用户栈里的 reflex 会退到 3001，
  MOSHI 固定连 3000，看到的是错误实例。

## 内容实例演进方向（2026-07-14 与用户盘点）

初版内容实例是堆砌的（用户原话），盘点后收敛出判据与方向：

- **开窗判据**：语音说不清（表达力互补）、或语音维持不住（持续状态）、或需要
  交互闭环的内容，才值得一扇窗。新 pane 提案答不上这个问题就用 stream_texts
  （markdown 文本窗本来就能覆盖表格/清单）。
- 据此盘点：text/image/video/web 站得住；timer 站得住（持续状态）；folders
  站得住且被低估；**calendar 三条都不占，判定淘汰**——由 reminder-panel-embed
  的 agenda 面板（「接下来的安排」时间线）取代，落地后从 DEFAULT_PANES 移除。
- **timer 的泛化方向 = 「持续状态卡」品类**（未立项）：任务/生成进度、正在播放
  等。品类第一定律 = 服务端只写里程碑（deadline/阶段序列），客户端推演中间态
  （timer deadline 制的直接泛化）。关键约束：**AI 自报进度靠不住**（必然冻在
  中途），真实进度必须来自 runtime 侧；AI 命令面只该有「宣告开始/结束」。
  不做 `statuses: list[str]` 式字符串通用协议——品类是设计原则的复用，
  不是数据结构的复用，每个真实需求来了加结构清晰的专用字段。
- **folders 的泛化方向 = 「AI 行动透明化」品类**（未立项）：完整透明化分三层
  ——计划层（任务清单）/动作层（工具调用实况流）/效果层（folder diff、
  git status、文件 tail）。folders 是效果层第一例，其三件套（AI 面薄 +
  `_on_poll()` + 服务端 diff 衰减纯函数）即品类模板。务实路线：效果层横向长
  （folder_scan 直系变体，零跨层）→ 动作层等命令流数据源管道立项
  （需从 runtime 侧接 CTML 命令流，独立 feature 规模）。计划层最便宜但
  最不诚实（AI 自报清单会烂尾），缓。
- **「App 自带面板」范式**：世界状态类内容（runtime 写、AI 只管开关）优先让
  数据 owner 的 app 自己出只读页面，经 PaneSpec 具名 shell pane 以 iframe
  上台；reflex 不跨 app 认 schema。第一例 reminder-panel-embed。HomeLayout
  长期演化方向 = 纯窗口管理器。

## Open Questions

- **pane 组件化（抽出 home 包）**：folder/calendar/timer 等 pane 目前全部收敛在
  `viewkit/layouts/home/` 包内（2026-07-14 与用户确认：暂不抽）。理由：单一消费者、
  新 pane 还是接口试探期、动态拼 `__annotations__` 的组合机制有额外复杂度。
  触发条件：出现第二个 layout 需要复用同一 pane 时再抽公共层。

## Related

- Depends on: (none)
- Related features: MOSHI 壳窗口（apps/ui/moshi，QWebEngineView 宿主）、
  reminder-panel-embed（agenda 面板取代 calendar，「App 自带面板」范式第一例）、
  home-layout-stagecraft（焦点模型进阶：体量分级/聚焦不熄屏/放大过渡，
  2026-07-15 立项，本 feature 的「单主窗 + N 辅点」模型由其演进）