---
created: 2026-07-14
depends:
- reflex-home-layout
description: 让 AI 操作 HomeLayout 网页窗内部的页面：QWebEngineFrame 子 frame 注入 （MOSHI 侧旁路遥控），显示层零改动，感知-行动闭环（web_read
  / web_click / web_type / web_scroll）。
milestone: null
priority: P2
status: completed
status_note: 实机完整栈闭环走通:AI 开网页窗 → web_read/web_type/web_click/web_scroll 感知-行动闭环实测通过,CTML
  子 channel 路径与 docstring 示例一致。延期项:截图/AX tree 感知留 CDP fallback 路线,需要时再启
title: Web Pane Control
updated: '2026-07-15'
---

# Web Pane Control

> Use `moss features set-status web-pane-control <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

HomeLayout 的网页窗（`append_web_urls` → 玻璃窗里的 `rx.el.iframe`）目前只能"展示"，
AI 打开百度/B 站后无法搜索、点链接、翻页。本 feature 给 AI 一条操作 iframe 内部页面的
通道，形成感知（读页面有什么）→ 行动（点/填/滚）的闭环。

用户的硬约束（讨论中反复确认）：**显示层零改动**。网页必须继续留在 Reflex 玻璃窗里，
动效、焦点逻辑、HomeLayout 的 AI 命令面全部保持原样。控制只能是"幕后遥控器"，
不能是"换一块屏幕"。

## 架构背景（还原上下文必读）

套娃结构，控制路线完全依赖这个事实：

```
MOSHI 桌面壳 (PySide6, apps/ui/moshi)
  └─ QWebEngineView，页面 = Reflex 应用 localhost:3000   ← mainFrame
       └─ rx.el.iframe (baidu/bilibili...)               ← child frame
```

- Reflex 页面里的每个 `rx.el.iframe`，**本来就是 MOSHI 手中 `QWebEnginePage` 的子 frame**。
  iframe 内容由浏览器内核直接管，Reflex 只负责摆放（位置/玻璃窗边框）。
- iframe 渲染点：`.moss_ws/apps/ui/reflex/viewkit/layouts/home.py:455`（焦点窗
  `.focus-iframe`）、`:521`（辅点缩略图 `.aux-iframe`）。窗口↔URL 的对应关系在
  HomeLayout state 的 `web_urls: list[str]`。
- MOSHI 已有主 frame 注入先例：`.moss_ws/apps/ui/moshi/src/window.py:345`
  `eval_js()` = `page().runJavaScript(code)`（心核 kick 用）。新能力 = 同一个动词
  换宾语：`child_frame.runJavaScript(code)`。

已验证的环境事实（2026-07-14 实测）：

- MOSHI 用 **PySide6，Qt 6.11.1**（不是 PyQt6；主项目 venv 里的 PyQt6 无关）。
  验证方式：在 `.moss_ws/apps/ui/moshi` 下 `uv run python` 查 `qVersion()`。
- **`QWebEngineFrame` API 存在**（Qt 6.8+ 引入：`page.mainFrame()` /
  `frame.children()` / `frame.url()` / `frame.runJavaScript()`）。

## Key Decisions

- **路线：QWebEngineFrame 子 frame 注入（浏览器特权层）**。同源策略只约束页面 JS，
  不约束浏览器本体——`frame.runJavaScript` 等价于 DevTools 控制台选中该 frame 后敲命令，
  跨域 iframe 照样进得去。否决的路线：
  - **Reflex/页面 JS 层操作 iframe**：死路。跨域 iframe 被 same-origin policy 完全隔离，
    父页 JS 连读 DOM 都不行。
  - **CDP + Playwright**（`QTWEBENGINE_REMOTE_DEBUGGING_PORT` + `connect_over_cdp`）：
    能力更全（截图/AX tree/成熟工具箱），但多常驻依赖，且 QtWebEngine 的 CDP 实现
    不完整、跨域 OOPIF 有边角坑。**保留为 QWebEngineFrame 路线失败时的 fallback**，
    同样不动 Reflex。
  - **把网页显示搬到 Qt 层（独立 webview/截屏镜像）**：用户明确否决——破坏 Reflex
    动效/布局/命令面，UI 对不齐，代码量大。
- **命令面归属 MOSHI，不进 HomeLayout**：web_click/web_type 是副作用动作，不是状态字段，
  塞不进 `event_generator.build()` 的按注解生成模型（那套是 Set/Append/Remove 状态事件）。
  且 frame 句柄只在 MOSHI 的 Qt 进程里。做法：MOSHI 按标准 App/Channel 机制注册
  `new_channel` + `@channel.build.command()`（见 `.moss_ws/apps/CLAUDE.md`），
  CTML 路径形如 `apps.ui_moshi.browse:web_read`。HomeLayout 只继续负责窗口↔URL 映射。
- **感知端是工作量大头，第一版做薄**：光有 `web_click(selector)` 没用，AI 看不见页面。
  采用 browser-use 式"编号可交互元素列表"：注 JS 抽
  `a/button/input/textarea` → `[n] TAG 文本` 列表返回，AI 按编号操作
  （`web_type n=0 t="天气"` / `web_click n=1`）。截图/AX tree 留给 CDP fallback。
- **spike 已通过（2026-07-14，本 feature 技术不确定点清零）**：offscreen
  QWebEngineView 加载含跨域 iframe（example.com / httpbin.org）的本地 HTML，
  `page.mainFrame().children()` 成功枚举两个跨域 frame，对 example.com frame
  `runJavaScript("document.title")` 取回 'Example Domain'。注意 iframe 加载有
  延迟——loadFinished 后需再等 1-2s 才能在 children() 里看到子 frame。
  另：PySide6 的 `frame.runJavaScript(code, callback)` 是两参签名（无 worldId 位参）。
- **V1 已实现（2026-07-14）**：`apps/ui/moshi/src/browse_channel.py`，
  channel 名 `browse`（用户定的名字；否决过 `web`——体现不出作用），挂为 moshi
  channel 的**子 channel**（`channel.import_channels(build_browse_channel(window))`，
  main.py）。CTML 路径实测（test_channel）：子 channel 路径 = `<父路径>.browse:cmd`，
  实机预期 `apps.ui_moshi.browse:web_read`（docstring 示例按此写，待实机确认）。
- **四命令**：`web_read(url)` 感知（title + 正文摘要 + 编号可交互元素列表）、
  `web_click(url, n)`、`web_type(url, n, text, submit=False)`、`web_scroll(url, dy)`。
  url 参数一律是 frame URL 的子串（如 "baidu"）。
- **web_read 打标记而非每次重查**：抽元素时给每个元素设 `data-moss-n="<n>"`
  属性，click/type 按 `[data-moss-n]` 选择器定位——read 与后续动作之间页面
  不刷新则编号稳定；页面跳转后标记消失，AI 需重新 web_read。
- **web_type 用 native setter + input/change 事件**（React/Vue 受控输入兼容），
  submit=True 补发 Enter 键序列 + `form.requestSubmit()`。文本经 `json.dumps`
  转义后注入 JS，防注入/引号破坏。
- **frame 漂移的容错**：页面内跳转后 `frame.url()` 会变（结果页 ≠ 初始 URL），
  `_find_frame` 匹配不到时返回**当前全部子 frame URL 列表**给 AI，让它换子串重试。

## Implementation Notes

- 代码落位：`.moss_ws/apps/ui/moshi/src/browse_channel.py`（channel + 四命令 +
  `_find_frame` + `_run_js` 桥接 + JS 模块级常量）；`main.py` 改动约 5 行
  （`main(matrix, window)` 传参 + `import_channels`）。`src/window.py` 未动，
  Reflex 全部未动。
- **Qt 回调 → asyncio 桥接**：MOSHI 是 qasync 单事件循环（Qt 与 asyncio 共享
  主线程），`_run_js` 用 `loop.create_future()` + 回调 `set_result` +
  `asyncio.wait_for`（5s 超时，页面卡死不悬挂命令），无跨线程问题。
- 测试：`apps/ui/moshi/tests/test_browse_channel.py`（10 例全绿）。Qt 对象全部
  鸭子类型 fake，离线快跑；跨域注入的真实性由 spike 覆盖，未进单测。
  坑：helper `test_channel` 直接 import 会被 pytest 当测试收集（报 fixture
  'ctml' not found），要 `import ... as run_channel`。
- **现实边界**：能被 iframe 显示的站才谈得上控制（X-Frame-Options/CSP frame-ancestors
  挡掉的本来就进不来）；无登录态；复杂 SPA 选择器易碎。定位 = 搜索、点链接、滚动、
  翻页这类轻交互，不做替用户下单级别的操作。
- **docstring 即 prompt 的教训直接继承**（见 reflex-home-layout）：命令 docstring
  示例全部写完整路径 CTML（`<apps.ui_moshi.browse:web_click .../>`），只给正确用法。
- **调试端口纪律**（继承 reflex-home-layout）：别用本地 dev server 长期占 3000/8000，
  MOSHI 固定连 3000。
- 实机验证通过（2026-07-15）：完整栈里 AI 开网页窗 → read/type/click/scroll
  闭环走通；子 channel 真实 CTML 路径即 `apps.ui_moshi.browse:*`，与 docstring
  示例一致，无需回改。
- 本 feature 源于 2026-07-14 与用户的探讨。用户最初担心"改到 MOSHI 层破坏性太大"，
  澄清后接受——关键认知是 iframe 本来就是 MOSHI 那个 QWebEnginePage 的子 frame，
  控制是纯增量旁路，显示层一行不动。

## Related

- Depends on: reflex-home-layout（网页窗的多实例模型与 iframe 渲染）
- Related: MOSHI 壳（apps/ui/moshi，QWebEngineView 宿主、eval_js 先例）