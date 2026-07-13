---
title: Reflex Home Layout
status: in-progress
priority: P1
created: 2026-07-13
updated: 2026-07-13
depends: []
milestone:
description: >-
  心核 + 轨道 + 毛玻璃窗的主布局：多实例内容窗（内容即实例）、
  主窗与心核同心、辅点槽位散布、单窗关闭（RemoveEvent 全链路）。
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
- **orb_mood 对 AI 完全不可见（OrbMoodMixin，2026-07-13）**：心核状态不再由 AI 切换
  （后续接 Topic 原生驱动）。实现用 Reflex mixin：`OrbMoodMixin(rx.State, mixin=True)`
  持有 `orb_mood`，mixin 字段不进子类 `__annotations__`，而 `build()` 命令生成、
  `LayoutSnapshot` 快照采集、`_apply_event_to_state` 事件应用全部按 annotations 扫描
  ——命令面和状态快照两条暴露路径同时切断，通用逻辑零改动，前端渲染
  （`cls.orb_mood`）不受影响。否决过：改 `event_generator.build()` 加排除机制
  （不想动通用逻辑）。注意副作用：事件队列的 `SetEvent(field="orb_mood")` 也会被
  `_apply_event_to_state` 忽略，Topic 驱动落地时需走 mixin 自己的 handler /
  Reflex 状态更新，别走 AI 命令队列。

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

## Related

- Depends on: (none)
- Related features: MOSHI 壳窗口（apps/ui/moshi，QWebEngineView 宿主）
