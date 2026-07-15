---
created: 2026-07-14
depends:
- moshi-shell-ui
description: 'MOSHI 壳层 MiniDock 从硬编码雏形长成 AppStore 动态发现的 app 状态铭文: 按 Mode 白名单,右下角无框文字铭文(状态点
  + 小号 mono 短名)只呈现 运行中的 app,纯展示不可点。与 HomeLayout panes 定调为正交两层。'
milestone: null
priority: P2
status: completed
status_note: 核心范围全部落地:dock_model 推导层+单测、_poll_apps 轮询(get_alive_cells 判在线)、AppRail
  无框铭文 running-only、ShellButtons 分离。延期项:dock↔panes 桥(等第二个 app 面板)、STARTING/ERROR 细粒度(已确认需框架总线暴露,现拿不到)
title: App Dock
updated: '2026-07-15'
---

# App Dock

> Use `moss features set-status app-dock <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

App 是 MOSS 的自治最小单元,但屏幕上没有它们的存在感:哪些 app 在环境里、
哪些在跑、无 UI 的纯后台 app(感知、调度类)更是完全不可见。MOSHI 壳层
已有 MiniDock 雏形(右下角竖排图标胶囊,Mac Dock 隐喻),但条目硬编码、
状态点未接 Matrix。本 feature 把它接上 AppStore 动态发现,成为 app
生命周期层的状态可视化。

## Key Decisions

- **Dock 长在 MOSHI 壳层,不进 reflex(2026-07-14 拍板)**:dock 是 OS 级
  chrome,常驻、跨 layout(切到任何 layout 时都在)。否决过的路线:
  reflex 全局 overlay(状态桥要引入 app 生命周期数据,层次变混)、
  HomeLayout 外环轨道合并(污染 AI 注意力模型,切走 layout 就没了)。
- **与 panes 的关系 = 正交两层**:dock = app 生命周期层(哪些 app 存在、
  跑没跑),panes = 注意力/内容层(舞台上开了什么窗)。两者的桥是
  「App 自带面板」范式(见 reminder-panel-embed):有面板的 app 未来可在
  dock 上标识,但 dock 纯展示后本期不连线,等第二个 app 面板出现再定。
- **app 列表走 AppStore 动态发现(2026-07-14 拍板)**:名册来自
  `matrix.list_cells()`(静态发现,含从未启动的 app),按当前 Mode 的
  `apps` 白名单过滤(fnmatch,`_` 开头 group 不匹配 `*`,规则对齐
  `AppInfo.match_fullname`),剔除 moshi 自己。dock 永远反映真实 app 体系。
- **纯展示,不做点击(2026-07-14 拍板)**:最终形态无键鼠交互,dock 的
  价值就是状态可视化;省掉 moshi→matrix→reflex 的控制链路。无 UI app
  在这层天然成立:图标 + 状态点即全部呈现。启停归 AI(CTML
  `<apps:start/>`),开面板归 AI(`set_focus`),屏幕是给用户看的。
- **状态粒度 v1 = 在线/离线两态**:`await matrix.get_alive_cells()` 给出
  在线集(Zenoh queryable 实际应答者)。注意 `alist_cells()` 不可用于
  判存活——它只触发查询、返回的仍是静态名册,拿它判定恒为「在线」
  (2026-07-14 实机踩坑修正)。`STARTING`/`ERROR` 细粒度
  状态在 host AppStore 内部、总线上对 app cell 不可见——已知限制,
  需要时再议总线暴露方案。
- **形态 = 无框文字铭文,只显示运行中的 app(2026-07-14 拍板)**:第一版
  「毛玻璃竖排胶囊 + 图标盒 + 状态点」被否决(「太丑」「没必要一定是框框」)。
  改为右下角无框铭文——状态点 + 小号 mono 短名,右对齐,新条目渐现。
  基准审美对齐 FlowTimeline「文字本身就是界面」。铭文只喂运行中的 app
  (`running` 过滤),启停即现隐,呈现「活着的器官」;离线 app 不占屏。
  遂无 icon:纯后台 app 也只是一行短名,不需要图标。
- **功能钮与状态铭文分离**:调试期便利的工具箱(`+`)/文本输入(`⌘K`)按钮
  独立成 `ShellButtons` 贴右下角落,与纯展示的 `AppRail` 气质分开;去掉了
  emoji 图标(🧰/⌨),用文字字形,默认暗、hover 才亮。

## Implementation Notes

- 推导层 `moshi/src/dock_model.py` 是纯函数(`derive_dock_items`),
  Qt 与 Matrix 都不碰,单测覆盖白名单/在线合并/排序/exclude。
- `main.py` `_poll_apps` 协程每 ~4s 轮询,qasync 单线程直接调
  `rail.set_items()`(只喂 running 条目);条目全量重建(条目少、变化
  不频繁),`items_changed` 信号触发 `StageContainer._position_rail()`
  重定位(铭文高度随条目数变,底缘锚在 ShellButtons 上方)。
- 排序:运行中在前,再按 fullname(running-only 过滤下即纯 fullname 序)。
- Qt 坑(有回归测试):layout 新增子件的 show 走延迟事件,子件可见前
  layout 按空尺寸计算,`adjustSize()` 拿旧高度导致条目溢出堆叠——
  `set_items` 里显式 `row.show()` 后再 `layout().activate()` 兜底。

## Related

- Depends on: moshi-shell-ui(MiniDock 雏形、qasync 单循环、StageContainer 浮层定位)
- Related: reminder-panel-embed(「App 自带面板」范式,dock↔panes 的未来桥)、
  reflex-home-layout(panes/注意力模型,与 dock 正交的另一层)