---
created: 2026-07-16
depends:
- outline-five-state-course
description: 五态状态机对人不可见——Qt 壳加一枚去 chrome 状态铭文（中文态名 + 当前课程）， 显示名住 main.py 五态定义处，通路走状态
  bootstrap 生命周期钩子，零轮询零框架改动。
milestone: null
priority: P2
status: completed
status_note: 07-16 实机验收通过：默认态隐藏/进态现身、右下列与分割线观感均符预期。全链路 20/20 + moshi 全量 90 过
title: moshi 状态铭文 —— 五态与 UI 结合
updated: '2026-07-16'
---

# moshi 状态铭文 —— 五态与 UI 结合

> Use `moss features set-status moshi-state-ui-glyph <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

五态状态机（`outline-five-state-course`）落地后，状态对 AI 可见（框架 `<states>`
块 + 激活态纪律常驻注入），但对**人完全不可见**——Qt 壳（字幕/时间线/AppRail）
不知道 AI 处于哪个态。后果：气闸后 AI 静默等口令时，人分不清"它在等我发话"
还是"它卡了"；备课态回复风格突变也没有视觉锚。

给当前状态一枚安静的人面观测点，让人机两侧对状态的认知同源。

## Design Index

- 设计讨论定稿于对话（2026-07-16），结论全量记入本文 Key Decisions。
- 五态模型与状态机制权威：`outline-five-state-course` feature 的
  design/FIVE_STATE_DESIGN.md 与 design/SWITCH_STATE_AND_WRITE.md。

## Key Decisions

- **UI 只做观测不做操作**：状态铭文纯展示（无框无盒、鼠标穿透、不可点），
  状态切换只走显式口令。与 no-click 原则、去 chrome 拍板、
  "显式口令驱动转移"决策三线合流——观测点与操作面分离。
  **拒绝**：UI 上做状态切换按钮/点击入口。
- **人面显示名住五态定义处（方案 A，定义即注册）**：main.py 五态定义旁补
  中文显示名映射（默认/创作/AI 讲/跟随讲/自由对话——authoring 人面名
  从设计固有的"备课"改叫"创作"，2026-07-16 实现时人拍板）。英文名
  （switch_state 调用）、AI 描述（`<states>` 块纪律摘要）、中文名（人面铭文）
  三样一屏可见、一次改齐。AI 面与人面是两个受众两份文案，
  不让 AI 描述（"硬地面态"类设计黑话）兼职给人看。
  **拒绝**：UI 侧硬编码映射——定义与显示名分居两文件，将来状态课程级
  覆盖/扩展（上游 open question）成真必漏。
  **拒绝**：状态 md 加 frontmatter——状态 md 是运行时注入提示词全文
  （项目记忆踩坑），加 frontmatter 得在注入前剥离，为一个显示名引入解析步骤，
  与"frontmatter 能退则退"收口精神相抵。
  **拒绝**：中文名直接当状态名——"状态名与调用全英文"已拍板，
  英文名在代码/测试/五个状态 md 里到处被引用。
- **通路走状态 bootstrap 生命周期钩子，不动框架、零轮询**：两个既成事实使
  通路问题消失——① Qt 壳与 channel 同进程同 qasync 事件循环（window 直接
  传进 channel builder，browse 子 channel 已在遥控它）；② 每个态本身是
  PyChannelBuilder，框架 switch_state 切态时调新态 on_startup()——状态入场
  自己会响铃。helper 循环给五态各挂一个 bootstrap 钩子，入场时把
  (name, 中文名) 推给 window。免费红利：default 启动自动切入照常触发钩子
  （UI 初始铭文免特判）；同名切换框架 no-op（钩子天然幂等）。
  **拒绝**：框架加 on_state_change 回调——显示名是 moshi 的 UI 关注点，
  等第二个 app 需要人面状态名再抬进框架。
  **拒绝**：搭 _poll_apps 轮询便车——4 秒延迟钝化切态反馈，且本有免费钩子。
- **默认态铭文整枚隐藏（出现即有信息量）**：右下角常驻"默认 ●"对不知内情的人
  是噪音（2026-07-16 真窗口验收人反馈"很不直观"）。default 不设人面名，
  态名与内容双空时铭文连点带字整枚隐藏（分割线随之退场），进课堂状态才现身——
  铭文一出现就必然携带信息。默认态挂着内容时只显内容标题不显态名。
  人面文案回避"课程"字样：挂载物不一定是课程，可能是内容分享，
  UI 侧统一叫"内容"（接口参数 content_title）。
  **拒绝**：给默认态换个更直白的名字——再直白的常驻铭文仍是无信息量的 chrome。
- **【当前课程】搭同一铭文位**：铭文形如"创作 · 桃花源记 ●"，与 AI 侧
  Layer 0【当前课程】观测行（上游 feature 问题 ① 拍板方案）人机同源——
  本 feature 是那个方案的 UI 半边。
- **氛围映射与气闸反馈明确后置，不进本 feature**：
  状态→舞台氛围（narrating 字幕突出等）有品味风险，且须守住
  "UI 氛围可跟状态走、layout 不得机制化绑状态"——上游已拍板行为指导只有
  状态 md 与课程文本两个来源，UI 机制自动切 layout = 第三个声音后门回魂。
  气闸瞬时反馈（AI 被打断立即闭嘴的视觉确认）是 20 秒尺度，状态铭文
  捕捉不到，应从 TTS/播报中断事件推导而非状态机取——两个时间尺度
  两个信号源，另立 feature 再议。

## Implementation Notes

已实现（2026-07-16，与设计同日）：

- `main.py`：模块级 `STATE_GLYPHS` 映射（default 不设人面名，铭文侧走隐藏
  语义）；`_refresh_glyph` + `_glyph_hook` helper 循环给五态各挂一个
  `@state.startup` 钩子（框架的钩子注册是 append 语义，不撞 authoring 已有的
  pin 钩子）；load_course/unload_course 内 `_refresh_glyph()` 覆盖剧情轴
  （全部 course 重绑点仅此两处，grep 核实）。
- `src/regions.py`：`StateGlyph`（AppRail 同款行式：文字在左、GOOD 点在右，
  mono 11，鼠标穿透；态名与内容双空整枚 hide、默认态挂内容只显标题、
  课堂态形如"态名 · 标题 ●"；`changed` 信号驱动重定位）+
  `RailDivider`（顶缘 1px 淡线 + 右对齐「apps」小字短标——线是边界，
  字是下段的名字；随铭文显隐）。
- `src/window.py`：`MoshiWindow.set_state_glyph()` 单方法接触面（FakeWindow
  只需仿这一个方法）；`_position_rail` 重排为右下列自下而上：功能钮 →
  app 名录 → 分割线 → 状态铭文；分割线只在铭文在场时出现（避免名录上方孤线），
  宽度取上下两段 max 对齐。
- 位置改版：初版左上角，人反馈"呆"，改到右下角与 AppRail 同列
  （2026-07-16 实现中人拍板）。
- `tests/test_state_machine.py`：FakeWindow 增 `set_state_glyph` 记录 +
  4 个真链路用例（启动 default 双空隐藏、切态跟随、load/unload 刷内容半边、
  挂课切态两轴合成），CTML 驱动框架真 switch_state。20/20 过；
  moshi 全量 90 过（此前 test_course_write 的 2 个失败已随并行的
  editor channel 迁移收口修复）。
- Qt 侧做了 offscreen 冒烟（构造/set_state/changed 信号/富文本渲染），
  真窗口实机验收通过（2026-07-16）：右下列间距、分割线观感、
  默认态隐藏/进态现身均符合预期。