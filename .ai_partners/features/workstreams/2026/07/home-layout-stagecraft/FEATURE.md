---
created: 2026-07-15
depends:
- reflex-home-layout
description: HomeLayout 焦点模型进阶：体量分级（舞台/并列/悬浮）+ 场景纯函数推导、 聚焦不熄屏（轨道/星河持续渲染）、icon→焦点窗放大过渡、瞬时强调机制、
  壳/台渲染分界。
milestone: null
priority: P2
status: in-progress
status_note: 聚焦态实机目视通过,焦点窗/压暗透明度调平(orb VER 13);下一步体量三级制+瞬时强调
title: Home Layout Stagecraft
updated: '2026-07-15'
---

# Home Layout Stagecraft

> Use `moss features set-status home-layout-stagecraft <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

reflex-home-layout 落地了多实例内容窗与「单主窗 + N 辅点」焦点模型,实机使用后
暴露三个体验缺口(2026-07-15 与用户盘点):

1. **单主窗挤占**:后来的内容把前一个主窗挤成辅点,无法表达「两张图并排对比」
   这类并列场景;而倒计时这类小体量内容又根本不需要独占全屏。
2. **聚焦即死寂**:焦点窗出现后轨道/星河整体消失,页面失去「活着」的气质。
3. **无放大过渡**:轨道 icon 到焦点窗之间没有从小到大的视觉连续性,开窗是突兀的。

根因是焦点模型只有「唯一主窗」一个维度,不认识内容自身的体量差异。本 feature
把焦点模型升级为**体量分级 + 场景纯函数推导**,并补齐聚焦态的渲染连续性。

## Design Index

- Key design documents: `design/`
- Key discussion records: `discuss/`

## Key Decisions

- **体量三级制,场景 = 纯函数推导(2026-07-15 拍板)**:每类 pane 有内在体量等级,
  布局不是「挑模板」而是从当前实例集合推导出的确定性几何(同一组内容永远长一个样,
  保住空间记忆——与当初否决力导向布局同一理由):
  - **舞台级**:大画布内容,进场占中心(video / web / 五子棋 / AI 眼睛);
  - **并列级**:可共享舞台,2~3 个自动平铺(text / image / folder / agenda / 邮件);
  - **悬浮级**:永不进舞台,浮在旁的小卡(timer / 将来的持续状态卡)。
  推导规则一句话:**在场的最高等级占舞台;并列级当顶时共享平铺;其余降为悬浮卫星**。
  「最新即主窗」延续,但从「抢唯一焦点」变为「按自己的等级入场」。
  否决过:自由几何窗口管理器(AI 用 move/resize 管像素)——命令面膨胀、
  AI 摆窗不确定;统一平铺模板——涵盖不了「倒计时不配占舞台」的体量差异。
- **双舞台级同场:默认最新占台,旧的降悬浮**(维持现状直觉);「并排」场景
  由命令解锁(两个舞台级临时分屏)。并列级平铺上限 2~3,溢出时最旧的降悬浮。
- **AI 调整 = 语义级升降级命令,不是 move/resize**:「把这张图放大」= 实例临时
  升舞台级,「缩小」= 降级。override 是实例级状态,几何仍由纯函数推导。
  偏好记忆(调整某类内容的默认等级)后置——先有「AI 能调」,再谈「记住」。
- **占地与醒目正交:瞬时强调机制(2026-07-15)**:体量级只决定占多大地方,
  不决定多能抓眼球。悬浮级配「瞬时强调」——timer 最后 10 秒卡片脉冲放大/变色,
  到期一瞬全屏级光效(不占窗,闪完回位)。与 reminder 面板「到期条目脉冲高亮」
  同一设计语言。感知力三档:常态浮着 → 关键时刻自己跳 → 用户点名放大(override)。
  背景:用户挑骨头「悬浮级感知力不够强」,先做出来实机试。
- **聚焦不熄屏**:焦点态下轨道/星河持续渲染,上面加一层半透明 dim/blur 遮罩,
  玻璃窗 backdrop-filter 自然透出星河。orb.js 本来每帧在跑,chip 摆位逻辑不停。
  需盯 QtWebEngine 下持续 canvas + backdrop-filter 叠加的性能(现有架构常态,风险低)。
- **icon→焦点窗 FLIP 放大过渡**:开窗瞬间从 chip rect transform(translate+scale)
  到焦点槽 rect。基础已在:orb.js 每帧记录 CHIP_POS(现仅用作弹出起点)。
  与「聚焦不熄屏」互相成就——轨道还在渲染,放大动画的起点才有视觉锚点。
- **壳/台渲染分界(2026-07-15 拍板)**:
  - **瞬时感知提示 → MOSHI 壳层**(ASR 字幕条已落 moshi、人物卡跟随):
    感知透明化是「身体」层关注点,必须跨 app 存活——舞台切走、reflex 重载,
    AI 还在听/看。代价是动效一致性弱,但瞬时小 toast 损失有限。
  - **持续状态/内容 → reflex 三级体系**。
  - 壳层纪律:**只收「瞬时、无焦点、无历史」的感知提示**;什么时候需要被聚焦/
    回看/参与窗口管理,就搬回 reflex(如将来的「转写历史窗」= 并列级,另一个东西)。
  - 注:「Reflex 无被动渲染 hook」前提不成立——OrbMoodMixin(Topic 驱动预留)、
    layout_poller、App 自带面板 SSE 三条非命令通路已在;真正的判断标尺是
    「该活在哪一层」,不是 hook 有无。

## 类型体量清单(2026-07-15 盘点,含在途/未立项)

| 类型 | 级 | 备注 |
|---|---|---|
| video | 舞台 | 大画布,天然独占 |
| web | 舞台 | 拒嵌降级卡不受影响(不上台就不占位) |
| 五子棋(未立项) | 舞台 | 交互闭环,语音落子、棋盘即状态可视化;一局期间长驻舞台客 |
| AI 眼睛(未立项,代码未入库) | 舞台 | video 家族实时画面流;降级走 video 辅点静音实预览;若变常开监视再议「常驻悬浮」形态 |
| text | 并列 | 半宽可读,两窗对比是真场景 |
| image | 并列 | 两图并排即典型场景 |
| folder | 并列 | 目录列表半宽够读;「看着 AI 干活」的伴随窗,不抢舞台 |
| agenda(reminder-panel-embed) | 并列 | 时间线要可读宽度;辅点缩略图里倒计时照跑 |
| 邮件(未立项) | 并列 | 收件箱/摘要是列表;读长邮件临时升舞台走 override;「App 自带面板」家族 |
| timer | 悬浮 + 瞬时强调 | 持续状态,关键时刻自己跳 |
| calendar | (淘汰) | reminder-panel-embed 接管 |
| ASR 字幕条 | (归 moshi 壳层) | 已落地 moshi,不进 pane 体系 |
| 人物卡(未立项) | (归 moshi 壳层) | 与字幕条同族:眼睛/耳朵的感知透明化 |

规律两条:**「App 自带面板」家族默认并列级**(世界状态只读视图,伴随内容不是主角);
**悬浮级是「持续状态卡」品类的专属座位**(timer 第一例)。

## 新类型候选(演进方向,非本期承诺)

- **正在播放卡**(悬浮)——music 能力已在,持续状态卡品类第二例,deadline 制推演进度;
  优先推荐:便宜、验证品类模板、视听闭环。
- **git status 窗 / 文件 tail 窗**(并列)——folder_scan 三件套直系变体
  (「效果层横向长」),检验 folder 模板的可复制性。
- **命令流实况窗**(并列)——「AI 行动透明化」动作层,需 runtime 侧 CTML 命令流
  管道,独立 feature 规模。
- **双 Ghost 辩论舞台**(舞台)——dual-ghost-debate 在途,辩论转写流即表演内容。
- **明确不开**:天气/股票/大时钟(语音一句话说清)、待办清单(stream_texts 已覆盖,
  除非将来带语音勾选的交互闭环)。

## Implementation Notes

<!-- Gotchas, non-obvious behaviors, reasons for rejecting simpler alternatives. -->

- **聚焦不熄屏 + FLIP 放大过渡已落地(2026-07-15)**,零 orb.js 改动(无需 VER):
  - `layout.py` get_component:`orbit(cls)` 从 `rx.cond(focus=="")` 改为无条件挂载;
    在 orbit 与 focus_area 之间插一层 `.home-dim` 遮罩盒(`rx.cond` 切
    `home-dim-on` 开关)。轨道/星河本就每帧在跑,取消 unmount 即持续渲染。
  - canvas 自身的压暗早已存在(orb.js `scale/alpha` 对 `focused` 做 lerp),
    `.home-dim` 只补「chip 层 + 星河」的整体 dim(radial 渐变)。两处压暗叠加,
    参数以实机调优后为准(见下方「透明度调优」条)。
  - **点击穿透**:orbit 常驻后 `.home-focus-area` 会盖住 chip,故给它
    `pointer-events: none`,`.focus-slot`(及既有 `.aux-slot`)各自收回 `auto`
    ——空白处点击落到底下的 chip,实体窗/辅点照常可点。
  - **FLIP 起点天然成立**:`--pop-dx/--pop-dy` 来自 orb.js 每帧记录的
    `CHIP_POS`;轨道 unmount 时 icon 消失、锚点丢失,常驻后 CHIP_POS 持续鲜活,
    放大动画真从 icon 位置长出。win-pop keyframes 强化:起手 `scale(0.06)`、
    `opacity` 在 25% 就到位(旧值 0.10/55%)、时长 0.5→0.6s,让放大过程被看清。
  - 「聚焦不熄屏」与「FLIP」互相成就:没有常驻轨道,放大动画的视觉起点是空的。
- **验证进展(2026-07-15 补记)**:calendar→agenda 迁移已收尾提交(c82a333,
  reminder-panel-embed),`tests/test_home_layout.py` 42 passed,离线测试欠账清零。
- **聚焦态实机目视通过 + 透明度调优(2026-07-15)**:MOSHI 实机确认轨道常驻/dim/
  FLIP 生效。首轮反馈两条,均已调平:
  1. 「焦点窗还可以再透明」→ `.glass-win.focus-win` 专属覆盖:底色
     rgba(18,20,40,0.44)→rgba(14,16,34,0.26),blur 26→12px(blur 才是星河
     透不透的关键——星点太小,26px 直接糊没)。辅点卡保持原基底浊度保可读。
  2. 「轨道线不可见、心核呼吸没了」→ 三重压暗叠加过狠。教训:**1px 轨道线
     经不起任何 backdrop blur**,dim 层的 2px blur 是主凶。调平后压暗以 dim
     遮罩为主、orb 自压为辅:`.home-dim` 去 blur、渐变 0.28~0.55→0.16~0.40;
     orb.js 聚焦自压 scale/alpha 0.55/0.45→0.78/0.72(VER 12→13)。
- 继承 reflex-home-layout 的纪律:orb.js 改动必须递增 VER;调试别长期占 3000/8000;
  docstring 即 prompt,命令示例写全路径 CTML。
- 悬浮级与现有 `_aux_panes` 辅点体系的关系待实现时厘清:悬浮级是「常驻卫星」,
  辅点是「降级暂存」,几何上可能同构(槽位 + 种子抖动可复用),语义上是两回事。
- 已知欠账(从 reflex-home-layout 继承):`rx.foreach` 按索引作 React key,
  稳定实例 id 需要动内容模型——体量制落地时若动 focus 数据结构,顺带评估。

## Open Questions

- 并列级平铺的具体几何(等分 vs 按内容比例)与 2 窗/3 窗的断点。
- 悬浮级「常驻卫星」与降级辅点在视觉上是否需要区分。
- 倒计时悬浮感知力实机验证——不够再调级或加强瞬时强调。

## Related

- Depends on: reflex-home-layout(内容多实例模型、焦点机制、辅点槽位、orb.js 基建)
- Related: moshi-shell-ui(壳层感知提示:ASR 字幕条、人物卡)、
  reminder-panel-embed(agenda 并列级 pane、「App 自带面板」范式)、
  dual-ghost-debate(潜在舞台级内容)