---
created: 2026-07-15
depends:
- reflex-home-layout
description: HomeLayout 焦点模型进阶：体量分级（舞台/并列/悬浮）+ 场景纯函数推导、 聚焦不熄屏（轨道/星河持续渲染）、icon→焦点窗放大过渡、瞬时强调机制、
  壳/台渲染分界。
milestone: null
priority: P2
status: in-progress
status_note: 瞬时强调三件套落地(VER18):强调原语glow/pulse/flash + timer末10秒脉冲/归零全屏光效 + ping命令点名任意窗,126测试全绿,待实机复验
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
- **体量三级制落地(2026-07-15,待实机)**:核心是「一个指针 + 一条纯函数」——
  focus 仍是唯一存储的注意力指针,舞台构成由 `_stage_ids()` 纯函数推导
  (boost 压过一切 → stage 独占 → tile 按 arrival 补足 TILE_CAP=3 平铺)。落地要点:
  - **SceneMixin.arrival(AI 隐身)**:实例到达顺序表,平铺淘汰最旧、显示顺序
    稳定(空间记忆)。索引身份随删除类事件在 `_sync_arrival`/`_drop_instance`
    中同步修复(remove 中间元素时同 kind 高索引左移,boost 一并修)。
  - **boost 简版**:`set_boost` 1 个实例 id 独占舞台、2 个空格分隔并排分屏
    (双舞台级并排一并覆盖),`clear_boost` 回纯推导;失效 id 每次事件后自动清理。
  - **冒头按等级**:新实例 tier rank ≥ 焦点所在 rank 才抢焦点(视频到场抢台,
    文本在视频台下进场即卫星)。timer 改悬浮级:set_timer 不再弹窗不碰焦点,
    活跃即常驻浮卡(`_float_panes`,全景态也浮着);`_promote_aux` 按 arrival
    晋升,浮卡永不晋升。
  - **渲染 item 参数化**:焦点窗单例渲染改为 `stage_panes: list[StageItem]` +
    `_stage_cell(cls, item)`(与 `_aux_card` 同款索引模式);folder 条目摊平进
    StageItem 绕开 FolderView ObjectVar 撞 `.entries()` 的已知坑。
  - **orb.js 零改动(VER 不动)**:layoutAux 量的是 `.focus-slot` 实际 rect
    (平铺变宽自动适应);layoutWebFrames 按 `data-web-seat` 索引贴座位,多舞台
    web 天然支持;setPopOrigin 读 `data-focus` 不变。
  - **已知边角(接受)**:tickPanel 只探活单个 `.focus-panel`——双 panel 同台
    (boost "agenda email")时第二个面板不探活,罕见场景,出问题再改。
  - CSS 平铺先做**等分制**(`.stage-cell` flex 1 1 0;count=2/3 舞台整体加宽),
    等分 vs 按内容比例是 open question,实机再调;单窗按 kind 分型收窄到
    `[data-stage-count="1"]` 防多窗误触 fit-content。
  - 瞬时强调机制(timer 末 10 秒脉冲、到期全屏光效)本轮未做,下一步。
- **纪律(2026-07-15 用户明示)**:整个 reflex 今后**不允许新增点击交互**,
  一切操作走 AI 命令;现有 open_pane/open_instance 遗留不扩展,将来可能移除。
- 继承 reflex-home-layout 的纪律:orb.js 改动必须递增 VER;调试别长期占 3000/8000;
  docstring 即 prompt,命令示例写全路径 CTML。
- **实机首轮修缮(2026-07-15,orb.js VER 13→14)**:体量三级制上机暴露 4 个问题,修法:
  1. **无效焦点守卫 + 字段名归一化**:AI 把 pane id 写成字段名
     (`set_focus t="folders:0"`)是自然错误——`_normalize_scene_ids` 宽容重写
     focus/boost/scroll 里的字段名 token(`folders:0`→`folder:0`,治因);
     `_stage_ids()` 增 `_stageable` 守卫,非法焦点(悬空实例/未注册 id)永不上台,
     不再渲染「此面板暂无渲染器」壳窗(治果)。裸注册 id 空窗路径保留。
  2. **folder 降级辅点卡零信息量** → AuxItem 摊平 folder 条目(截前 9 条),
     辅点卡渲染 3 列紧凑网格 + 底部渐隐示意「还有更多」。
  3. **长文本无鼠标不可翻** → 新 AI 字段 `scroll`("实例id 方向",
     down/up/top/bottom),`SceneMixin.scroll_seq`(AI 隐身)拼进桥值,同一命令
     连发也能重触发;orb.js tickScroll 执行滚动 + **流式跟尾**(聊天窗式:
     贴底才跟随新内容,AI 翻到上文自动停,互不打架);桥值首见即跳过,
     防页面重载重放旧命令。folder 窗顺带获得翻页能力。
  4. **平铺尺寸(两轮)**:首轮「图片格贴内容 + 全图舞台收拢(stage_fit)」
     实机后被三窗混排的更差效果推翻;第二轮收敛为**几何两级制**(用户拍板:
     自适应 + 上下限,窗与内容呈现落差不许过大)——
     ① 格几何只看数量:1 独占 / 2 左右 / 3 上二下一居中 / 4 二乘二
     (TILE_CAP 3→4),格尺寸 `--cw/--ch` CSS 变量一处定义,flex-wrap 成行;
     ② 窗随内容自适应、格为上限:image/timer 双向贴内容(下限小卡),
     text/folder 定宽高随内容(短则收拢,长则封顶滚动),web/video/panel 充满格。
     删掉全部 per-kind × per-count 特判(data-focus-kind 分型、stage_fit、
     count=1 web 收窄等),stage_kind/stage_fit var 一并移除;orb.js 量实 rect,
     零改动适应。
- **卫星椭圆环带分布(2026-07-15,orb.js VER 14→15)**:实机发现辅点卡全挤
  左右两侧(旧 layoutAux 硬编码 6 槽左右两列),上下带空置——底部输入条是
  开发临时物,量产无此物,不必留白。重写 layoutAux:卡心落在舞台矩形外扩的
  椭圆环带上(半轴 = 舞台半宽/半高 + 间距 + 半卡),8 个角度槽位按 DOM 顺序
  指派(右上、左上、右下、左下、正上、正下、右中、左中),浮卡(timer)
  DOM 前排恒占槽 0 右上不动。缩放按带分型:左右带按卡宽、上下带按卡高、
  斜向按角度插值。堆叠可接受(用户拍板),超 8 张不再隐藏,绕圈复用槽位 +
  圈间角度错位。注意 `.aux-slot` 是 `transform-origin: 0 0`,视觉中心回推
  要乘 sc。舞台矩形沿用量实 `.focus-slot` rect,平铺/贴内容自动适应。
- **环带实机二轮(2026-07-15,orb.js VER 15→16)**:三个反馈,修法:
  1. **深度倒挂**:旧 z 序里舞台玻璃(z auto)在卫星层(z3)之下、web iframe
     常驻层(z4)又在卫星之上——网页舞台呈「玻璃框被卫星压着、iframe 压着卫星」
     的三明治。定深度语义:**卫星是背景陪衬,整体沉到舞台后面**
     (`.focus-slot` z2、`.home-aux-layer` z3→1),与 web 常驻层盖顶一致。
     已知边角:web 辅点卡的 iframe(住常驻层)仍会盖过舞台,罕见且窄带才发生,接受。
  2. **下半圈垫底**:屏幕下方有字幕/输入等其他 UI,槽位优先级重排为
     右上、左上、右中、左中、正上、右下、左下、正下——下三槽最后才占。
  3. **视频卡太小**:`.aux-slot[data-kind="video"]` 加宽 480px(预览即内容);
     layoutAux 改量实卡宽 `offsetWidth`(兜底 360),几何/缩放/钳位全按实宽,
     `_aux_card` 槽位补 `data-kind` 属性。
- **贴内容推广 + 环带三轮(2026-07-15,orb.js VER 16→17)**:用户定标杆
  「image 的窄边」,主屏副屏全类型收空白边:
  - **video 主窗贴内在比例**:两轮走弯路——16:9 预设(aspect-ratio 定窗)必现
    黑边,实测素材比例各异;终版与 image 同款:video 元素放行内在尺寸
    (`width/height auto !important` 覆写 react-player 的 100% 内联尺寸,
    max 以格为上限),窗 fit-content 包住。
  - **text/folder 定宽贴排版**:text 窗收 820px(prose 760 + 边距)、
    folder 窗收 720px(~6 列网格),格再宽也不虚占。
  - **timer 浮卡收窄 220px**(360 全是空白边);web/panel 充满格(页面自适应无空边)。
  - **有卫星在场舞台上限收一档**:`has_aux` var(`_aux_panes or _float_panes`)
    → `.focus-slot[data-has-aux="1"]` 单窗 880px/58vh、平铺 78vw/70vh——
    堆叠只许边边角角,不许盖住卫星内容(用户拍板)。
  - **环带四角外拉**:`bulge = 1 + 0.12·|sin 2θ|` 超椭圆化,纯椭圆对角点
    离舞台角太近。122 测试全绿。
- **瞬时强调三件套(2026-07-15,orb.js VER 17→18)**:从「timer 末 10 秒脉冲」
  展开为整套注意力设计——3 个触发源(内容自身时限 / 世界变化 / AI 指点)×
  3 档强度(glow 微光 / pulse 跳 / flash 全屏一瞬),共用一套 CSS 强调原语:
  - **CSS 原语**:`emph-pulse-kf`(scale 1→1.055 跳两下)/ `emph-glow-kf`
    (蓝白柔光呼吸两轮)/ `#home-flash.flash-on`(全屏 radial 青绿光 0.9s 一闪,
    z40 pointer-events:none,JS 懒创建)。`.timer-endgame` 复用 pulse kf 改
    infinite。施加前 JS 摘掉 win-pop/win-enter(共享 animation 属性会互相
    覆盖;入场动画早已放完、末态即自然态,React VDOM 未变不会补回)。
  - **timer 两档**:tickTimer 末 10 秒给承载卡片(`closest('.glass-win')`,
    悬浮卡/舞台窗同款)挂 `.timer-endgame` 持续脉冲;归零一瞬 fireFlash 全屏
    光效,`armed` 门槛(本会话见过正倒计时才触发)防页面重载重放。
  - **ping 命令**:新 AI 字段 `ping`("实例id" 或 "实例id 档位",档位
    pulse 默认/glow),`ping_seq` 同 scroll_seq 重触发模式,桥值
    `data-ping = ping + "#" + seq`;tickPing 首见跳过、按值比对,寻址
    `.stage-cell/.aux-slot [data-pane] .glass-win`,舞台窗与卫星卡都能点名。
    字段名归一化(`images:1`→`image:1`)一并走 `_normalize_scene_ids`。
  - 语义分工:ping 只引导视线不改布局,真放大走 boost(LAYOUT.md 已写明)。
  - 126 测试全绿,待实机复验(重启 app 后手动刷新页面一次,VER 18 才接管)。
- 已知欠账(从 reflex-home-layout 继承):`rx.foreach` 按索引作 React key,
  稳定实例 id 需要动内容模型——本轮评估结论:StageItem/arrival 未根治,但淘汰
  发生在最旧端、索引位移影响有限,根治仍需内容模型改造,维持欠账。


## Open Questions

- 平铺几何已收敛为「格几何按数量 + 窗自适应贴内容」两级制(2026-07-15 二轮),
  --cw/--ch 断点参数(双列宽 1400px、双行高 78vh 等)待实机再调。
- 悬浮级「常驻卫星」与降级辅点在视觉上是否需要区分(当前同款 aux-card 几何)。
- 倒计时悬浮感知力实机验证——末 10 秒卡片脉冲 + 归零全屏光效已落地(VER 18),
  实机看强度是否够;ping 两档(pulse/glow)的视觉参数同样待实机调。

## Related

- Depends on: reflex-home-layout(内容多实例模型、焦点机制、辅点槽位、orb.js 基建)
- Related: moshi-shell-ui(壳层感知提示:ASR 字幕条、人物卡)、
  reminder-panel-embed(agenda 并列级 pane、「App 自带面板」范式)、
  dual-ghost-debate(潜在舞台级内容)