---
created: 2026-07-14
depends:
- reflex-home-layout
- reminder-app
description: reminder app 自带只读面板页,经 HomeLayout 具名 shell pane 以 iframe 内嵌上 reflex/moshi
  舞台:接下来的安排时间线 + 到期/追击/待确认的视觉联动。 「App 自带面板」范式的第一例;顺带淘汰 calendar pane。
milestone: null
priority: P2
status: completed
status_note: 实机验收通过:agenda 面板内嵌上台,calendar 淘汰;App 自带面板范式第一例落地
title: Reminder Panel Embed
updated: '2026-07-15'
---

# Reminder Panel Embed

> Use `moss features set-status reminder-panel-embed <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

reminder-app 是纯听觉/信号基础设施:到期 → ReminderSignal → Ghost 语音播报。
缺失的拼图是**到期之前用户什么都看不见**——「我今天有什么安排」语音只能报一次,
报完就散了;没听到的提醒(pending_acks 待确认、追击升级中)在屏幕上无痕。
这恰好落在 HomeLayout 开窗判据(「语音说不清、或语音维持不住的东西才值得开窗」)
的持续状态一侧。

同时 HomeLayout 的 calendar pane 被判定为堆砌:「今天几号」语音一句话就答了,
月历网格是给人翻的 UI,不是给 AI 摊的内容(最终形态无键鼠交互)。本 feature
用「接下来的安排」时间线面板取代它——那才是日程信息在这块屏上的正确形态。

## Key Decisions

- **面板归 reminder app 自己出,reflex 只做 iframe 宿主(2026-07-14 探讨拍板)**:
  数据和它的 UI 留在同一个 owner 手里。reflex 不认识 reminder 的 schema、
  不加 AgendaMixin、不跨 app 灌数据;到期高亮、追击升级、pending_acks 红点等
  实时联动全在 reminder 自己页面里做(自开 SSE 等推送,不经过 reflex 状态桥,
  无 websocket 洪泛顾虑)。否决过的路线:
  - Topic 驱动 + reflex 侧 mixin 隐身(orb_mood 模式)——reflex 要认识 reminder
    schema,跨 app 灌数据,面板演进要动两个 app;
  - layout_poller 直读 reminders.json——跨 app 读裸路径,违反存储路由纪律。
- **不走 web_urls,走 PaneSpec 具名 shell pane**:若 `append_web_urls` 塞
  localhost URL,agenda 混进普通网页窗——AI 在快照里看到莫名 URL 可能 remove/困惑,
  用户开网页时它还被挤成辅点。正确形态:`panes` 注册表加 `agenda` 类型
  (PaneSpec 增加 `url` 字段,body 渲染为 iframe),外环,`set_focus t="agenda"`
  打开、`clear_focus` 收起。面板内容对 AI 天然隐身(Ghost 查提醒走
  `reminder:list` 权威源,屏幕是给用户看的,两条通路不打架)。
- **服务发现先走离线默认配置(2026-07-14 用户拍板)**:reminder 面板 endpoint
  写在配置里(reflex 侧 config 或 PaneSpec 默认值),不做运行时注册/Topic 发现。
  app 未启动/挂掉时 iframe 白屏 → 做「面板离线」降级卡(webembed `blocked://`
  同款模式)。
- **视觉一致性:本次手工保持一致即可(2026-07-14 用户拍板)**:面板页按
  HomeLayout 气质写(毛玻璃/暗色/同字体),按 900px 设计宽(辅点缩略图
  scale≈0.3 的既有几何)。共享 design tokens 基线不在本期——出现第二个
  app 面板再抽。
- **面板页技术栈定薄**:只读展示(最终形态无键鼠,页面零交互),单文件裸
  HTML + 原生 JS,reminder app 侧起极薄 HTTP(静态页 + SSE 状态端点)。
  倒计时 tick 在页面 JS 用 deadline 制推演(服务端只发里程碑,不逐秒推送
  ——home orb.js 隐藏页节流教训的直接继承)。
- **面板形态 = 时间线,不是月历**:接下来 N 条提醒按时间排,最近一条带实时
  倒计时;跨天收成一行。到期时对应条目脉冲高亮(语音播报的视觉对应物);
  递进追击(60s→2min→5min)升级时视觉强度跟升;pending_acks 待确认条目
  常显红点——「没听到的提醒在屏幕上留痕」是本面板独有价值。
- **calendar pane 随本 feature 淘汰**:agenda 面板落地后从 DEFAULT_PANES
  移除 calendar(月历若有价值,是面板页内部的一个视图,不是独立 pane)。
- **「App 自带面板」范式的第一例**:与 MOSS 哲学(App 是自治最小单元)同构。
  今天是 reminder;music 正在播放、recording 录制状态未来同款。HomeLayout
  长期演化方向 = 纯窗口管理器。本期只做 reminder 一例,范式抽象
  (PaneSpec.url 通用化、共享 tokens、发现机制)等第二例出现再定。
  **后记(2026-07-15)**:第二例 email 落地,agenda 专属实现已泛化为通用
  `kind="panel"`;边界规则(只差数据就泛化,差行为才独立)记入
  email-panel-app FEATURE.md。

## 探讨背景(2026-07-14,还原上下文用)

源于对 HomeLayout 内容实例的整体盘点。开窗判据:**语音说不清(表达力互补)、
或语音维持不住(持续状态)、或需要交互闭环的内容,才值得一扇窗**。据此:
text/image/video/web 站得住;timer 站得住(持续状态);folders 站得住且是
「AI 行动透明化」品类的种子;calendar 三条都不占 → 本 feature 取代之。

关联遗留:reminder 场景表中的「倒计时」(`add minutes=5`)与 HomeLayout 的
timer pane 是两套平行计时。理想态:一条 add 同时获得信号(到期语音)+
视觉(agenda 面板里的倒计时特写),timer pane 可退化归并——本期不动 timer,
面板落地后观察再定。

## Implementation Notes

- reminder app 现为纯后台(APScheduler + JSON,`utility/reminder`),加 HTTP
  server 是真实 scope 扩张——保持极薄,只读,无鉴权需求(localhost)。
- iframe 渲染沿用 home 既有模式(焦点窗 `.focus-iframe` / 辅点 `.aux-iframe`,
  `pointer-events: none` 辅点缩略图)。
- 辅点缩略图下 iframe 可见、rAF 在跑,但计时显示仍用 deadline 制,不赌
  setInterval(QtWebEngine 隐藏页节流前科,见 reflex-home-layout)。
- 调试端口纪律(继承 reflex-home-layout):别占 3000/8000,MOSHI 固定连 3000;
  reminder 面板自身端口在配置里定一个避开常用位的默认值。
- docstring 即 prompt 纪律:agenda pane 在 LAYOUT.md 里只需一句
  `set_focus t="agenda"` 的语义说明(打开「接下来的安排」面板),完整路径 CTML。

### 落地记录(2026-07-15)

- 端口 **20881**(`ReminderPanelConfig`,resource_server 占 20880);aiohttp
  `AppRunner`/`TCPSite` 与命令/scheduler/SSE 同 loop 共存,bind 失败降级为无面板
  不杀信号基础设施——Open Question #1 落定。
- 追击级别补录:`pending_acks[id]` 与追击链共享同一 snapshot dict,就地打
  `fired_at`/`reinforce_level`/`reinforce_total`/`next_reinforce_at`;snooze
  一次性写回 `reminders` 前 pop 掉这四个 key 防泄漏进 reminders.json。
- SSE 为版本计数器 + 全量快照(<4KB,全量即 resync);`retry: 3000` + 25s
  keep-alive 注释帧;客户端断连 `except ConnectionError` 静默回收。
- 空态 = 当前日期+星期大字 + 「暂无安排」——Open Question #2 落定,
  calendar「今天几号」残余职能落在这里;calendar pane 已整体淘汰
  (panes/components/orb.js tickCalendar/home.css `.cal-*`/LAYOUT.md/tests)。
- 离线检测选型:orb.js `tickAgenda()` 客户端周期探活(5s 节流 + in-flight
  防重入,`fetch(url+'health', no-cors)`),窗口开着时 app 死/活都能切换
  离线卡并重设 iframe src 复活 SSE;orb.js VER 10→11。
- FEATURE.md 上方 `.focus-iframe`/`.aux-iframe` 为过时词汇:agenda 是单实例
  bare-id focus pane,无辅点、不进 web seat 层,直接 `.agenda-iframe`。
- 运行环境:app venv 下 `MOSS.modes.default.providers` 因缺 `reachy_mini` SDK
  import 失败,被 manifest 扫描静默吞掉 → bootstrap `ResourceRegistry` KeyError
  (预存 bug,未修);实测用 `--mode show_moshi` 启动,并给 show_moshi MODE.md
  apps 白名单加了 `- utility/*`。

## Open Questions

- 面板 SSE 与 reminder app 的 asyncio 主循环共存方式(同 loop 起 aiohttp site
  应当够,落地时验证)。
- agenda 空态(无任何提醒)显示什么——空时间线 + 当前日期一行?落地时看效果。
- timer pane 的归并时机(见探讨背景),本期明确不动。

## Related

- Depends on: reflex-home-layout(PaneSpec/shell pane/焦点机制/webembed 降级卡先例)、
  reminder-app(数据与调度源,2026/06)
- Related: moshi-shell-ui(QWebEngineView 宿主与隐藏页约束)、
  web-pane-control(同为 iframe 生态,但控制方向相反:那边是 AI 操作页面,
  这边是 app 呈现页面)