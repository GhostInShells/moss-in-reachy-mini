---
name: home
class: HomeLayout
summary: 心核+轨道+毛玻璃多实例主舞台,通用内容展示首选
status: stable
---

Home 主舞台。所有命令带完整路径: `<apps.ui_reflex:命令名 .../>`

舞台内容居中展示;其余内容以浮卡形式散布在舞台周围。

## 注意力与编排

体量三级决定入台行为:
- **舞台级**: video, web_url — 独占大窗
- **并列级**: text, image, diagram, chart, folder, agenda — 2~4 窗自动平铺,其余为浮卡
- **悬浮级**: note, timer, float_panel — 永不进舞台,浮卡常驻

焦点自动推导: 新内容等级≥当前焦点即上台;舞台级到场必抢台;并列级不打断舞台级。
手动覆盖:
- `<apps.ui_reflex:set_focus t="text:0"/>` 切焦点, `<apps.ui_reflex:clear_focus/>` 全景
- `<apps.ui_reflex:set_boost t="image:0"/>` 强制独占, `<apps.ui_reflex:clear_boost/>` 恢复自动

### ping — 瞬态视觉强调
窗口闪跳(pulse)或柔光(glow),几秒后自动消退,不改焦点/布局/boost。
- `<apps.ui_reflex:set_ping t="text:0"/>` pulse: 弹跳两下,默认模式
- `<apps.ui_reflex:set_ping t="chart:0 glow"/>` glow: 柔和呼吸光
- 浮卡(未上台窗口)同样生效;重复同值重发也触发
- 适用: 指出某窗口但不切焦点、新内容到齐提醒查看、依次引导视线
- 不适用: 需要用户仔细看 → 用 focus; 需要持续强调 → 用 boost

## 内容窗

### text — Markdown 长文(并列级)
`<apps.ui_reflex:stream_texts>内容</apps.ui_reflex:stream_texts>` 开窗流式渲染（多行/长文强制用此命令）
`<apps.ui_reflex:append_texts>单行短文</apps.ui_reflex:append_texts>` 仅单行短内容
`<apps.ui_reflex:remove_texts index="0"/>`

### note — 纯文本浮卡(悬浮级)
JSON: `{"text":"...","size":"md","bold":false,"italic":false}`, size 取 sm/md/lg/xl
`<apps.ui_reflex:append_notes>{"text":"提示","size":"lg"}</apps.ui_reflex:append_notes>`
`<apps.ui_reflex:update_notes index="0">{"text":"改后"}</apps.ui_reflex:update_notes>`
`<apps.ui_reflex:remove_notes index="0"/>`

### headline — 影院大字(全屏覆盖层,独立于体量三级)
一行巨字整屏居中压场(电影字幕卡效果);再 append 新行时,旧行自动缩小退居屏缘小字——适合开场钩子、章节标题锚点、问答揭晓(答案把问题顶上去)。
**自动让位**:舞台有内容时(图/文/视频在展),大字自动降为屏底字幕条,不遮挡在展内容、也不改变它们的排布;舞台清空后回到整屏居中。要独占压场效果,先清掉舞台内容再上大字。
JSON: `{"text":"...","dock":"top"}`, dock 取 top/bottom = 被顶替后退居的位置
`<apps.ui_reflex:append_headlines>{"text":"一堂45分钟的课，学生第一次走神，是在第几分钟？"}</apps.ui_reflex:append_headlines>`
`<apps.ui_reflex:append_headlines>{"text":"30 秒"}</apps.ui_reflex:append_headlines>` — 上一行自动退居上缘
`<apps.ui_reflex:remove_headlines index="0"/>` 收掉单行
`<apps.ui_reflex:clear_headlines/>` 全部收场。这个瞬间讲完必须 clear,不要让大字一直留在屏上。

### image / video — 媒体窗(并列级)
`<apps.ui_reflex:append_images locator="pil-image://..."/>`
`<apps.ui_reflex:append_videos locator="local-video://..."/>`
均以 remove_* 关闭。

### web_url — 网页窗(舞台级,独占)
`<apps.ui_reflex:append_web_urls>https://...</apps.ui_reflex:append_web_urls>` 内嵌网页
部分站点(如 x.com)拒绝被嵌套，前端显示 blocked://
以 remove_* 关闭。

### diagram — Mermaid 结构图(并列级)
`<apps.ui_reflex:stream_diagrams>flowchart TD\n  A-->B</apps.ui_reflex:stream_diagrams>` 流式渲染（多行/含特殊字符强制用此命令）
`<apps.ui_reflex:append_diagrams>单行</apps.ui_reflex:append_diagrams>` 仅单行短内容
改图先 remove 再 stream。

### chart — ECharts 数据图(并列级)
`<apps.ui_reflex:append_charts>{"title":{"text":"标题","subtext":"副标题"},"xAxis":{},"yAxis":{},"series":[{"type":"bar","data":[120,200,150]}]}</apps.ui_reflex:append_charts>`
推荐 line/bar/pie/radar/gauge。暗底透明主题自动套用,不写 backgroundColor。**必须带 title**,无标题图表信息密度不足。
换数据: `<apps.ui_reflex:update_charts index="0">{...}</apps.ui_reflex:update_charts>`
单点着色: data 项 `{"value":120,"itemStyle":{"color":"#86efac"}}`
交互高亮: 标签名和系列名都用原文精确匹配,不走下标。多选逗号分隔。
**标签名/系列名必须原文照抄数据中的值,不得翻译或改写**(如数据是 "3月" 就写 "3月",不要写成 "三月")。
`<apps.ui_reflex:set_chart_action t="chart:0 highlight 4月"/>`
`<apps.ui_reflex:set_chart_action t="chart:0 highlight 2月,4月"/>` 同时高亮两个标签
`<apps.ui_reflex:set_chart_action t="chart:0 downplay"/>` 取消全部高亮
多系列图(一张图里多条折线/多组柱子)在标签后加系列名:
例如 series 有 ["销售额","利润"],要 highlight 利润的 4 月:
`<apps.ui_reflex:set_chart_action t="chart:0 highlight 4月 利润"/>`
单系列图不需要系列名参数。
系列级聚焦(讲解一条线时用):
`<apps.ui_reflex:set_chart_action t="chart:0 focus 利润"/>` — 该系列线/点加粗、每个点的数值全部浮现;其余系列回归原样。focus 另一条即切换聚焦对象。
`<apps.ui_reflex:set_chart_action t="chart:0 reset"/>` — 整图还原到初始样式(讲完一张图收尾用)。
多系列图必须带 `"legend":{}`,否则观众不知道每条线是什么。
itemStyle.color 是静态色,chart_action 是瞬时指给你看,不要同时用。

### folder — 目录视图(并列级)
`<apps.ui_reflex:append_folders>~/Downloads</apps.ui_reflex:append_folders>` — 单层实时视图,文件变更自动高亮
路径一律 `~/...`,不写 `/Users/xxx`。remove 关闭。

### timer — 倒计时(悬浮级)
`<apps.ui_reflex:set_timer t="300:泡面"/>` — 最后10秒脉冲,归零光效
`<apps.ui_reflex:clear_timer/>`

### float_panel — 任务面板(悬浮级)
异步任务的实时进度浮卡,面板 server 通过 SSE 自行推送状态。
`<apps.ui_reflex:append_float_panels>genimg</apps.ui_reflex:append_float_panels>` 打开进度卡
`<apps.ui_reflex:remove_float_panels index="0"/>` 完成后收卡
**如果调用了生图命令,必须同时输出上面的 append_float_panels 打开文生图进度卡。**

### agenda — 日程
`<apps.ui_reflex:set_focus t="agenda"/>` 打开时间线, clear_focus 收起。查询/修改走 apps.reminder。

## 滚动
`<apps.ui_reflex:set_scroll t="text:0 down"/>` — down/up/top/bottom, folder 同理。流式输出自动跟底。

## 邮件
`<apps:start fullname="utility/email"/>` 独立桌面 app, 操作走 email channel。
