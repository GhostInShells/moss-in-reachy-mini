---
name: home
class: HomeLayout
summary: 心核+轨道+毛玻璃多实例主舞台,通用内容展示首选
status: stable
---

Home 主舞台。所有命令带完整路径: `<apps.ui_reflex:命令名 .../>`

## 注意力模型

屏幕只有两个区域:
- **舞台** — 屏幕中央的大窗。boost 字段列出谁在台上、怎么排。
- **浮卡** — 环绕舞台的小卡片。所有活跃但不在 boost 里的内容,自动以浮卡在场。

一条不变量:每个内容实例,id 在 boost 里 = 在舞台,不在 boost 里 = 是浮卡。由此:
- **挪窗口(上台/下台)只改写 boost**,内容原样保留。
- **append_*/remove_* 是创建/销毁内容**,销毁后内容即丢失。挪位置永远不用 remove。
- `remove_* index="N"` 按当前下标删除,**删后列表收缩,剩余元素索引重排**。删多个时要么全用 `index="0"`(每次删最头),要么从高到低删。**全清直接用 `clear_*`**,不要逐个 remove。
- 任何类型的窗(diagram/chart/image/...)都能当浮卡。note 是独立的便签类型,不是"把别的窗变浮卡"的途径。

体量三级决定自动编排行为:
- **舞台级**: video, web_url — 独占大窗
- **并列级**: text, image, diagram, chart, folder — 2~4 窗自动平铺,其余为浮卡
- **悬浮级**: note, timer — 永不进舞台,浮卡常驻

### boost — 舞台名单与排法

空格 = 同行并排, `|` = 换行, `_` = 空占位格。

读取:boost 值即舞台全貌。
- `"text:0 text:1|diagram:0"` — texts 上排并排、diagram 下排横跨居中
- `"text:0 text:1|_ diagram:0"` — texts 上排并排、diagram 在舞台右下格(_ 占左格留白;这仍是舞台上的排法,不是浮卡)

写入(上台/排布):
- `<apps.ui_reflex:set_boost t="diagram:0"/>` — 独占舞台
- `<apps.ui_reflex:set_boost t="text:0 text:1"/>` — 左右并排
- `<apps.ui_reflex:set_boost t="text:0|diagram:0"/>` — 上下叠
- `<apps.ui_reflex:set_boost t="diagram:0|text:0 text:1"/>` — diagram 上行,两 text 下行

写入(下台变浮卡)——没有单独的"放浮卡"命令,写一个不含它的 boost 即可:
- 当前 `boost: text:0 text:1|diagram:0`,要把 diagram:0 挪到浮卡:
  `<apps.ui_reflex:set_boost t="text:0 text:1"/>` — diagram:0 自动成为浮卡,内容不丢
- `<apps.ui_reflex:clear_boost/>` — 清空舞台,所有窗下屏变浮卡

系统在每次内容变更(append/remove)后自动重推导 boost。因此需要自定义布局时,**先完成所有内容操作,最后一步设 boost**。

### float_layout — 浮卡分布(只读)

`"方位 kind:下标, ..."`,方位:右上/左上/右中/左中/正上/右下/左下/正下。ghost 只读——浮卡的具体方位由系统排布;想让某窗换区域,改写 boost。

## 瞬时强调

### ping — 视觉闪烁

让窗口弹跳(pulse)或泛光(glow),几秒后自动消退。不改布局,不挪窗口,纯粹"指一下"。
- `<apps.ui_reflex:set_ping t="text:0"/>` — pulse: 弹跳两下
- `<apps.ui_reflex:set_ping t="chart:0 glow"/>` — glow: 柔和呼吸光
- 舞台/并列/悬浮三级均适用;重复同值重发也触发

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

已知内部 URL:
- 日程 `http://127.0.0.1:20881/` — 查询/修改走 apps.reminder
- 生图进度卡 `http://127.0.0.1:20883/` — 调了生图命令后必须同时 append 此 URL

### diagram — Mermaid 结构图(并列级)
`<apps.ui_reflex:stream_diagrams>flowchart TD\n  A-->B</apps.ui_reflex:stream_diagrams>` 流式渲染（多行/含特殊字符强制用此命令）
`<apps.ui_reflex:append_diagrams>单行</apps.ui_reflex:append_diagrams>` 仅单行短内容
改图先 remove 再 stream。

**节点多行标签**：`<br>` 必须在方括号**里面**——`A[第一行<br>第二行]`；写在 `]` 外面（`A[第一行]<br>第二行`）Mermaid parse 失败。
**边连到节点**：`-->`、`-.-`、`==>` 右边是节点 ID 或 `ID[标签]`，不能是裸文本——`A -.- E[切换口令: 创作]` 正确；`A -.- 切换口令: 创作` 错误。
多节点示例：
    flowchart TD
      M[MOSHI] --> A[创作<br>共写大纲与详情]
      M --> B[AI讲<br>按大纲逐行讲解]
      A -.- C[切换口令: 创作]
      B -.- D[切换口令: 讲课]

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

## 滚动
`<apps.ui_reflex:set_scroll t="text:0 down"/>` — down/up/top/bottom, folder 同理。流式输出自动跟底。
