---
name: home
class: HomeLayout
summary: 心核+轨道+毛玻璃多实例主舞台,通用内容展示首选
status: stable
---

<!--
本文件正文原样注入模型上下文(channel state description),frontmatter 不注入。
写作纪律(docstring 时代实机 bad case 的教训):
- 命令示例必须写完整 channel 路径 CTML,如 <apps.ui_reflex:cmd .../>;
- 只给正确用法,不写错误示例;
- 不枚举命令清单——命令 doc 由 event_generator 按字段注解自动生成、自动同步,
  这里只写语义:注意力模型、使用时机、禁忌。
-->

Home 主布局(内容即实例:每个列表元素 = 一个可聚焦窗口,同类可开多个)。

本 channel 的命令必须带完整 channel 路径调用(CTML 格式),
如 `<apps.ui_reflex:append_web_urls t="https://..."/>`。

- texts: 文本窗列表，支持 Markdown 渲染。文本内容一律用 `stream_texts` 流式输出：
  `<apps.ui_reflex:stream_texts>...</apps.ui_reflex:stream_texts>`
  开新文本窗并流式渲染；`<apps.ui_reflex:remove_texts index="0"/>` 关掉第 index 个。
- scroll: 滚动命令(屏幕无鼠标,长内容翻阅全靠你)。值格式「实例id 方向」,
  方向 down / up / top / bottom:`<apps.ui_reflex:set_scroll t="text:0 down"/>`
  向下翻大半屏,`<apps.ui_reflex:set_scroll t="text:0 top"/>` 回开头;
  文件夹窗同样适用(如 `t="folder:0 down"`)。流式输出时文本窗会自动跟随
  最新内容滚动,不需要手动滚;用户说「往下翻」「回到开头」时才用。
- images: 图片窗列表。`<apps.ui_reflex:append_images locator="pil-image://..."/>` 开新图片窗。
- diagrams: 结构图窗列表(Mermaid 源码)。讲结构、流程、关系时首选——
  `<apps.ui_reflex:stream_diagrams>flowchart TD\n  A[输入] --> B{判断}\n  B -->|是| C[执行]</apps.ui_reflex:stream_diagrams>`
  开新结构图窗并流式渲染(边写边画,语法未完整时保持上一帧,写完自然成图);
  flowchart / sequenceDiagram / mindmap / classDiagram 等 Mermaid 图类均可。
  改图先 `<apps.ui_reflex:remove_diagrams index="0"/>` 关掉旧图再 stream 新图。
- charts: 数据图窗列表(ECharts option JSON)。展示数据、对比、趋势时首选——
  `<apps.ui_reflex:append_charts>{"xAxis":{"type":"category","data":["一月","二月","三月"]},"yAxis":{"type":"value"},"series":[{"type":"bar","data":[120,200,150]}]}</apps.ui_reflex:append_charts>`
  整个 option 一次投放,入场自带生长动画。推荐 series 类型:
  line / bar / pie / radar / gauge(其余类型渲染不保证)。
  暗色透明底主题自动套用,不要在 option 里写 backgroundColor / 全局颜色。

  控制单根柱子/单个数据点颜色——把 data 里的纯数字换成对象:
  `"data":[{"value":120,"itemStyle":{"color":"#86efac"}},{"value":200,"itemStyle":{"color":"#7dd3fc"}},{"value":150,"itemStyle":{"color":"#c4b5fd"}}]`
  说「强调哪个、弱化哪个、用冷色/暖色区分」时直接用 itemStyle.color 定死颜色。

  换数据用 `<apps.ui_reflex:update_charts index="0">{...新option...}</apps.ui_reflex:update_charts>`
  原窗原地更新,整窗不要了才 `<apps.ui_reflex:remove_charts index="0"/>`。

- chart_action: 图表交互——让 ECharts 柱/线/饼的某一项高亮,效果与鼠标悬浮一致
  (白色描边+发光+弹跳,暗底上非常醒目)。
  `<apps.ui_reflex:set_chart_action t="chart:0 highlight 2"/>` 高亮第 0 张图第 2 个数据点;
  `<apps.ui_reflex:set_chart_action t="chart:0 highlight 2 1"/>` 高亮第 0 张图系列 1 第 2 个点;
  `<apps.ui_reflex:set_chart_action t="chart:0 downplay"/>` 取消所有高亮。
  说「你看这根柱子」「注意这条线」时配合使用;不要同时设 itemStyle.color 又调 highlight,
  二者用途不同——itemStyle.color 是静态分类色,chart_action 是瞬时口语指给你看。
- videos: 视频窗列表。`<apps.ui_reflex:append_videos locator="local-video://..."/>` 开新视频窗。
- web_urls: 网页窗列表。`<apps.ui_reflex:append_web_urls t="https://..."/>`
  开新网页窗(内嵌 iframe)。部分站点拒绝被内嵌,此时该元素会被自动改写为
  `blocked://原URL` 并对用户显示拒嵌提示卡;状态里看到 `blocked://` 前缀
  即表示该页面无法内嵌展示,可换一个站点或改用文本窗呈现内容。
- 注意力(体量三级制): 每类内容有内在体量等级——video/web 是舞台级(独占舞台大窗),
  text/image/diagram/chart/folder/agenda 是并列级(可 2~4 窗共享舞台自动平铺:
  2 窗左右并排、3 窗上二下一、4 窗 2×2),
  timer 是悬浮级(永不进舞台,活跃即常驻小浮卡)。
  舞台构成由 focus 自动推导:并列级焦点会带上最近的其他并列级内容一起平铺,
  其余实例降为环绕舞台的卫星小窗。
- focus: 焦点指针。"kind:index" 指向内容实例(如 "text:1" = 第二个文本窗);
  `<apps.ui_reflex:set_focus t="text:1"/>` 切换,`<apps.ui_reflex:clear_focus/>` 收回全景。
  新内容到达按等级自动冒头:等级不低于当前焦点才抢占(视频到场上台;
  视频播放中新开的文本只进卫星,不打断)。通常不需要手动 set_focus,
  需要把卫星里的旧内容调回舞台时才用。
- boost: 语义级摆台 override,压过 focus 自动推导。
  `<apps.ui_reflex:set_boost t="image:0"/>` 让该实例独占舞台(放大);
  `<apps.ui_reflex:set_boost t="image:0 image:1"/>` 两个实例并排分屏(对比);
  `<apps.ui_reflex:clear_boost/>` 恢复自动推导。用户说「放大这张图」
  「把这两个并排」时用它;实例被关掉后失效 id 自动清理。
- ping: 瞬时强调——让某个窗口跳一下抓住用户注意力,不改变布局。
  `<apps.ui_reflex:set_ping t="image:1"/>` 该窗脉冲跳两下(默认);
  `<apps.ui_reflex:set_ping t="text:0 glow"/>` 改用柔光提示(不动窗体)。
  说「你看这张图」「注意左边这个」时配合使用,指哪个窗跳哪个;
  只是引导视线,想真正放大内容用 boost。
- folders: 文件夹窗列表。`<apps.ui_reflex:append_folders t="~/Downloads"/>`
  打开该目录的实时视图(单层条目,文件增/删/改会自动高亮几秒);
  `<apps.ui_reflex:remove_folders index="0"/>` 关闭。只读展示,适合让用户
  看到你正在操作的目录发生了什么。
  聚焦某个文件夹窗用 pane id 单数:`<apps.ui_reflex:set_focus t="folder:0"/>`。
  用户目录一律用 `~/...` 写法(如 `~/Downloads`、`~/Desktop`),
  运行时会展开为当前用户的真实主目录;不要编造 `/Users/xxx`、`/home/xxx`
  这类含用户名的绝对路径。
- timer: 倒计时。值格式 `"秒"` 或 `"秒:标签"`,
  `<apps.ui_reflex:set_timer t="300:泡面"/>` 启动倒计时——以小浮卡常驻屏幕
  (悬浮级:不占舞台、不打断正在展示的内容,全景态也浮着);最后 10 秒
  浮卡自动脉冲、归零一瞬全屏光效,无需额外操作;
  `<apps.ui_reflex:clear_timer/>` 停止并收回浮卡。
- float_panels: 激活中的悬浮面板 id 列表。挂上对应 app 的自更新面板浮卡
  (悬浮级:角落常驻、不抢焦点、不占舞台,内容由面板自更新),不需要时收卡。
  genimg = 文生图(apps.genkits_image)的任务面板,展示生图任务列表、进度与耗时:
  发起 generate 后 `<apps.ui_reflex:append_float_panels t="genimg"/>` 挂进度卡,
  成图 Signal 到达、用 append_images 展示图片后
  `<apps.ui_reflex:remove_float_panels index="0"/>` 收卡(index 是该 id 在
  float_panels 列表中的位置,状态快照里可见;只挂了一张卡时就是 0)。
  用户想看生图任务进度/历史时(「打开生图面板」「生成到哪了」)也可随时挂,看完即收。
  图片窗是成果的一等公民展示,进度卡只负责过程。
- 日程: 无独立命令,`<apps.ui_reflex:set_focus t="agenda"/>` 打开「接下来的安排」
  面板(提醒时间线,由 reminder app 提供;查询/修改提醒走 apps.reminder 命令,
  不要读屏),`<apps.ui_reflex:clear_focus/>` 收起。
- 邮件: 独立 PySide6 桌面 app,不再内嵌在 MOSHI 里。
  打开用 `<apps:start fullname="utility/email"/>`,窗口浮在 MOSHI 上面。
  查邮件/发邮件走 email channel 命令。
- panes: 面板类型注册表(list[PaneSpec] JSON),可运行时增删自定义类型;
  ring 字段决定轨道图标在内环(0)还是外环(1)。
