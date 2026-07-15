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

- texts: 文本窗列表。`<apps.ui_reflex:stream_texts>...</apps.ui_reflex:stream_texts>`
  开一个新文本窗并流式渲染;`<apps.ui_reflex:remove_texts index="0"/>` 关掉第 index 个。
- images: 图片窗列表。`<apps.ui_reflex:append_images locator="pil-image://..."/>` 开新图片窗。
- videos: 视频窗列表。`<apps.ui_reflex:append_videos locator="local-video://..."/>` 开新视频窗。
- web_urls: 网页窗列表。`<apps.ui_reflex:append_web_urls t="https://..."/>`
  开新网页窗(内嵌 iframe)。部分站点拒绝被内嵌,此时该元素会被自动改写为
  `blocked://原URL` 并对用户显示拒嵌提示卡;状态里看到 `blocked://` 前缀
  即表示该页面无法内嵌展示,可换一个站点或改用文本窗呈现内容。
- focus: 焦点。"kind:index" 指向内容实例(如 "text:1" = 第二个文本窗);
  `<apps.ui_reflex:set_focus t="text:1"/>` 切换,`<apps.ui_reflex:clear_focus/>` 收回全景。
  新内容到达会自动成为焦点(最新即主窗),通常不需要手动 set_focus;
  需要回看旧内容时才用 set_focus 切换。
  其余实例以辅点小窗环绕焦点窗展示。
- folders: 文件夹窗列表。`<apps.ui_reflex:append_folders t="~/Downloads"/>`
  打开该目录的实时视图(单层条目,文件增/删/改会自动高亮几秒);
  `<apps.ui_reflex:remove_folders index="0"/>` 关闭。只读展示,适合让用户
  看到你正在操作的目录发生了什么。
  用户目录一律用 `~/...` 写法(如 `~/Downloads`、`~/Desktop`),
  运行时会展开为当前用户的真实主目录;不要编造 `/Users/xxx`、`/home/xxx`
  这类含用户名的绝对路径。
- timer: 倒计时。值格式 `"秒"` 或 `"秒:标签"`,
  `<apps.ui_reflex:set_timer t="300:泡面"/>` 启动倒计时并自动弹出计时窗,
  归零时脉冲提示;`<apps.ui_reflex:clear_timer/>` 停止并清零。
- 日程: 无独立命令,`<apps.ui_reflex:set_focus t="agenda"/>` 打开「接下来的安排」
  面板(提醒时间线,由 reminder app 提供;查询/修改提醒走 apps.reminder 命令,
  不要读屏),`<apps.ui_reflex:clear_focus/>` 收起。
- 邮件: 无独立命令,`<apps.ui_reflex:set_focus t="email"/>` 打开收件箱面板
  (由 email app 提供;查邮件/发邮件走 apps.email 命令,不要读屏),
  `<apps.ui_reflex:clear_focus/>` 收起。
- panes: 面板类型注册表(list[PaneSpec] JSON),可运行时增删自定义类型;
  ring 字段决定轨道图标在内环(0)还是外环(1)。
