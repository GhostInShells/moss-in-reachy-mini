"""Home 组件构建器 —— 顶栏、轨道、毛玻璃窗、焦点区、辅点卡。

全部是接收 layout state 类(cls)的纯构建函数,自身不持有状态。
"""

import reflex as rx

from viewkit.layouts.home.panes import (
    GLYPH_AGENDA,
    GLYPH_CHART,
    GLYPH_DIAGRAM,
    GLYPH_EMAIL,
    GLYPH_FILE,
    GLYPH_FOLDER,
    GLYPH_GENIMG,
    GLYPH_IMAGE,
    GLYPH_NOTE,
    GLYPH_TEXT,
    GLYPH_TIMER,
    GLYPH_VIDEO,
    GLYPH_WEB,
)


def _panel_glyph(pane_id) -> rx.Component:
    """panel 类 pane 的字形按 id 二级分发(kind 相同,只差字形)。"""
    return rx.match(
        pane_id,
        ("agenda", rx.html(GLYPH_AGENDA)),
        ("email", rx.html(GLYPH_EMAIL)),
        ("genimg", rx.html(GLYPH_GENIMG)),
        rx.html(GLYPH_WEB),
    )


def pane_glyph(pane) -> rx.Component:
    return rx.match(
        pane.kind,
        ("text", rx.html(GLYPH_TEXT)),
        ("image", rx.html(GLYPH_IMAGE)),
        ("diagram", rx.html(GLYPH_DIAGRAM)),
        ("chart", rx.html(GLYPH_CHART)),
        ("video", rx.html(GLYPH_VIDEO)),
        ("web", rx.html(GLYPH_WEB)),
        ("folder", rx.html(GLYPH_FOLDER)),
        ("panel", _panel_glyph(pane.id)),
        ("timer", rx.html(GLYPH_TIMER)),
        ("note", rx.html(GLYPH_NOTE)),
        rx.text(pane.icon),
    )


def topbar(cls) -> rx.Component:
    return rx.vstack(
        rx.hstack(
            rx.text("MOSS · HOME", class_name="home-eyebrow"),
            rx.text("", id="home-clock", class_name="home-clock"),
            rx.spacer(),
            align="center",
        ),
        rx.hstack(
            rx.box(id="home-mood-dot", class_name="home-mood-dot"),
            rx.text(cls.orb_mood, class_name="home-mood-text"),
            rx.spacer(),
            align="center",
        ),
        class_name="home-topbar",
        spacing="1",
    )


def orbit(cls) -> rx.Component:
    """全景模式:pane 沿三维倾斜轨道环绕心核,位置/深度由 JS 每帧计算。"""
    return rx.box(
        rx.foreach(cls.chips_view, lambda chip: _orbit_chip(cls, chip)),
        id="home-orbit",
        class_name="home-orbit",
    )


def _orbit_chip(cls, chip) -> rx.Component:
    """icon-only 轨道图标:悬停浮出标签,角标显示实例数量;聚焦走 AI 命令。"""
    return rx.box(
        rx.box(
            rx.box(pane_glyph(chip), class_name="chip-glyph"),
            rx.cond(
                chip.count > 0,
                rx.text(chip.count, class_name="chip-count"),
            ),
            class_name="chip-disc",
        ),
        rx.text(chip.label, class_name="chip-hover-label"),
        class_name="orbit-chip",
        custom_attrs={"data-ring": chip.ring.to_string(), "data-pane": chip.id},
    )


def _glass_window(body: rx.Component) -> rx.Component:
    """毛玻璃焦点窗口:无标题栏无按钮,内容最大化,收起/关闭由 AI 命令驱动。"""
    return rx.box(
        rx.box(body, class_name="win-body"),
        class_name="glass-win focus-win win-pop",
    )


def _text_body(cls, item) -> rx.Component:
    return rx.box(
        rx.cond(
            cls.texts[item.index] != "",
            rx.markdown(cls.texts[item.index], class_name="home-prose"),
            rx.text("等待内容……", class_name="win-empty"),
        ),
        class_name="text-scroll",
    )


def _image_body(cls, item) -> rx.Component:
    return rx.image(src=cls.images[item.index], class_name="focus-image")


def _diagram_body(cls, item) -> rx.Component:
    """结构图窗:源码藏在 data-diagram-src,orb.js tickDiagram 乐观重渲染
    (debounce 重 parse,parse 失败保留上一帧合法 SVG)。"""
    return rx.box(
        rx.box(class_name="diagram-svg"),
        class_name="diagram-scroll",
        custom_attrs={"data-diagram-src": cls.diagrams[item.index]},
    )


def _chart_body(cls, item) -> rx.Component:
    """数据图窗:ECharts option(dict,绑定时 to_string() 序列化为 JSON)藏在
    data-chart-spec,orb.js tickChart 幂等 init/setOption,入场动画即流感。"""
    return rx.box(
        class_name="chart-body",
        custom_attrs={"data-chart-spec": cls.charts[item.index].to_string()},
    )


def _video_body(cls, item) -> rx.Component:
    return rx.box(
        rx.video(
            src=cls.videos[item.index],
            playing=True,
            loop=True,
            controls=True,
            width="100%",
            height="100%",
        ),
        class_name="focus-video",
    )


def _web_body(cls, item) -> rx.Component:
    """舞台网页格:只渲染空座位,真 iframe 住在常驻层(web_layer),
    由 orb.js 每帧贴到座位几何上——切焦点只是座位换位置,iframe 永不重载。"""
    return rx.cond(
        item.blocked,
        _web_blocked_card(item.url),
        rx.box(
            class_name="focus-web web-seat",
            custom_attrs={
                "data-web-seat": item.index.to_string(),
                "data-seat-mode": "focus",
            },
        ),
    )


def _web_blocked_card(url) -> rx.Component:
    """拒嵌降级卡:站点通过 X-Frame-Options / CSP frame-ancestors 拒绝内嵌时的占位。"""
    return rx.box(
        rx.box(rx.html(GLYPH_WEB), class_name="web-blocked-glyph"),
        rx.text("该站点拒绝被内嵌展示", class_name="web-blocked-title"),
        rx.text(url, class_name="web-blocked-url"),
        rx.link("在浏览器中打开 ↗", href=url, is_external=True, class_name="web-blocked-link"),
        class_name="web-blocked",
    )


def _web_loading(with_text: bool = False) -> rx.Component:
    """iframe 加载覆盖层:页面 load 前遮住白屏/渐进渲染,JS 侧 load 后淡出。"""
    children = [rx.box(class_name="web-loading-ring")]
    if with_text:
        children.append(rx.text("页面加载中", class_name="web-loading-text"))
    return rx.box(*children, class_name="web-loading")


def _web_frame(slot) -> rx.Component:
    """常驻层里的一个 iframe 容器:src 恒为真实 URL,永不因焦点切换变化。"""
    return rx.box(
        rx.el.iframe(src=slot.url, class_name="wf-iframe"),
        _web_loading(with_text=True),
        class_name="web-frame",
        custom_attrs={"data-web-index": slot.index.to_string()},
    )


def web_layer(cls) -> rx.Component:
    """常驻 web iframe 层:与焦点/全景无关地一直挂载。

    iframe 重载只有两个浏览器级触发点——卸载与换父。此层保证两者都不发生:
    焦点窗/辅点卡只渲染空座位([data-web-seat]),orb.js 每帧把容器
    translate/resize 到座位几何;找不到座位(全景/拒嵌/隐藏)则 visibility 隐藏。
    """
    return rx.box(
        rx.foreach(cls.web_slots, _web_frame),
        id="home-web-layer",
        class_name="home-web-layer",
    )


def _folder_tile(entry) -> rx.Component:
    return rx.box(
        rx.box(
            rx.cond(entry.is_dir, rx.html(GLYPH_FOLDER), rx.html(GLYPH_FILE)),
            class_name=rx.cond(entry.is_dir, "ft-glyph ft-dir", "ft-glyph"),
        ),
        rx.text(entry.name, class_name="ft-name"),
        rx.cond(entry.size != "", rx.text(entry.size, class_name="ft-size")),
        class_name="folder-tile fe-" + entry.status,
    )


def _folder_body(cls, item) -> rx.Component:
    """只读目录图标网格:条目状态(增/删/改)由 CSS 类可视化,列表不可交互。"""
    return rx.box(
        rx.hstack(
            rx.box(rx.html(GLYPH_FOLDER), class_name="folder-head-glyph"),
            rx.text(item.folder_path, class_name="folder-path"),
            class_name="folder-head",
            align="center",
        ),
        rx.cond(
            item.folder_missing,
            rx.text("路径不存在", class_name="win-empty"),
            rx.box(
                rx.foreach(item.folder_entries, _folder_tile),
                class_name="folder-scroll",
            ),
        ),
        class_name="folder-body",
    )


def _panel_offline_card(item) -> rx.Component:
    """面板离线降级卡:owner app 未运行时替代 iframe(orb.js tickPanel 探活切换)。"""
    return rx.box(
        rx.box(_panel_glyph(item.id), class_name="web-blocked-glyph"),
        rx.text("面板离线", class_name="web-blocked-title"),
        rx.text("app 未运行", class_name="web-blocked-url"),
        class_name="web-blocked panel-offline-card",
    )


def _panel_body(cls, item) -> rx.Component:
    """通用面板窗:app 自带页面直接 iframe 内嵌(App 自带面板范式,agenda/email 共用)。
    只读展示,宿主侧 pointer-events 拒交互;离线态由 tickPanel 客户端探活驱动。"""
    return rx.box(
        rx.el.iframe(src=item.url, class_name="panel-iframe"),
        _panel_offline_card(item),
        class_name="focus-panel",
        custom_attrs={"data-panel-url": item.url},
    )


def _timer_body(cls) -> rx.Component:
    # JS 驱动(deadline 制走字):data-timer 桥值变化时重置,归零脉冲。
    # 显示元素用 data 属性寻址(非 id):焦点窗与辅点卡都可承载,tickTimer 全量刷。
    return rx.box(
        rx.text("--:--", class_name="timer-display", custom_attrs={"data-timer-display": "1"}),
        rx.text("", class_name="timer-label", custom_attrs={"data-timer-label": "1"}),
        class_name="focus-timer",
    )


def _stage_cell(cls, item) -> rx.Component:
    """一个舞台格:StageItem 驱动的毛玻璃窗(单窗独占、2~4 窗平铺共用同款格)。"""
    return rx.box(
        _glass_window(
            rx.match(
                item.kind,
                ("text", _text_body(cls, item)),
                ("image", _image_body(cls, item)),
                ("diagram", _diagram_body(cls, item)),
                ("chart", _chart_body(cls, item)),
                ("video", _video_body(cls, item)),
                ("web", _web_body(cls, item)),
                ("folder", _folder_body(cls, item)),
                ("panel", _panel_body(cls, item)),
                ("timer", _timer_body(cls)),
                # 未知 pane(运行时新增):通用壳窗口
                rx.text("此面板暂无渲染器", class_name="win-empty"),
            )
        ),
        class_name="stage-cell",
        custom_attrs={"data-stage-kind": item.kind, "data-pane": item.id},
    )


def _aux_card(cls, item) -> rx.Component:
    """辅点小窗:一个非焦点内容实例,纯内容无头部——点击聚焦,关闭由 AI 命令驱动。
    外层槽由 JS 定位,内层卡做入场动画。"""
    return rx.box(
        rx.box(
            rx.box(
                rx.match(
                    item.kind,
                    (
                        "text",
                        rx.box(
                            rx.markdown(cls.texts[item.index], class_name="aux-prose"),
                            class_name="aux-clamp",
                        ),
                    ),
                    (
                        "image",
                        rx.image(src=cls.images[item.index], class_name="aux-thumb"),
                    ),
                    (
                        "diagram",
                        # 辅点也走同一套 tickDiagram 渲染,尺寸由 CSS clamp
                        rx.box(
                            rx.box(class_name="diagram-svg"),
                            class_name="aux-diagram",
                            custom_attrs={"data-diagram-src": cls.diagrams[item.index]},
                        ),
                    ),
                    (
                        "chart",
                        rx.box(
                            class_name="aux-chart chart-body",
                            custom_attrs={"data-chart-spec": cls.charts[item.index].to_string()},
                        ),
                    ),
                    (
                        "video",
                        # 内容即界面:辅点直接播放静音预览(pointer-events 关掉,
                        # 点击落在卡片上触发聚焦),聚焦后主窗有声播放
                        rx.box(
                            rx.video(
                                src=cls.videos[item.index],
                                playing=True,
                                muted=True,
                                loop=True,
                                controls=False,
                                width="100%",
                                height="100%",
                            ),
                            class_name="aux-video",
                        ),
                    ),
                    (
                        "web",
                        rx.box(
                            rx.cond(
                                item.blocked,
                                rx.hstack(
                                    rx.box(rx.html(GLYPH_WEB), class_name="aux-blocked-glyph"),
                                    rx.text("站点拒绝内嵌 · 点击展开", class_name="aux-hint"),
                                    align="center",
                                    spacing="2",
                                ),
                                rx.box(
                                    class_name="aux-web web-seat",
                                    custom_attrs={
                                        "data-web-seat": item.index.to_string(),
                                        "data-seat-mode": "aux",
                                    },
                                ),
                            ),
                            rx.text(item.url, class_name="aux-hint aux-url"),
                        ),
                    ),
                    (
                        "folder",
                        rx.box(
                            rx.hstack(
                                rx.box(rx.html(GLYPH_FOLDER), class_name="folder-head-glyph"),
                                rx.text(item.folder_path, class_name="folder-path"),
                                align="center",
                                spacing="2",
                            ),
                            rx.cond(
                                item.folder_missing,
                                rx.text("路径不存在", class_name="aux-hint"),
                                rx.box(
                                    rx.foreach(item.folder_entries, _folder_tile),
                                    class_name="aux-folder-grid",
                                ),
                            ),
                        ),
                    ),
                    (
                        "timer",
                        rx.box(
                            rx.text(
                                "--:--",
                                class_name="timer-display",
                                custom_attrs={"data-timer-display": "1"},
                            ),
                            rx.text(
                                "",
                                class_name="timer-label",
                                custom_attrs={"data-timer-label": "1"},
                            ),
                            class_name="aux-timer",
                        ),
                    ),
                    (
                        "panel",
                        # 浮卡面板:与舞台格同一套 iframe + 离线卡结构(tickPanel
                        # 按 data-panel-url 探活),尺寸由 aux-panel 收敛到卡片内
                        rx.box(
                            rx.el.iframe(src=item.url, class_name="panel-iframe"),
                            _panel_offline_card(item),
                            class_name="focus-panel aux-panel",
                            custom_attrs={"data-panel-url": item.url},
                        ),
                    ),
                    (
                        "note",
                        rx.text(
                            cls.notes[item.index].text,
                            class_name=rx.match(
                                cls.notes[item.index].size,
                                ("sm", "note-text note-sm"),
                                ("md", "note-text"),
                                ("lg", "note-text note-lg"),
                                ("xl", "note-text note-xl"),
                                "note-text",
                            ),
                            font_weight=rx.cond(
                                cls.notes[item.index].bold, "700", "400"
                            ),
                            font_style=rx.cond(
                                cls.notes[item.index].italic, "italic", "normal"
                            ),
                        ),
                    ),
                    rx.text("·", class_name="aux-hint"),
                ),
                class_name="aux-body",
            ),
            class_name="glass-win aux-card win-enter",
            on_click=cls.open_instance(item.id),
        ),
        class_name="aux-slot",
        custom_attrs={"data-pane": item.id, "data-kind": item.kind},
    )


def focus_area(cls) -> rx.Component:
    return rx.box(
        rx.box(
            rx.foreach(cls.stage_panes, lambda item: _stage_cell(cls, item)),
            class_name="focus-slot",
            custom_attrs={
                "data-stage-count": cls.stage_count.to_string(),
                "data-has-aux": cls.has_aux,
            },
        ),
        rx.box(
            # 浮卡在前:占稳槽位 0(右上),卫星增减不挪它(空间记忆)
            rx.foreach(cls.float_panes, lambda item: _aux_card(cls, item)),
            rx.cond(
                cls.stage_count > 0,
                rx.fragment(
                    rx.foreach(cls.aux_panes, lambda item: _aux_card(cls, item)),
                ),
            ),
            id="home-aux",
            class_name="home-aux-layer",
        ),
        class_name="home-focus-area",
    )


def headline_layer(cls) -> rx.Component:
    """影院大字覆盖层:最新一行为主角,旧行按 dock 退居屏缘小字。

    两种姿态按舞台状态自动切换(AI 无须干预,永不遮挡在展内容):
    - 影院模式(舞台空):hero 居中巨字 + 暗场 veil,整屏压场;
    - 字幕条模式(舞台有内容):veil 隐去,全部行缩为屏底字幕,
      其他内容的布局一个像素都不动(本层是纯覆盖,不进体量三级制)。
    退居动画靠 top/font-size 的 CSS transition(元素不换父不重挂)。
    """

    def line(item, i) -> rx.Component:
        is_hero = (i + 1) == cls.headlines.length()
        return rx.text(
            item.text,
            class_name=rx.cond(is_hero, "hl-line hl-hero", "hl-line hl-docked"),
            style={
                "top": rx.cond(
                    cls.stage_count > 0,
                    # 字幕条模式:hero 贴屏底,旧行以更小字号叠在其上方
                    rx.cond(
                        is_hero,
                        "93%",
                        "calc(88% - " + i.to_string() + " * 3vh)",
                    ),
                    # 影院模式:hero 居中,旧行按 dock 退居上/下缘
                    rx.cond(
                        is_hero,
                        "50%",
                        rx.cond(
                            item.dock == "bottom",
                            "calc(94% - " + i.to_string() + " * 4.5vh)",
                            "calc(6% + " + i.to_string() + " * 4.5vh)",
                        ),
                    ),
                ),
            },
        )

    return rx.cond(
        cls.headlines.length() > 0,
        rx.box(
            rx.box(class_name="hl-veil"),
            rx.foreach(cls.headlines, line),
            class_name=rx.cond(
                cls.stage_count > 0,
                "home-headlines hl-mode-sub",
                "home-headlines hl-mode-cinema",
            ),
        ),
    )
