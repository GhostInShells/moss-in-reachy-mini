"""Home 组件构建器 —— 顶栏、轨道、毛玻璃窗、焦点区、辅点卡。

全部是接收 layout state 类(cls)的纯构建函数,自身不持有状态。
"""

import reflex as rx

from viewkit.layouts.home.panes import (
    GLYPH_CLOSE,
    GLYPH_EXPAND,
    GLYPH_IMAGE,
    GLYPH_SHRINK,
    GLYPH_TEXT,
    GLYPH_VIDEO,
    GLYPH_WEB,
)


def pane_glyph(pane) -> rx.Component:
    return rx.match(
        pane.kind,
        ("text", rx.html(GLYPH_TEXT)),
        ("image", rx.html(GLYPH_IMAGE)),
        ("video", rx.html(GLYPH_VIDEO)),
        ("web", rx.html(GLYPH_WEB)),
        rx.text(pane.icon),
    )


def topbar(cls) -> rx.Component:
    return rx.hstack(
        rx.text("MOSS · HOME", class_name="home-eyebrow"),
        rx.spacer(),
        rx.box(id="home-mood-dot", class_name="home-mood-dot"),
        rx.text(cls.orb_mood, class_name="home-mood-text"),
        class_name="home-topbar",
        align="center",
    )


def orbit(cls) -> rx.Component:
    """全景模式:pane 沿三维倾斜轨道环绕心核,位置/深度由 JS 每帧计算。"""
    return rx.box(
        rx.foreach(cls.chips_view, lambda chip: _orbit_chip(cls, chip)),
        id="home-orbit",
        class_name="home-orbit",
    )


def _orbit_chip(cls, chip) -> rx.Component:
    """icon-only 轨道图标:悬停浮出标签,角标显示实例数量,点击聚焦最新实例。"""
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
        on_click=cls.open_pane(chip.id),
    )


def _glass_window(cls, body: rx.Component) -> rx.Component:
    """毛玻璃焦点窗口:无标题栏,内容最大化,收起/关闭按钮悬浮于右上角。"""
    return rx.box(
        rx.hstack(
            rx.box(
                rx.html(GLYPH_SHRINK),
                class_name="win-shrink",
                on_click=cls.shrink,
            ),
            rx.box(
                rx.html(GLYPH_CLOSE),
                class_name="win-shrink",
                on_click=cls.close_focus,
            ),
            class_name="win-actions",
            spacing="1",
        ),
        rx.box(body, class_name="win-body"),
        class_name="glass-win focus-win win-pop",
    )


def _text_body(cls) -> rx.Component:
    return rx.box(
        rx.cond(
            cls.focus_text != "",
            rx.markdown(cls.focus_text, class_name="home-prose"),
            rx.text("等待内容……", class_name="win-empty"),
        ),
        class_name="text-scroll",
    )


def _image_body(cls) -> rx.Component:
    return rx.cond(
        (cls.focus_index >= 0) & (cls.focus_index < cls.images.length()),
        rx.image(src=cls.images[cls.focus_index], class_name="focus-image"),
        rx.text("等待图片……", class_name="win-empty"),
    )


def _video_body(cls) -> rx.Component:
    return rx.cond(
        cls.focus_video != "",
        rx.box(
            rx.video(
                src=cls.focus_video,
                controls=True,
                width="100%",
                height="100%",
            ),
            class_name="focus-video",
        ),
        rx.text("等待视频……", class_name="win-empty"),
    )


def _web_body(cls) -> rx.Component:
    return rx.cond(
        cls.focus_web != "",
        rx.box(
            rx.el.iframe(src=cls.focus_web, class_name="focus-iframe"),
            _web_loading(with_text=True),
            class_name="focus-web",
        ),
        rx.text("等待网址……", class_name="win-empty"),
    )


def _web_loading(with_text: bool = False) -> rx.Component:
    """iframe 加载覆盖层:页面 load 前遮住白屏/渐进渲染,JS 侧 load 后淡出。"""
    children = [rx.box(class_name="web-loading-ring")]
    if with_text:
        children.append(rx.text("页面加载中", class_name="web-loading-text"))
    return rx.box(*children, class_name="web-loading")


def _focus_window(cls) -> rx.Component:
    return rx.match(
        cls.focus_kind,
        ("text", _glass_window(cls, _text_body(cls))),
        ("image", _glass_window(cls, _image_body(cls))),
        ("video", _glass_window(cls, _video_body(cls))),
        ("web", _glass_window(cls, _web_body(cls))),
        # 未知 pane(运行时新增):通用壳窗口
        _glass_window(
            cls,
            rx.text("此面板暂无渲染器", class_name="win-empty"),
        ),
    )


def _aux_card(cls, item) -> rx.Component:
    """辅点小窗:一个非焦点内容实例。外层槽由 JS 定位,内层卡做入场动画。"""
    return rx.box(
        rx.box(
            rx.hstack(
                rx.box(pane_glyph(item), class_name="aux-glyph"),
                rx.text(item.label, class_name="aux-title"),
                rx.spacer(),
                rx.box(
                    rx.html(GLYPH_CLOSE),
                    class_name="aux-close",
                    on_click=cls.close_instance(item.field, item.index).stop_propagation,
                ),
                rx.box(rx.html(GLYPH_EXPAND), class_name="aux-expand"),
                class_name="aux-head",
                align="center",
            ),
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
                        "video",
                        rx.hstack(
                            rx.box(rx.html(GLYPH_VIDEO), class_name="aux-video-glyph"),
                            rx.text("视频就绪 · 点击展开", class_name="aux-hint"),
                            align="center",
                            spacing="2",
                        ),
                    ),
                    (
                        "web",
                        rx.box(
                            rx.box(
                                rx.el.iframe(src=cls.web_urls[item.index], class_name="aux-iframe"),
                                _web_loading(),
                                class_name="aux-web",
                            ),
                            rx.text(cls.web_urls[item.index], class_name="aux-hint aux-url"),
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
        custom_attrs={"data-pane": item.id},
    )


def focus_area(cls) -> rx.Component:
    return rx.box(
        rx.box(_focus_window(cls), class_name="focus-slot"),
        rx.box(
            rx.foreach(cls.aux_panes, lambda item: _aux_card(cls, item)),
            id="home-aux",
            class_name="home-aux-layer",
        ),
        class_name="home-focus-area",
    )
