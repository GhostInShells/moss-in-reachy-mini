"""HomeLayout 纯离线单测 —— 不起 app、不碰网络。

覆盖四块：
1. 组件树能编译（create() 会展开全部 Var 表达式，编译错误在这里暴露）
2. build() 按字段注解生成的事件处理器齐全（AI 命令面的 State 侧影子）
3. 「内容冒头 + 焦点修复」协议 hook 的纯逻辑（鸭子类型伪 state，不依赖 Reflex 运行时）
4. 映射表 / 默认 pane 一致性
"""

import asyncio

from viewkit.layouts.home import (
    CONTENT_FIELD_PANES,
    DEFAULT_PANES,
    PANE_CONTENT_FIELDS,
    HomeLayout,
    PaneSpec,
)
from viewkit.runtime.event_generator import build


# ── 1. 组件树编译 ──

def test_create_component():
    comp = HomeLayout.create()
    assert comp is not None
    assert HomeLayout.name() == "home"


# ── 2. build() 生成的命令面（State 侧 setattr 副作用）──

def test_build_registers_handlers():
    comp = HomeLayout.create()
    state_cls = comp.State
    commands = build("home", state_cls, HomeLayout, asyncio.Queue())
    for handler in [
        # focus: str
        "set_focus", "clear_focus",
        # texts: list[str] — 每个元素一个文本窗
        "append_texts", "stream_texts", "pop_texts", "clear_texts", "remove_texts",
        # web_urls: list[str]
        "append_web_urls", "stream_web_urls", "pop_web_urls", "clear_web_urls", "remove_web_urls",
        # panes: list[PaneSpec] — 动态图标集的增删改
        "append_panes", "update_panes", "pop_panes", "clear_panes", "remove_panes",
        # images: list[Image.Image]
        "append_images", "pop_images", "clear_images", "remove_images",
        # videos: list[VideoLocator]
        "append_videos", "pop_videos", "clear_videos", "remove_videos",
    ]:
        assert hasattr(state_cls, handler), f"missing handler: {handler}"


def test_orb_mood_hidden_from_ai():
    """orb_mood 在 OrbMoodMixin 里，不进 HomeLayout annotations：
    不生成 AI 命令、不进快照扫描，但仍是可渲染的 state var。"""
    comp = HomeLayout.create()
    state_cls = comp.State
    assert "orb_mood" not in HomeLayout.__annotations__
    assert "orb_mood" not in state_cls.__annotations__
    assert "orb_mood" in state_cls.vars  # 前端渲染仍可用
    state = build("home", state_cls, HomeLayout, asyncio.Queue())
    assert not hasattr(state_cls, "set_orb_mood")
    assert not hasattr(state_cls, "stream_orb_mood")


# ── 3. 冒头 + 焦点修复 hook（纯逻辑）──

class FakeState:
    """鸭子类型伪 state：借用 HomeLayout 的 hook 函数体，跳过 Reflex 机制。"""

    _on_content_event = HomeLayout._on_content_event
    _parse_focus = HomeLayout._parse_focus

    def __init__(self, focus="", texts=(), images=(), videos=(), web_urls=()):
        self.focus = focus
        self.texts = list(texts)
        self.images = list(images)
        self.videos = list(videos)
        self.web_urls = list(web_urls)


def test_content_arrival_promotes_latest_when_idle():
    st = FakeState(texts=["a", "b"])
    assert st._on_content_event("texts") == {"focus": "text:1"}
    assert st.focus == "text:1"


def test_no_promote_when_already_focused():
    st = FakeState(focus="image:0", images=[object()], texts=["hello"])
    assert st._on_content_event("texts") is None
    assert st.focus == "image:0"


def test_no_promote_on_empty_content():
    # clear / pop 之后字段为空，不应冒头
    st = FakeState()
    assert st._on_content_event("texts") is None
    assert st.focus == ""


def test_non_content_field_is_ignored():
    st = FakeState(texts=["hello"])
    for field in ("focus", "orb_mood", "panes", "unknown"):
        assert st._on_content_event(field) is None
    assert st.focus == ""


def test_images_videos_web_promote():
    st = FakeState(images=[object()])
    assert st._on_content_event("images") == {"focus": "image:0"}

    st2 = FakeState(videos=["http://127.0.0.1:20880/resources/x/v.mp4"])
    assert st2._on_content_event("videos") == {"focus": "video:0"}

    st3 = FakeState(web_urls=["https://example.com"])
    assert st3._on_content_event("web_urls") == {"focus": "web:0"}


def test_focus_repair_clamps_dangling_index():
    # 焦点 text:2 被删（remove/pop 后只剩 2 个）→ 钳到 text:1
    st = FakeState(focus="text:2", texts=["a", "b"])
    assert st._on_content_event("texts") == {"focus": "text:1"}
    assert st.focus == "text:1"


def test_focus_repair_clears_when_kind_empty():
    # 同类清空 → 回全景
    st = FakeState(focus="text:0", texts=[])
    assert st._on_content_event("texts") == {"focus": ""}
    assert st.focus == ""


def test_focus_repair_ignores_other_kind():
    # 删的是别的类型，焦点不动
    st = FakeState(focus="image:0", images=[object()], texts=[])
    assert st._on_content_event("texts") is None
    assert st.focus == "image:0"


def test_focus_valid_index_untouched():
    # 焦点索引仍有效 → 不修复（避免焦点被更新事件抢走）
    st = FakeState(focus="text:0", texts=["a", "b"])
    assert st._on_content_event("texts") is None
    assert st.focus == "text:0"


def test_bare_focus_untouched_by_content():
    # 裸 id 焦点（空窗/自定义 shell pane）不被同类内容事件劫持…
    st = FakeState(focus="calendar", texts=["a"])
    assert st._on_content_event("texts") is None
    assert st.focus == "calendar"


def test_bare_content_focus_repair():
    # …但裸内容类型焦点（text 空窗）在 _parse_focus 下 index=-1，永远有效，不修复
    st = FakeState(focus="text", texts=["a"])
    assert st._on_content_event("texts") is None
    assert st.focus == "text"


# ── 4. 映射表一致性 ──

def test_content_map_consistency():
    annotations = HomeLayout.__annotations__
    for field in PANE_CONTENT_FIELDS.values():
        assert field in annotations, f"{field} not a HomeLayout field"
    default_ids = {p.id for p in DEFAULT_PANES}
    assert set(PANE_CONTENT_FIELDS) <= default_ids
    assert CONTENT_FIELD_PANES == {v: k for k, v in PANE_CONTENT_FIELDS.items()}


def test_default_panes_have_builtin_renderers():
    # 四个默认 pane 的 kind 均有内置渲染分支（_focus_window 的 rx.match 四臂）
    assert [p.kind for p in DEFAULT_PANES] == ["text", "image", "video", "web"]


def test_default_pane_rings():
    # 网页在外环，其余在内环
    assert {p.id: p.ring for p in DEFAULT_PANES} == {
        "text": 0, "image": 0, "video": 0, "web": 1,
    }


def test_pane_spec_defaults():
    p = PaneSpec(id="calendar", label="日历")
    assert p.kind == "shell"
    assert p.icon == "·"
    assert p.ring == 0
