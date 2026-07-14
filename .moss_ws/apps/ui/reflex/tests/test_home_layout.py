"""HomeLayout 纯离线单测 —— 不起 app、不碰网络。

覆盖四块：
1. 组件树能编译（create() 会展开全部 Var 表达式，编译错误在这里暴露）
2. build() 按字段注解生成的事件处理器齐全（AI 命令面的 State 侧影子）
3. 「内容冒头 + 焦点修复」协议 hook 的纯逻辑（鸭子类型伪 state，不依赖 Reflex 运行时）
4. 映射表 / 默认 pane 一致性
"""

import asyncio
import os

from viewkit.events import AppendEvent, ClearEvent, RemoveEvent, SetEvent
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
        # folders: list[str] — 每个元素一个文件夹实时视图窗
        "append_folders", "stream_folders", "pop_folders", "clear_folders", "remove_folders",
        # timer: str — 倒计时 "秒[:标签]"
        "set_timer", "stream_timer", "clear_timer",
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


def test_folder_views_hidden_from_ai():
    """folder_views 在 FolderViewMixin 里 —— 与 orb_mood 同款 AI 隐身：
    AI 面只有路径列表 folders，条目视图不生成命令、不进快照。"""
    comp = HomeLayout.create()
    state_cls = comp.State
    assert "folder_views" not in HomeLayout.__annotations__
    assert "folder_views" not in state_cls.__annotations__
    assert "folder_views" in state_cls.vars  # 前端渲染仍可用
    build("home", state_cls, HomeLayout, asyncio.Queue())
    assert not hasattr(state_cls, "set_folder_views")
    assert not hasattr(state_cls, "clear_folder_views")


# ── 3. 冒头 + 焦点修复联动（纯逻辑）──

class FakeState:
    """鸭子类型伪 state：借用 HomeLayout 的联动函数体，跳过 Reflex 机制。

    只借 _sync_focus（apply_event 覆写中 super() 之后的联动部分），
    通用 reducer 由 LayoutMixin 单独测试/由集成路径覆盖。
    """

    _sync_focus = HomeLayout._sync_focus
    _parse_focus = HomeLayout._parse_focus
    _aux_panes = HomeLayout._aux_panes
    _promote_aux = HomeLayout._promote_aux
    _sync_folder_views = HomeLayout._sync_folder_views
    _web_slots = HomeLayout._web_slots
    on_poll = HomeLayout.on_poll

    def __init__(self, focus="", texts=(), images=(), videos=(), web_urls=(),
                 folders=(), timer="", panes=DEFAULT_PANES):
        self.focus = focus
        self.texts = list(texts)
        self.images = list(images)
        self.videos = list(videos)
        self.web_urls = list(web_urls)
        self.folders = list(folders)
        self.timer = timer
        self.panes = list(panes)
        self.folder_views = {}


def test_content_arrival_promotes_latest_when_idle():
    st = FakeState(texts=["a", "b"])
    st._sync_focus(SetEvent(field="texts", data="b"))
    assert st.focus == "text:1"


def test_no_promote_when_already_focused():
    # 非 Append 事件（remove/pop/set 等）不抢焦点
    st = FakeState(focus="image:0", images=[object()], texts=["hello"])
    st._sync_focus(SetEvent(field="texts", data="hello"))
    assert st.focus == "image:0"


def test_append_steals_focus():
    # 新内容到达（Append）：最新即主窗，无论当前焦点在哪
    st = FakeState(focus="image:0", images=[object()], texts=["a", "b"])
    st._sync_focus(AppendEvent(field="texts", data="b"))
    assert st.focus == "text:1"


def test_append_noop_when_already_on_latest():
    st = FakeState(focus="text:1", texts=["a", "b"])
    st._sync_focus(AppendEvent(field="texts", data="b"))
    assert st.focus == "text:1"


def test_no_promote_on_empty_content():
    # clear / pop 之后字段为空，不应冒头
    st = FakeState()
    st._sync_focus(ClearEvent(field="texts"))
    assert st.focus == ""


def test_non_content_field_is_ignored():
    st = FakeState(texts=["hello"])
    for field in ("focus", "orb_mood", "panes", "unknown"):
        st._sync_focus(SetEvent(field=field, data="x"))
    assert st.focus == ""


def test_images_videos_web_promote():
    st = FakeState(images=[object()])
    st._sync_focus(SetEvent(field="images", data=None))
    assert st.focus == "image:0"

    st2 = FakeState(videos=["http://127.0.0.1:20880/resources/x/v.mp4"])
    st2._sync_focus(SetEvent(field="videos", data=""))
    assert st2.focus == "video:0"

    st3 = FakeState(web_urls=["https://example.com"])
    st3._sync_focus(SetEvent(field="web_urls", data=""))
    assert st3.focus == "web:0"


def test_focus_repair_clamps_dangling_index():
    # 焦点 text:2 被删（remove/pop 后只剩 2 个）→ 钳到 text:1
    st = FakeState(focus="text:2", texts=["a", "b"])
    st._sync_focus(RemoveEvent(field="texts", index=2))
    assert st.focus == "text:1"


def test_focus_repair_clears_when_kind_empty():
    # 同类清空且无任何辅点 → 回全景
    st = FakeState(focus="text:0", texts=[])
    st._sync_focus(ClearEvent(field="texts"))
    assert st.focus == ""


# ── 3.45 末位晋升(主窗被关不塌方,辅点顶上)──

def test_close_focus_promotes_last_aux():
    # 关掉主窗(web 清空),timer 在辅点 → 晋升 timer 当新主窗
    st = FakeState(focus="web:0", web_urls=[], timer="60")
    st._sync_focus(RemoveEvent(field="web_urls", index=0))
    assert st.focus == "timer"


def test_close_focus_promotes_across_kinds():
    # 无 timer:晋升 aux_panes 末位(按类型推导序,folder 排最后)
    st = FakeState(focus="web:0", web_urls=[], texts=["a"], folders=["/tmp"])
    st._sync_focus(RemoveEvent(field="web_urls", index=0))
    assert st.focus == "folder:0"


def test_promote_aux_empty_returns_panorama():
    st = FakeState(focus="web:0", web_urls=[])
    assert st._promote_aux() == ""


def test_focus_repair_ignores_other_kind():
    # 删的是别的类型，焦点不动
    st = FakeState(focus="image:0", images=[object()], texts=[])
    st._sync_focus(ClearEvent(field="texts"))
    assert st.focus == "image:0"


def test_focus_valid_index_untouched():
    # 焦点索引仍有效 → 不修复（避免焦点被更新事件抢走）
    st = FakeState(focus="text:0", texts=["a", "b"])
    st._sync_focus(SetEvent(field="texts", data="a"))
    assert st.focus == "text:0"


def test_bare_focus_untouched_by_content():
    # 裸 id 焦点（空窗/自定义 shell pane）不被同类内容事件劫持…
    st = FakeState(focus="calendar", texts=["a"])
    st._sync_focus(SetEvent(field="texts", data="a"))
    assert st.focus == "calendar"


def test_bare_content_focus_repair():
    # …但裸内容类型焦点（text 空窗）在 _parse_focus 下 index=-1，永远有效，不修复
    st = FakeState(focus="text", texts=["a"])
    st._sync_focus(SetEvent(field="texts", data="a"))
    assert st.focus == "text"


# ── 3.5 web 拒嵌后置探测（hook 只负责 spawn，探测本体 mock 掉）──

def test_web_append_spawns_probe(monkeypatch):
    import viewkit.layouts.home.layout as hl

    probed = []

    async def fake_probe(url):
        probed.append(url)

    monkeypatch.setattr(hl, "_probe_web_embed", fake_probe)

    async def run():
        st = FakeState(focus="text:0", texts=["a"], web_urls=["https://example.com"])
        st._sync_focus(AppendEvent(field="web_urls", data="https://example.com"))
        await asyncio.sleep(0)  # 让 spawn 出的探测任务跑完
        return st.focus

    assert asyncio.run(run()) == "web:0"
    assert probed == ["https://example.com"]


def test_blocked_url_not_reprobed(monkeypatch):
    import viewkit.layouts.home.layout as hl

    probed = []

    async def fake_probe(url):
        probed.append(url)

    monkeypatch.setattr(hl, "_probe_web_embed", fake_probe)

    async def run():
        st = FakeState(web_urls=["blocked://https://x.com"])
        st._sync_focus(AppendEvent(field="web_urls", data="blocked://https://x.com"))
        await asyncio.sleep(0)

    asyncio.run(run())
    assert probed == []


def test_probe_enqueues_replace_on_block(monkeypatch):
    import viewkit.layouts.home.layout as hl
    from viewkit.events import ReplaceEvent

    async def fake_reason(url, timeout=3.5):
        return "X-Frame-Options: deny"

    q = asyncio.Queue()
    monkeypatch.setattr(hl, "frame_block_reason", fake_reason)
    monkeypatch.setattr(hl, "QUEUE", q)

    asyncio.run(hl._probe_web_embed("https://x.com"))
    ev = q.get_nowait()
    assert isinstance(ev, ReplaceEvent)
    assert (ev.field, ev.old, ev.new) == (
        "web_urls", "https://x.com", "blocked://https://x.com",
    )


def test_probe_silent_when_embeddable(monkeypatch):
    import viewkit.layouts.home.layout as hl

    async def fake_reason(url, timeout=3.5):
        return None

    q = asyncio.Queue()
    monkeypatch.setattr(hl, "frame_block_reason", fake_reason)
    monkeypatch.setattr(hl, "QUEUE", q)

    asyncio.run(hl._probe_web_embed("https://ok.com"))
    assert q.empty()


# ── 3.55 常驻 web 层数据源（seat 模式：src 永不带拒嵌前缀 → 标记替换不重载）──

def test_web_slots_strip_blocked_prefix():
    st = FakeState(web_urls=["https://a.com", "blocked://https://x.com"])
    slots = st._web_slots()
    assert [(s.index, s.url) for s in slots] == [
        (0, "https://a.com"),
        (1, "https://x.com"),
    ]


# ── 3.6 timer 冒头（标量非内容列表,单独路径）──

def test_timer_set_promotes_focus():
    st = FakeState(focus="text:0", texts=["a"], timer="300:泡面")
    st._sync_focus(SetEvent(field="timer", data="300:泡面"))
    assert st.focus == "timer"


def test_timer_set_noop_when_already_focused():
    st = FakeState(focus="timer", timer="300")
    st._sync_focus(SetEvent(field="timer", data="300"))
    assert st.focus == "timer"


def test_timer_clear_keeps_focus():
    # clear 不动焦点:归零态留在原地由用户自行收起
    st = FakeState(focus="timer", timer="")
    st._sync_focus(ClearEvent(field="timer"))
    assert st.focus == "timer"


def test_timer_set_empty_no_promote():
    st = FakeState(focus="text:0", texts=["a"], timer="")
    st._sync_focus(SetEvent(field="timer", data=""))
    assert st.focus == "text:0"


# ── 3.65 timer 辅点(持续状态:焦点被抢时降级续显,而非蒸发)──

def test_timer_becomes_aux_when_unfocused():
    st = FakeState(focus="web:0", web_urls=["https://a.com"], timer="300:泡面")
    aux = st._aux_panes()
    timers = [a for a in aux if a.kind == "timer"]
    assert len(timers) == 1
    t = timers[0]
    assert (t.id, t.field, t.index) == ("timer", "timer", -1)


def test_timer_not_aux_when_focused():
    st = FakeState(focus="timer", timer="300")
    assert [a for a in st._aux_panes() if a.kind == "timer"] == []


def test_timer_not_aux_when_empty():
    st = FakeState(focus="web:0", web_urls=["https://a.com"], timer="")
    assert [a for a in st._aux_panes() if a.kind == "timer"] == []


def test_aux_panes_excludes_focus_instance():
    # 既有推导语义回归:焦点实例不出现在辅点里
    st = FakeState(focus="text:1", texts=["a", "b"], web_urls=["https://a.com"])
    ids = [a.id for a in st._aux_panes()]
    assert "text:1" not in ids
    assert "text:0" in ids and "web:0" in ids


def test_close_scalar_aux_sends_clear(monkeypatch):
    # 标量辅点(timer)关闭走 ClearEvent;列表实例仍走 RemoveEvent
    import viewkit.layouts.home.layout as hl

    q = asyncio.Queue()
    monkeypatch.setattr(hl, "QUEUE", q)
    fn = getattr(HomeLayout.close_instance, "fn", HomeLayout.close_instance)

    fn(FakeState(timer="300"), "timer", -1)
    ev = q.get_nowait()
    assert isinstance(ev, ClearEvent) and ev.field == "timer"

    fn(FakeState(texts=["a"]), "texts", 0)
    ev = q.get_nowait()
    assert isinstance(ev, RemoveEvent) and (ev.field, ev.index) == ("texts", 0)


# ── 3.7 folder 冒头 + on_poll 周期 ──

def test_folder_append_promotes_and_scans(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    st = FakeState(folders=[str(tmp_path)])
    st._sync_focus(AppendEvent(field="folders", data=str(tmp_path)))
    assert st.focus == "folder:0"
    # 首扫同步完成:不等 poller 周期即有条目
    view = st.folder_views[str(tmp_path)]
    assert [e.name for e in view.entries] == ["a.txt"]
    assert all(e.status == "normal" for e in view.entries)


def test_on_poll_full_cycle(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("x")
    st = FakeState(folders=[str(tmp_path)])
    st._sync_folder_views()

    # 无变化 → normal
    st.on_poll()
    p = str(tmp_path)
    assert [e.status for e in st.folder_views[p].entries] == ["normal"]

    # 新文件 → added,再 poll 归 normal
    (tmp_path / "b.txt").write_text("y")
    st.on_poll()
    statuses = {e.name: e.status for e in st.folder_views[p].entries}
    assert statuses == {"a.txt": "normal", "b.txt": "added"}
    st.on_poll()
    assert all(e.status == "normal" for e in st.folder_views[p].entries)

    # 删除 → removed 幽灵一轮,下一轮消失
    f.unlink()
    st.on_poll()
    statuses = {e.name: e.status for e in st.folder_views[p].entries}
    assert statuses == {"a.txt": "removed", "b.txt": "normal"}
    st.on_poll()
    assert [e.name for e in st.folder_views[p].entries] == ["b.txt"]

    # folders 清空 → views 清空
    st.folders = []
    st.on_poll()
    assert st.folder_views == {}


def test_on_poll_modified(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("x")
    st = FakeState(folders=[str(tmp_path)])
    st._sync_folder_views()
    os.utime(f, (1e9, 1e9))  # 显式改 mtime,免受文件系统时间精度影响
    st.on_poll()
    assert st.folder_views[str(tmp_path)].entries[0].status == "modified"


def test_folder_remove_repairs_focus(tmp_path):
    st = FakeState(focus="folder:0", folders=[])
    st._sync_focus(ClearEvent(field="folders"))
    assert st.focus == ""
    assert st.folder_views == {}


# ── 4. 映射表一致性 ──

def test_content_map_consistency():
    annotations = HomeLayout.__annotations__
    for field in PANE_CONTENT_FIELDS.values():
        assert field in annotations, f"{field} not a HomeLayout field"
    default_ids = {p.id for p in DEFAULT_PANES}
    assert set(PANE_CONTENT_FIELDS) <= default_ids
    assert CONTENT_FIELD_PANES == {v: k for k, v in PANE_CONTENT_FIELDS.items()}


def test_default_panes_have_builtin_renderers():
    # 默认 pane 的 kind 均有内置渲染分支（_focus_window 的 rx.match 各臂）
    assert [p.kind for p in DEFAULT_PANES] == [
        "text", "image", "video", "web", "folder", "calendar", "timer",
    ]


def test_default_pane_rings():
    # 内环(0) = 流式内容，外环(1) = 窗口/工具
    assert {p.id: p.ring for p in DEFAULT_PANES} == {
        "text": 0, "image": 0, "video": 0,
        "web": 1, "folder": 1, "calendar": 1, "timer": 1,
    }


def test_pane_spec_defaults():
    p = PaneSpec(id="calendar", label="日历")
    assert p.kind == "shell"
    assert p.icon == "·"
    assert p.ring == 0
