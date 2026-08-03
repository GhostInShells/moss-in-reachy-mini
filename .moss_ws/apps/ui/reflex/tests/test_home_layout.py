"""HomeLayout 纯离线单测 —— 不起 app、不碰网络。

覆盖五块：
1. 组件树能编译（create() 会展开全部 Var 表达式，编译错误在这里暴露）
2. build() 按字段注解生成的事件处理器齐全（AI 命令面的 State 侧影子）
3. boost 自动推导 + 浮卡布局 + 场景推导
4. 映射表 / 默认 pane 一致性
"""

import asyncio
import os

from viewkit.events import AppendEvent, ClearEvent, PopEvent, RemoveEvent, SetEvent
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
        # boost: str — 舞台布局唯一字段(solo/并排),系统自动推导 + ghost 手动覆盖
        "set_boost", "clear_boost",
        # texts: list[str]
        "append_texts", "stream_texts", "pop_texts", "clear_texts", "remove_texts",
        # diagrams: list[str]
        "append_diagrams", "stream_diagrams", "pop_diagrams", "clear_diagrams", "remove_diagrams",
        # charts: list[dict]
        "append_charts", "update_charts", "pop_charts", "clear_charts", "remove_charts",
        # web_urls: list[str]
        "append_web_urls", "stream_web_urls", "pop_web_urls", "clear_web_urls", "remove_web_urls",
        # images: list[ImageLocator]
        "append_images", "pop_images", "clear_images", "remove_images",
        # videos: list[VideoLocator]
        "append_videos", "pop_videos", "clear_videos", "remove_videos",
        # folders: list[str]
        "append_folders", "stream_folders", "pop_folders", "clear_folders", "remove_folders",
        # timer: str
        "set_timer", "stream_timer", "clear_timer",
        # scroll: str
        "set_scroll", "stream_scroll", "clear_scroll",
        # ping: str
        "set_ping", "stream_ping", "clear_ping",
    ]:
        assert hasattr(state_cls, handler), f"missing handler: {handler}"


def test_float_layout_readonly():
    """float_layout 是 str 字段,生成 set/clear 命令但语义上 ghost 只读不写。"""
    comp = HomeLayout.create()
    state_cls = comp.State
    build("home", state_cls, HomeLayout, asyncio.Queue())
    assert hasattr(state_cls, "set_float_layout")
    assert hasattr(state_cls, "clear_float_layout")


def test_append_charts_validates_and_forwards_json_text():
    import json

    import pytest

    from ghoshell_moss import CommandError
    from viewkit.runtime.event_generator import generate_list_command

    comp = HomeLayout.create()
    queue = asyncio.Queue()
    commands = generate_list_command("charts", comp.State, dict, queue)
    append = next(c for c in commands if c.name() == "append_charts")
    spec = json.dumps({"series": [{"type": "bar", "data": [1, 2]}]})

    async def run():
        task = asyncio.ensure_future(append._func(spec))
        ev = await asyncio.wait_for(queue.get(), timeout=5)
        assert isinstance(ev, AppendEvent)
        assert ev.data == spec
        ev.future.set_result(None)
        await asyncio.wait_for(task, timeout=5)

        with pytest.raises(CommandError):
            await append._func("{not json")

    asyncio.run(run())


def test_orb_mood_hidden_from_ai():
    comp = HomeLayout.create()
    state_cls = comp.State
    assert "orb_mood" not in HomeLayout.__annotations__
    assert "orb_mood" not in state_cls.__annotations__
    assert "orb_mood" in state_cls.vars
    state = build("home", state_cls, HomeLayout, asyncio.Queue())
    assert not hasattr(state_cls, "set_orb_mood")
    assert not hasattr(state_cls, "stream_orb_mood")


def test_orb_mood_writable_via_bus_event():
    comp = HomeLayout.create()
    st = comp.State(_reflex_internal_init=True)
    assert st.orb_mood == "idle"
    st.apply_event(SetEvent(field="orb_mood", data="speaking"))
    assert st.orb_mood == "speaking"
    st.apply_event(SetEvent(field="orb_mood", data="idle"))
    assert st.orb_mood == "idle"


def test_folder_views_hidden_from_ai():
    comp = HomeLayout.create()
    state_cls = comp.State
    assert "folder_views" not in HomeLayout.__annotations__
    assert "folder_views" not in state_cls.__annotations__
    assert "folder_views" in state_cls.vars
    build("home", state_cls, HomeLayout, asyncio.Queue())
    assert not hasattr(state_cls, "set_folder_views")
    assert not hasattr(state_cls, "clear_folder_views")


def test_arrival_hidden_from_ai():
    comp = HomeLayout.create()
    state_cls = comp.State
    assert "arrival" not in HomeLayout.__annotations__
    assert "arrival" not in state_cls.__annotations__
    build("home", state_cls, HomeLayout, asyncio.Queue())
    assert not hasattr(state_cls, "append_arrival")
    assert not hasattr(state_cls, "set_arrival")
    assert not hasattr(state_cls, "clear_arrival")


def test_scroll_seq_hidden_from_ai():
    comp = HomeLayout.create()
    state_cls = comp.State
    assert "scroll_seq" not in HomeLayout.__annotations__
    assert "scroll_seq" not in state_cls.__annotations__
    assert "ping_seq" not in HomeLayout.__annotations__
    assert "ping_seq" not in state_cls.__annotations__
    build("home", state_cls, HomeLayout, asyncio.Queue())
    assert not hasattr(state_cls, "set_scroll_seq")
    assert not hasattr(state_cls, "set_ping_seq")


# ── 3. FakeState + boost 自动推导纯逻辑 ──

class FakeState:
    """鸭子类型伪 state:借用 HomeLayout 的推导函数体,跳过 Reflex 机制。"""

    _FLOAT_SLOTS = HomeLayout._FLOAT_SLOTS
    _derive_boost = HomeLayout._derive_boost
    _derive_float_layout = HomeLayout._derive_float_layout
    _arrange_tiles = staticmethod(HomeLayout._arrange_tiles)
    _parse_boost_rows = HomeLayout._parse_boost_rows
    _compute_grid_map = HomeLayout._compute_grid_map
    _grid_rows = HomeLayout._grid_rows
    _sync_arrival = HomeLayout._sync_arrival
    _sync_scroll = HomeLayout._sync_scroll
    _sync_folder_views = HomeLayout._sync_folder_views
    _drop_instance = HomeLayout._drop_instance
    _count_for = HomeLayout._count_for
    _tier_of = HomeLayout._tier_of
    _valid_instance = HomeLayout._valid_instance
    _normalize_id = staticmethod(HomeLayout._normalize_id)
    _normalize_scene_ids = HomeLayout._normalize_scene_ids
    _stage_ids = HomeLayout._stage_ids
    _stage_items = HomeLayout._stage_items
    _aux_panes = HomeLayout._aux_panes
    _float_panes = HomeLayout._float_panes
    _web_slots = HomeLayout._web_slots
    on_poll = HomeLayout.on_poll

    def __init__(self, boost="", texts=(), images=(), videos=(), web_urls=(),
                 folders=(), timer="", panes=DEFAULT_PANES, arrival=None,
                 scroll="", ping="", diagrams=(), charts=(), notes=(),
                 chart_action=""):
        self.boost = boost
        self.float_layout = ""
        self.texts = list(texts)
        self.images = list(images)
        self.diagrams = list(diagrams)
        self.charts = list(charts)
        self.videos = list(videos)
        self.web_urls = list(web_urls)
        self.folders = list(folders)
        self.timer = timer
        self.notes = list(notes)
        self.chart_action = chart_action
        self.panes = list(panes)
        self.scroll = scroll
        self.scroll_seq = 0
        self.ping = ping
        self.ping_seq = 0
        self.chart_action_seq = 0
        self.folder_views = {}
        if arrival is None:
            arrival = [
                f"{kind}:{i}"
                for kind, field in PANE_CONTENT_FIELDS.items()
                for i in range(len(getattr(self, field)))
            ]
        self.arrival = list(arrival)


# ── 3.1 _derive_boost 基础推导 ──

def test_derive_boost_single_tile():
    st = FakeState(texts=["a"])
    st._derive_boost(AppendEvent(field="texts", data="a"))
    assert st.boost == "text:0"


def test_derive_boost_two_tiles_side_by_side():
    st = FakeState(texts=["a", "b"])
    st._derive_boost(AppendEvent(field="texts", data="b"))
    assert st.boost == "text:0 text:1"


def test_derive_boost_diagram_gets_solo_row():
    """diagram + text:diagram 占 solo row,顺序由 arrival 决定。"""
    st = FakeState(diagrams=["mermaid"], texts=["a"])
    st._derive_boost(AppendEvent(field="texts", data="a"))
    assert "|" in st.boost
    ids = st.boost.replace("|", " ").split()
    assert sorted(ids) == ["diagram:0", "text:0"]  # diagram gets solo row via |


def test_derive_boost_two_diagrams_stacked():
    st = FakeState(diagrams=["d1", "d2"])
    st._derive_boost(AppendEvent(field="diagrams", data="d2"))
    assert st.boost == "diagram:0|diagram:1"


def test_derive_boost_three_tiles_no_diagram():
    st = FakeState(texts=["a", "b", "c"])
    st._derive_boost(AppendEvent(field="texts", data="c"))
    assert "|" in st.boost
    ids = st.boost.replace("|", " ").split()
    assert len(ids) == 3


def test_derive_boost_four_tiles_2x2():
    st = FakeState(texts=["a", "b", "c", "d"])
    st._derive_boost(AppendEvent(field="texts", data="d"))
    ids = st.boost.replace("|", " ").split()
    assert len(ids) == 4


def test_derive_boost_stage_tier_solo():
    st = FakeState(videos=["v"])
    st._derive_boost(AppendEvent(field="videos", data="v"))
    assert st.boost == "video:0"


def test_derive_boost_stage_steals_from_tile():
    st = FakeState(texts=["a"], videos=["v"])
    st._derive_boost(AppendEvent(field="videos", data="v"))
    assert st.boost == "video:0"


def test_derive_boost_tile_doesnt_break_stage():
    st = FakeState(videos=["v"])
    st.boost = "video:0"
    st.texts.append("a")
    st.arrival.append("text:0")
    st._derive_boost(AppendEvent(field="texts", data="a"))
    assert st.boost == "video:0"


def test_derive_boost_web_stage_tier():
    """web 是舞台级,append 后 solo。probe spawn 无 event loop 时静默跳过。"""
    st = FakeState(web_urls=["https://a.com"])
    st._derive_boost(AppendEvent(field="web_urls", data="https://a.com"))
    assert st.boost == "web:0"


def test_derive_boost_empty_content():
    st = FakeState()
    st._derive_boost(ClearEvent(field="texts"))
    assert st.boost == ""


# ── 3.2 _derive_boost 修复(remove/clear/pop)──

def test_derive_boost_after_remove():
    st = FakeState(texts=["a", "b"])
    st.boost = "text:0 text:1"
    st.texts.pop(0)
    st.arrival = ["text:0"]
    st._derive_boost(RemoveEvent(field="texts", index=0))
    assert st.boost == "text:0"


def test_derive_boost_after_clear():
    st = FakeState(texts=["a"])
    st.boost = "text:0"
    st.texts.clear()
    st.arrival = []
    st._derive_boost(ClearEvent(field="texts"))
    assert st.boost == ""


def test_derive_boost_after_pop():
    st = FakeState(texts=["a", "b"])
    st.boost = "text:0 text:1"
    st.texts.pop()
    st.arrival = ["text:0"]
    st._derive_boost(PopEvent(field="texts"))
    assert st.boost == "text:0"


def test_derive_boost_remove_promotes_next():
    st = FakeState(texts=["a", "b"], diagrams=["d"])
    st.boost = "text:0 text:1"
    st.texts.pop(0)
    st.arrival = ["diagram:0", "text:0"]
    st._derive_boost(RemoveEvent(field="texts", index=0))
    assert "diagram:0" in st.boost
    assert "text:0" in st.boost


def test_derive_boost_other_kind_unchanged():
    """清除 images 不影响 text 的 boost(images 清空后再推导)。"""
    st = FakeState(texts=["a"], images=[object()])
    st.boost = "text:0"
    # 模拟 apply_event:先清空再 derive
    st.images.clear()
    st.arrival = [i for i in st.arrival if not i.startswith("image:")]
    st._derive_boost(ClearEvent(field="images"))
    assert st.boost == "text:0"


# ── 3.3 _derive_boost 忽略规则 ──

def test_derive_boost_ignores_float_tier():
    st = FakeState(timer="60")
    st._derive_boost(SetEvent(field="timer", data="60"))
    assert st.boost == ""


def test_derive_boost_ignores_boost_field():
    st = FakeState(texts=["a"])
    st._derive_boost(SetEvent(field="boost", data="text:0"))
    assert st.boost == ""


def test_derive_boost_ignores_non_content():
    st = FakeState(texts=["a"])
    st.boost = "text:0"
    st._derive_boost(SetEvent(field="panes", data=None))
    assert st.boost == "text:0"


# ── 3.4 _arrange_tiles 静态排列 ──

def test_arrange_tiles_one():
    assert HomeLayout._arrange_tiles(["text:0"]) == "text:0"


def test_arrange_tiles_two_no_diagram():
    assert HomeLayout._arrange_tiles(["text:0", "text:1"]) == "text:0 text:1"


def test_arrange_tiles_two_with_diagram():
    """_arrange_tiles 保留输入顺序,含 diagram 时用 | 上下叠。"""
    assert HomeLayout._arrange_tiles(["diagram:0", "text:0"]) == "diagram:0|text:0"
    assert HomeLayout._arrange_tiles(["text:0", "diagram:0"]) == "text:0|diagram:0"


def test_arrange_tiles_three_diagram_first():
    assert HomeLayout._arrange_tiles(["diagram:0", "text:0", "text:1"]) == "diagram:0|text:0 text:1"


def test_arrange_tiles_three_diagram_middle():
    assert HomeLayout._arrange_tiles(["text:0", "diagram:0", "text:1"]) == "text:0|diagram:0|text:1"


def test_arrange_tiles_three_diagram_last():
    assert HomeLayout._arrange_tiles(["text:0", "text:1", "diagram:0"]) == "text:0 text:1|diagram:0"


def test_arrange_tiles_three_no_diagram():
    result = HomeLayout._arrange_tiles(["text:0", "text:1", "text:2"])
    assert "|" in result
    assert "text:0" in result


def test_arrange_tiles_four():
    result = HomeLayout._arrange_tiles(["a:0", "b:0", "c:0", "d:0"])
    assert result == "a:0 b:0|c:0 d:0"


# ── 3.5 _derive_float_layout ──

def test_derive_float_layout_format():
    st = FakeState(texts=["a"], timer="60")
    st.boost = "text:0"
    st._derive_float_layout()
    assert "timer" in st.float_layout


def test_derive_float_layout_empty():
    st = FakeState()
    st._derive_float_layout()
    assert st.float_layout == ""


def test_derive_float_layout_excludes_stage():
    st = FakeState(texts=["a", "b"])
    st.boost = "text:0 text:1"
    st._derive_float_layout()
    assert "text:0" not in st.float_layout
    assert "text:1" not in st.float_layout


def test_derive_float_layout_float_panes_first():
    st = FakeState(texts=["a"], timer="60")
    st.boost = "text:0"
    st._derive_float_layout()
    assert "timer" in st.float_layout


# ── 3.6 Web 拒嵌后置探测 ──

def test_web_append_spawns_probe(monkeypatch):
    import viewkit.layouts.home.layout as hl

    probed = []

    async def fake_probe(url):
        probed.append(url)

    monkeypatch.setattr(hl, "_probe_web_embed", fake_probe)

    async def run():
        st = FakeState(texts=["a"], web_urls=["https://example.com"])
        st.boost = "text:0"
        st._derive_boost(AppendEvent(field="web_urls", data="https://example.com"))
        await asyncio.sleep(0)
        return st.boost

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
        st._derive_boost(AppendEvent(field="web_urls", data="blocked://https://x.com"))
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


# ── 3.7 常驻 web 层数据源 ──

def test_web_slots_strip_blocked_prefix():
    st = FakeState(web_urls=["https://a.com", "blocked://https://x.com"])
    slots = st._web_slots()
    assert [(s.index, s.url) for s in slots] == [
        (0, "https://a.com"),
        (1, "https://x.com"),
    ]


# ── 3.8 timer(悬浮级:不抢台,活跃即常驻浮卡)──

def test_timer_set_keeps_boost():
    st = FakeState(texts=["a"], timer="300:泡面")
    st.boost = "text:0"
    st._derive_boost(SetEvent(field="timer", data="300:泡面"))
    assert st.boost == "text:0"
    assert [f.id for f in st._float_panes()] == ["timer"]


def test_timer_clear_keeps_boost():
    st = FakeState(texts=["a"], timer="")
    st.boost = "text:0"
    st._derive_boost(ClearEvent(field="timer"))
    assert st.boost == "text:0"
    assert st._float_panes() == []


def test_timer_floats_in_panorama():
    st = FakeState(timer="60")
    st._derive_boost(SetEvent(field="timer", data="60"))
    assert st.boost == ""
    assert [f.id for f in st._float_panes()] == ["timer"]


def test_timer_never_in_aux_panes():
    st = FakeState(web_urls=["https://a.com"], timer="300:泡面")
    st.boost = "web:0"
    assert [a for a in st._aux_panes() if a.kind == "timer"] == []
    assert [f.id for f in st._float_panes()] == ["timer"]


def test_timer_float_yields_when_boosted():
    st = FakeState(timer="60", boost="timer")
    assert st._stage_ids() == ["timer"]
    assert st._float_panes() == []


def test_timer_not_float_when_empty():
    st = FakeState(web_urls=["https://a.com"], timer="")
    st.boost = "web:0"
    assert st._float_panes() == []


def test_aux_panes_excludes_stage_instances():
    st = FakeState(texts=["a", "b"], web_urls=["https://a.com"])
    st.boost = "text:0 text:1"
    assert [a.id for a in st._aux_panes()] == ["web:0"]


# ── 3.10 _stage_ids(boost 解析)──

def test_stage_ids_from_boost():
    st = FakeState(texts=["a", "b"], boost="text:0 text:1")
    assert st._stage_ids() == ["text:0", "text:1"]


def test_stage_ids_explicit_grid():
    st = FakeState(diagrams=["d"], texts=["a", "b"], boost="diagram:0|text:0 text:1")
    assert st._stage_ids() == ["diagram:0", "text:0", "text:1"]


def test_stage_ids_empty_boost():
    st = FakeState(texts=["a"], boost="")
    assert st._stage_ids() == []


def test_stage_ids_invalid_filtered():
    st = FakeState(texts=["a"], boost="text:0 text:5")
    assert st._stage_ids() == ["text:0"]


def test_stage_ids_stage_solo():
    st = FakeState(videos=["v"], boost="video:0")
    assert st._stage_ids() == ["video:0"]


def test_stage_items_web_blocked():
    st = FakeState(web_urls=["blocked://https://x.com"], boost="web:0")
    items = st._stage_items()
    assert (items[0].kind, items[0].blocked, items[0].url) == ("web", True, "https://x.com")



# ── 3.11 boost invalid guards ──

def test_invalid_boost_not_staged():
    st = FakeState(texts=["a"], boost="vdeo:9")
    assert st._stage_ids() == []


def test_dangling_index_not_staged():
    st = FakeState(texts=["a"], boost="text:5")
    assert st._stage_ids() == []


def test_unregistered_bare_id_not_staged():
    st = FakeState(texts=["a"], boost="nonsense")
    assert st._stage_ids() == []


# ── 3.12 归一化(_normalize_scene_ids)──

def test_normalize_boost_tokens():
    st = FakeState(images=[object(), object()], boost="images:0 images:1")
    st._normalize_scene_ids()
    assert st.boost == "image:0 image:1"


def test_normalize_scroll_id():
    st = FakeState(texts=["a"], scroll="texts:0 down")
    st._normalize_scene_ids()
    assert st.scroll == "text:0 down"


def test_normalize_boost_with_pipe():
    st = FakeState(texts=["a", "b"], diagrams=["d"], boost="texts:0 texts:1|diagrams:0")
    st._normalize_scene_ids()
    assert st.boost == "text:0 text:1|diagram:0"


def test_normalize_ping_id():
    st = FakeState(images=[object(), object()], ping="images:1 glow")
    st._normalize_scene_ids()
    assert st.ping == "image:1 glow"


def test_normalize_chart_action():
    st = FakeState(charts=[{}], chart_action="charts:0 highlight 4月")
    st._normalize_scene_ids()
    assert st.chart_action == "chart:0 highlight 4月"


# ── 3.13 folder ──

def test_folder_derive_boost_promotes_and_scans(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    st = FakeState(folders=[str(tmp_path)])
    st._derive_boost(AppendEvent(field="folders", data=str(tmp_path)))
    assert st.boost == "folder:0"
    view = st.folder_views[str(tmp_path)]
    assert [e.name for e in view.entries] == ["a.txt"]
    assert all(e.status == "normal" for e in view.entries)


def test_aux_folder_carries_entries(tmp_path):
    for i in range(12):
        (tmp_path / f"f{i:02d}.txt").write_text("x")
    st = FakeState(videos=["v"], folders=[str(tmp_path)])
    st.boost = "video:0"
    st._sync_folder_views()
    aux = [a for a in st._aux_panes() if a.kind == "folder"][0]
    assert aux.folder_path == str(tmp_path)
    assert aux.folder_missing is False
    assert len(aux.folder_entries) == 9


def test_aux_folder_missing_path():
    st = FakeState(videos=["v"], folders=["/no/such/dir"])
    st.boost = "video:0"
    st._sync_folder_views()
    aux = [a for a in st._aux_panes() if a.kind == "folder"][0]
    assert aux.folder_missing is True
    assert aux.folder_entries == []


def test_on_poll_full_cycle(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("x")
    st = FakeState(folders=[str(tmp_path)])
    st._sync_folder_views()

    st.on_poll()
    p = str(tmp_path)
    assert [e.status for e in st.folder_views[p].entries] == ["normal"]

    (tmp_path / "b.txt").write_text("y")
    st.on_poll()
    statuses = {e.name: e.status for e in st.folder_views[p].entries}
    assert statuses == {"a.txt": "normal", "b.txt": "added"}
    st.on_poll()
    assert all(e.status == "normal" for e in st.folder_views[p].entries)

    f.unlink()
    st.on_poll()
    statuses = {e.name: e.status for e in st.folder_views[p].entries}
    assert statuses == {"a.txt": "removed", "b.txt": "normal"}
    st.on_poll()
    assert [e.name for e in st.folder_views[p].entries] == ["b.txt"]

    st.folders = []
    st.on_poll()
    assert st.folder_views == {}


def test_on_poll_modified(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("x")
    st = FakeState(folders=[str(tmp_path)])
    st._sync_folder_views()
    os.utime(f, (1e9, 1e9))
    st.on_poll()
    assert st.folder_views[str(tmp_path)].entries[0].status == "modified"


def test_folder_remove_clears_boost(tmp_path):
    st = FakeState(folders=[str(tmp_path)])
    st.boost = "folder:0"
    st._sync_folder_views()
    st.folders.clear()
    st.arrival = []
    st._derive_boost(ClearEvent(field="folders"))
    assert st.boost == ""
    assert st.folder_views == {}


# ── 3.14 scroll 命令(重触发序号)──

def test_scroll_seq_bumps_on_each_set():
    st = FakeState()
    for _ in range(2):
        st.scroll = "text:0 down"
        st._sync_scroll(SetEvent(field="scroll", data="text:0 down"))
    assert st.scroll_seq == 2


def test_scroll_seq_no_bump_on_clear():
    st = FakeState(scroll="")
    st._sync_scroll(ClearEvent(field="scroll"))
    assert st.scroll_seq == 0


def test_scroll_seq_ignores_other_fields():
    st = FakeState(scroll="text:0 down")
    st._sync_scroll(SetEvent(field="texts", data="a"))
    assert st.scroll_seq == 0


# ── 3.15 ping 命令(瞬时强调)──

def test_ping_seq_bumps_on_each_set():
    st = FakeState()
    for _ in range(2):
        st.ping = "image:1"
        st._sync_scroll(SetEvent(field="ping", data="image:1"))
    assert st.ping_seq == 2


def test_ping_seq_no_bump_on_clear():
    st = FakeState(ping="")
    st._sync_scroll(ClearEvent(field="ping"))
    assert st.ping_seq == 0


def test_chart_action_seq_bumps():
    st = FakeState()
    for _ in range(2):
        st.chart_action = "chart:0 highlight 4月"
        st._sync_scroll(SetEvent(field="chart_action", data="chart:0 highlight 4月"))
    assert st.chart_action_seq == 2


# ── 3.16 arrival 追踪(实例身份随增删修复)──

def test_arrival_append():
    st = FakeState(texts=["a"])
    st.texts.append("b")
    st._sync_arrival(AppendEvent(field="texts", data="b"), pre=1)
    assert st.arrival == ["text:0", "text:1"]


def test_arrival_pop_drops_last():
    st = FakeState(texts=["a"], arrival=["text:0", "text:1"])
    st._sync_arrival(PopEvent(field="texts"), pre=2)
    assert st.arrival == ["text:0"]


def test_arrival_remove_middle_shifts():
    st = FakeState(texts=["a", "c"], arrival=["text:0", "text:1", "text:2"],
                   boost="text:2")
    st._sync_arrival(RemoveEvent(field="texts", index=1), pre=3)
    assert st.arrival == ["text:0", "text:1"]
    assert st.boost == "text:1"


def test_arrival_clear_kind():
    st = FakeState(images=[object()], arrival=["text:0", "image:0", "text:1"])
    st._sync_arrival(ClearEvent(field="texts"), pre=2)
    assert st.arrival == ["image:0"]


def test_arrival_set_rebuilds_kind():
    st = FakeState(texts=["x", "y", "z"], images=[object()],
                   arrival=["image:0", "text:0"])
    st._sync_arrival(SetEvent(field="texts", data=["x", "y", "z"]), pre=1)
    assert st.arrival == ["image:0", "text:0", "text:1", "text:2"]


def test_arrival_noop_events_ignored():
    st = FakeState(texts=["a"], arrival=["text:0"])
    st._sync_arrival(RemoveEvent(field="texts", index=5), pre=1)
    st._sync_arrival(PopEvent(field="images"), pre=0)
    assert st.arrival == ["text:0"]


def test_arrival_drop_with_pipe_boost():
    """_drop_instance 正确处理含 | 的 boost:row 内 remap + 清空空行。"""
    st = FakeState(texts=["a", "b"], diagrams=["d"],
                   arrival=["diagram:0", "text:0", "text:1"],
                   boost="diagram:0|text:0 text:1")
    st._drop_instance("text", 0)
    assert st.boost == "diagram:0|text:0"
    assert st.arrival == ["diagram:0", "text:0"]


# ── 4. 映射表一致性 ──

def test_content_map_consistency():
    annotations = HomeLayout.__annotations__
    for field in PANE_CONTENT_FIELDS.values():
        assert field in annotations, f"{field} not a HomeLayout field"
    default_ids = {p.id for p in DEFAULT_PANES}
    assert set(PANE_CONTENT_FIELDS) <= default_ids
    assert CONTENT_FIELD_PANES == {v: k for k, v in PANE_CONTENT_FIELDS.items()}


def test_default_panes_have_builtin_renderers():
    assert [p.kind for p in DEFAULT_PANES] == [
        "text", "image", "diagram", "chart", "video", "web", "folder",
        "timer", "note",
    ]


def test_default_pane_tiers():
    assert {p.id: p.tier for p in DEFAULT_PANES} == {
        "text": "tile", "image": "tile", "diagram": "tile", "chart": "tile",
        "video": "stage", "web": "stage",
        "folder": "tile",
        "timer": "float", "note": "float",
    }


def test_default_pane_rings():
    assert {p.id: p.ring for p in DEFAULT_PANES} == {
        "text": 0, "image": 0, "diagram": 0, "chart": 0, "video": 0,
        "web": 1, "folder": 1, "timer": 1, "note": 0,
    }


def test_pane_spec_defaults():
    p = PaneSpec(id="foo", label="自定义")
    assert p.kind == "shell"
    assert p.icon == "·"
    assert p.ring == 0
    assert p.url == ""
    assert p.tier == "tile"


# ── 5. Grid 布局计算 ──

def test_grid_map_solo_in_row_diagram():
    """diagram 在 solo row 时标记 solo_in_row,span 全行但内容约束居中。"""
    st = FakeState(diagrams=["d"], texts=["a", "b"], boost="diagram:0|text:0 text:1")
    items = st._stage_items()
    diag = next(it for it in items if it.kind == "diagram")
    assert diag.solo_in_row is True
    assert diag.grid_col_span == 2  # spans full row


def test_grid_map_solo_in_row_text():
    """text 在多人行时不标记 solo_in_row。"""
    st = FakeState(texts=["a", "b"], boost="text:0 text:1")
    items = st._stage_items()
    for it in items:
        assert it.solo_in_row is False


def test_grid_map_auto_derive_diagram_solo():
    """auto derive 的 diagram solo row 也标记。"""
    st = FakeState(diagrams=["d"], texts=["a", "b"])
    st.boost = "diagram:0|text:0 text:1"
    items = st._stage_items()
    diag = next(it for it in items if it.kind == "diagram")
    assert diag.solo_in_row is True


# ── 6. _ 空占位符 ──

def test_underscore_placeholder_parse_rows():
    """_ 占位符在解析行时保留,占据网格单元格。"""
    st = FakeState(texts=["a", "b"], diagrams=["d"], boost="text:0 _|_ diagram:0")
    rows = st._parse_boost_rows()
    assert rows == [["text:0", "_"], ["_", "diagram:0"]]


def test_underscore_placeholder_stage_ids():
    """_stage_ids 跳过 _ 占位符,只返回真实实例。"""
    st = FakeState(texts=["a", "b"], diagrams=["d"], boost="text:0 _|_ diagram:0")
    assert st._stage_ids() == ["text:0", "diagram:0"]


def test_underscore_placeholder_grid_cols():
    """_ 占位符计入网格列数(通过 _parse_boost_rows 最大行长验证)。"""
    st = FakeState(texts=["a", "b"], diagrams=["d"], boost="text:0 _|_ diagram:0")
    rows = st._parse_boost_rows()
    assert max(len(r) for r in rows) == 2


def test_underscore_placeholder_normalize():
    """_ 占位符在归一化中保留。"""
    st = FakeState(texts=["a", "b"], boost="texts:0 _|_ texts:1")
    st._normalize_scene_ids()
    assert st.boost == "text:0 _|_ text:1"


def test_underscore_placeholder_valid_instance():
    """_ 不是有效实例。"""
    st = FakeState()
    assert st._valid_instance("_") is False


def test_underscore_placeholder_drop_instance_preserved():
    """_ 占位符在 _drop_instance remap 中不受影响。"""
    st = FakeState(texts=["a", "b"], diagrams=["d"],
                   arrival=["text:0", "text:1", "diagram:0"],
                   boost="text:0 _|_ diagram:0")
    st._drop_instance("diagram", 0)
    assert st.boost == "text:0 _|_"


def test_underscore_placeholder_bottom_right():
    """用户场景:左下 _,右下 diagram —— 上二下一且 diagram 在右下角。"""
    st = FakeState(texts=["a", "b"], diagrams=["d"], boost="text:0 text:1|_ diagram:0")
    items = st._stage_items()
    ids = [it.id for it in items]
    assert ids == ["text:0", "text:1", "diagram:0"]
    diag = next(it for it in items if it.id == "diagram:0")
    assert diag.grid_row == 2
    assert diag.grid_col == 2
    assert diag.solo_in_row is False  # row 有 2 个 token(_, diagram:0),非 solo


# ── 7. 网格行数(格高按行数均分,修 count=2 竖排顶出屏)──

def test_grid_rows_vertical_pair():
    """竖排 2 窗(image:0|text:0):2 行 —— CSS 按此均分格高,不再顶出屏。"""
    st = FakeState(texts=["a"], images=["x"], boost="image:0|text:0")
    assert st._grid_rows() == 2


def test_grid_rows_side_by_side():
    """并排 2 窗(image:0 text:0):1 行,格高不减。"""
    st = FakeState(texts=["a"], images=["x"], boost="image:0 text:0")
    assert st._grid_rows() == 1


def test_grid_rows_three_rows():
    """3 行竖排(diagram|text|image image):3 行。"""
    st = FakeState(diagrams=["d"], texts=["a"], images=["x", "y"],
                   boost="diagram:0|text:0|image:0 image:1")
    assert st._grid_rows() == 3


def test_grid_rows_auto_three_tiles():
    """auto 推导 3 窗(diagram|text text):2 行。"""
    st = FakeState(diagrams=["d"], texts=["a", "b"], boost="diagram:0|text:0 text:1")
    assert st._grid_rows() == 2


def test_grid_rows_single():
    """单窗:1 行。"""
    st = FakeState(texts=["a"], boost="text:0")
    assert st._grid_rows() == 1
