"""HomeLayout 纯离线单测 —— 不起 app、不碰网络。

覆盖五块：
1. 组件树能编译（create() 会展开全部 Var 表达式，编译错误在这里暴露）
2. build() 按字段注解生成的事件处理器齐全（AI 命令面的 State 侧影子）
3. 「体量三级制冒头 + 焦点修复」协议 hook 的纯逻辑（鸭子类型伪 state）
4. 场景推导：_stage_ids / boost / arrival 追踪
5. 映射表 / 默认 pane 一致性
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
        # focus: str
        "set_focus", "clear_focus",
        # boost: str — 语义级升降级 override(独占/并排)
        "set_boost", "clear_boost",
        # texts: list[str] — 每个元素一个文本窗
        "append_texts", "stream_texts", "pop_texts", "clear_texts", "remove_texts",
        # diagrams: list[str] — 每个元素一个 Mermaid 结构图窗
        "append_diagrams", "stream_diagrams", "pop_diagrams", "clear_diagrams", "remove_diagrams",
        # charts: list[dict] — 每个元素一个 ECharts 数据图窗(dict 顺 CTML
        # literal_eval 协议原生流动;update 换数据不换窗)
        "append_charts", "update_charts", "pop_charts", "clear_charts", "remove_charts",
        # web_urls: list[str]
        "append_web_urls", "stream_web_urls", "pop_web_urls", "clear_web_urls", "remove_web_urls",
        # panes: list[PaneSpec] — 动态图标集的增删改
        "append_panes", "update_panes", "pop_panes", "clear_panes", "remove_panes",
        # images: list[ImageLocator] — state 存资源 URL,浏览器自行拉取
        "append_images", "pop_images", "clear_images", "remove_images",
        # videos: list[VideoLocator]
        "append_videos", "pop_videos", "clear_videos", "remove_videos",
        # folders: list[str] — 每个元素一个文件夹实时视图窗
        "append_folders", "stream_folders", "pop_folders", "clear_folders", "remove_folders",
        # timer: str — 倒计时 "秒[:标签]"
        "set_timer", "stream_timer", "clear_timer",
        # float_panels: list[str] — 激活中的悬浮面板 id(genimg 进度卡等)
        "append_float_panels", "pop_float_panels", "clear_float_panels", "remove_float_panels",
        # scroll: str — 滚动命令 "实例id 方向"
        "set_scroll", "stream_scroll", "clear_scroll",
        # ping: str — 瞬时强调 "实例id[ 档位]"
        "set_ping", "stream_ping", "clear_ping",
    ]:
        assert hasattr(state_cls, handler), f"missing handler: {handler}"


def test_append_charts_validates_and_forwards_json_text():
    """charts 的 append 走 text__ 通道参数(CTML 元素正文,恒为 str,
    不经属性 literal_eval):合法 JSON 字符串原样入队,非法 JSON 立即
    CommandError——曾因属性路 str(dict) 强转出 Python repr 致实机
    柱状/雷达图空白,text__ 正文路是根治方案,此测试钉住该契约。"""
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


def test_orb_mood_writable_via_bus_event():
    """orb-mood-wiring 接线回归:audio/runtime 订阅侧向总线发
    SetEvent(field="orb_mood"),必须写进真实 HomeLayout state。

    历史陷阱:apply_event 只查子类 __annotations__,mixin 字段静默 no-op
    (reflex-home-layout FEATURE.md:86-88 的警告)。现沿 MRO 合并查找;
    AI 隐身不变,由 test_orb_mood_hidden_from_ai 守住。"""
    comp = HomeLayout.create()
    st = comp.State(_reflex_internal_init=True)
    assert st.orb_mood == "idle"
    st.apply_event(SetEvent(field="orb_mood", data="speaking"))
    assert st.orb_mood == "speaking"
    st.apply_event(SetEvent(field="orb_mood", data="idle"))
    assert st.orb_mood == "idle"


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


def test_arrival_hidden_from_ai():
    """arrival 在 SceneMixin 里 —— AI 面只有 focus/boost，
    到达顺序是推导内部态：不生成命令、不进快照。"""
    comp = HomeLayout.create()
    state_cls = comp.State
    assert "arrival" not in HomeLayout.__annotations__
    assert "arrival" not in state_cls.__annotations__
    build("home", state_cls, HomeLayout, asyncio.Queue())
    assert not hasattr(state_cls, "append_arrival")
    assert not hasattr(state_cls, "set_arrival")
    assert not hasattr(state_cls, "clear_arrival")


def test_scroll_seq_hidden_from_ai():
    """scroll_seq/ping_seq 是重触发序号(SceneMixin)——AI 面只有 scroll/ping,
    序号不生成命令、不进快照。"""
    comp = HomeLayout.create()
    state_cls = comp.State
    assert "scroll_seq" not in HomeLayout.__annotations__
    assert "scroll_seq" not in state_cls.__annotations__
    assert "ping_seq" not in HomeLayout.__annotations__
    assert "ping_seq" not in state_cls.__annotations__
    build("home", state_cls, HomeLayout, asyncio.Queue())
    assert not hasattr(state_cls, "set_scroll_seq")
    assert not hasattr(state_cls, "set_ping_seq")


# ── 3. 冒头 + 焦点修复联动（纯逻辑）──

class FakeState:
    """鸭子类型伪 state：借用 HomeLayout 的联动/推导函数体，跳过 Reflex 机制。

    借 _sync_focus/_sync_arrival/_sync_boost（apply_event 覆写中 super() 之后
    的联动部分）与场景推导纯函数，通用 reducer 由 LayoutMixin 单独测试。
    arrival 缺省按内容列表推导（同 kind 按 append 顺序）,跨 kind 顺序敏感的
    测试显式传入。
    """

    _sync_focus = HomeLayout._sync_focus
    _sync_arrival = HomeLayout._sync_arrival
    _sync_boost = HomeLayout._sync_boost
    _sync_scroll = HomeLayout._sync_scroll
    _drop_instance = HomeLayout._drop_instance
    _parse_focus = HomeLayout._parse_focus
    _count_for = HomeLayout._count_for
    _tier_of = HomeLayout._tier_of
    _valid_instance = HomeLayout._valid_instance
    _stageable = HomeLayout._stageable
    _normalize_id = staticmethod(HomeLayout._normalize_id)
    _normalize_scene_ids = HomeLayout._normalize_scene_ids
    _stage_ids = HomeLayout._stage_ids
    _stage_items = HomeLayout._stage_items
    _aux_panes = HomeLayout._aux_panes
    _float_panes = HomeLayout._float_panes
    _has_aux = HomeLayout._has_aux
    _promote_aux = HomeLayout._promote_aux
    _sync_folder_views = HomeLayout._sync_folder_views
    _web_slots = HomeLayout._web_slots
    on_poll = HomeLayout.on_poll

    def __init__(self, focus="", texts=(), images=(), videos=(), web_urls=(),
                 folders=(), timer="", panes=DEFAULT_PANES, boost="", arrival=None,
                 scroll="", ping="", diagrams=(), charts=(), float_panels=()):
        self.focus = focus
        self.texts = list(texts)
        self.images = list(images)
        self.diagrams = list(diagrams)
        self.charts = list(charts)
        self.videos = list(videos)
        self.web_urls = list(web_urls)
        self.folders = list(folders)
        self.timer = timer
        self.float_panels = list(float_panels)
        self.panes = list(panes)
        self.boost = boost
        self.scroll = scroll
        self.scroll_seq = 0
        self.ping = ping
        self.ping_seq = 0
        self.folder_views = {}
        if arrival is None:
            arrival = [
                f"{kind}:{i}"
                for kind, field in PANE_CONTENT_FIELDS.items()
                for i in range(len(getattr(self, field)))
            ]
        self.arrival = list(arrival)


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
    # 同级冒头(tile → tile):新内容到达抢焦点,最新即主窗
    st = FakeState(focus="image:0", images=[object()], texts=["a", "b"])
    st._sync_focus(AppendEvent(field="texts", data="b"))
    assert st.focus == "text:1"


def test_append_lower_tier_no_steal():
    # 冒头按等级:video(舞台级)台上,text(并列级)进场只进卫星,不抢台
    st = FakeState(focus="video:0", videos=["v"], texts=["a"])
    st._sync_focus(AppendEvent(field="texts", data="a"))
    assert st.focus == "video:0"


def test_append_higher_tier_steals():
    # text(并列级)台上,video(舞台级)进场抢台
    st = FakeState(focus="text:0", texts=["a"], videos=["v"])
    st._sync_focus(AppendEvent(field="videos", data="v"))
    assert st.focus == "video:0"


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


# ── 3.45 末位晋升(主窗被关不塌方,arrival 最近的辅点顶上;浮卡永不晋升)──

def test_close_focus_promotes_by_arrival():
    # 按 arrival 晋升最近的在场实例
    st = FakeState(focus="web:0", web_urls=[], texts=["a"], folders=["/tmp"],
                   arrival=["text:0", "folder:0"])
    st._sync_focus(RemoveEvent(field="web_urls", index=0))
    assert st.focus == "folder:0"


def test_promote_aux_skips_timer():
    # timer 是悬浮级,不在 arrival:主窗关光后回全景,浮卡仍在
    st = FakeState(focus="web:0", web_urls=[], timer="60")
    st._sync_focus(RemoveEvent(field="web_urls", index=0))
    assert st.focus == ""
    assert [f.id for f in st._float_panes()] == ["timer"]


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
    st = FakeState(focus="agenda", texts=["a"])
    st._sync_focus(SetEvent(field="texts", data="a"))
    assert st.focus == "agenda"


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


# ── 3.6 timer(悬浮级:不碰焦点,活跃即常驻浮卡)──

def test_timer_set_keeps_focus():
    # set_timer 不弹窗不抢焦点:正在展示的内容不被打断
    st = FakeState(focus="text:0", texts=["a"], timer="300:泡面")
    st._sync_focus(SetEvent(field="timer", data="300:泡面"))
    assert st.focus == "text:0"
    assert [f.id for f in st._float_panes()] == ["timer"]


def test_timer_clear_keeps_focus():
    st = FakeState(focus="text:0", texts=["a"], timer="")
    st._sync_focus(ClearEvent(field="timer"))
    assert st.focus == "text:0"
    assert st._float_panes() == []


def test_timer_floats_in_panorama():
    # 全景态(无焦点)timer 也浮着,且不冒头
    st = FakeState(timer="60")
    st._sync_focus(SetEvent(field="timer", data="60"))
    assert st.focus == ""
    assert [f.id for f in st._float_panes()] == ["timer"]


# ── 3.65 timer 浮卡与推导的边界 ──

def test_timer_never_in_aux_panes():
    # timer 无内容列表,永不产生卫星辅点(浮卡走 float_panes)
    st = FakeState(focus="web:0", web_urls=["https://a.com"], timer="300:泡面")
    assert [a for a in st._aux_panes() if a.kind == "timer"] == []
    assert [f.id for f in st._float_panes()] == ["timer"]


def test_timer_float_yields_when_boosted():
    # boost 把 timer 请上舞台时浮卡让位(不双显)
    st = FakeState(timer="60", boost="timer")
    assert st._stage_ids() == ["timer"]
    assert st._float_panes() == []


def test_timer_not_float_when_empty():
    st = FakeState(focus="web:0", web_urls=["https://a.com"], timer="")
    assert st._float_panes() == []


# ── 3.66 float_panels(引用驱动的悬浮面板:genimg 进度卡等)──

def test_float_panels_shows_panel_card():
    # 挂卡不碰焦点:全景态也浮着,AuxItem 带 PaneSpec 的 url
    st = FakeState(float_panels=["genimg"])
    items = st._float_panes()
    assert [(f.id, f.kind, f.field) for f in items] == [("genimg", "panel", "float_panels")]
    assert items[0].url == next(p.url for p in DEFAULT_PANES if p.id == "genimg")


def test_float_panels_keeps_focus_alongside_content():
    # 生图等待期主线内容不被打断:焦点仍在 text,进度卡浮着
    st = FakeState(focus="text:0", texts=["a"], float_panels=["genimg"])
    assert st.focus == "text:0"
    assert st._stage_ids() == ["text:0"]
    assert [f.id for f in st._float_panes()] == ["genimg"]


def test_float_panels_coexists_with_timer():
    # 两个触发源并存:timer 值驱动在前,panel 引用驱动在后
    st = FakeState(timer="60", float_panels=["genimg"])
    assert [f.id for f in st._float_panes()] == ["timer", "genimg"]


def test_float_panels_unknown_id_not_rendered():
    # 未注册 id 不渲染(快照里字段值原样可见,AI 自纠),不影响合法项
    st = FakeState(float_panels=["nonsense", "genimg"])
    assert [f.id for f in st._float_panes()] == ["genimg"]


def test_float_panels_yields_when_boosted():
    # boost 请上舞台时浮卡让位(不双显),与 timer 同款
    st = FakeState(float_panels=["genimg"], boost="genimg")
    assert st._stage_ids() == ["genimg"]
    assert st._float_panes() == []


def test_float_panels_counts_into_has_aux():
    st = FakeState(float_panels=["genimg"])
    assert st._has_aux() == "1"
    assert FakeState()._has_aux() == ""


def test_aux_panes_excludes_stage_instances():
    # 卫星 = 非舞台实例:tile 焦点带同级平铺上台,台上全员不出现在辅点
    st = FakeState(focus="text:1", texts=["a", "b"], web_urls=["https://a.com"])
    assert st._stage_ids() == ["text:0", "text:1"]
    assert [a.id for a in st._aux_panes()] == ["web:0"]


# ── 3.66 场景推导(_stage_ids:体量三级制核心)──

def test_stage_focus_exclusive():
    # 舞台级焦点独占舞台,其余全员卫星
    st = FakeState(focus="video:0", videos=["v"], texts=["a", "b"])
    assert st._stage_ids() == ["video:0"]
    assert {a.id for a in st._aux_panes()} == {"text:0", "text:1"}


def test_tile_focus_tiles_up_to_cap():
    # 并列级焦点带同级实例平铺,上限 TILE_CAP=4,显示顺序 = arrival(空间记忆)
    st = FakeState(focus="text:0", texts=["a", "b"], images=[object()])
    assert st._stage_ids() == ["text:0", "text:1", "image:0"]


def test_fifth_tile_evicts_oldest():
    # 第 5 个 tile 到场:按 arrival 淘汰最旧的下台变卫星(3 窗上二下一,4 窗 2×2)
    st = FakeState(focus="text:4", texts=["a", "b", "c", "d", "e"],
                   arrival=["text:0", "text:1", "text:2", "text:3", "text:4"])
    assert st._stage_ids() == ["text:1", "text:2", "text:3", "text:4"]
    assert [a.id for a in st._aux_panes()] == ["text:0"]


def test_tile_stage_excludes_stage_tier():
    # 平铺补位只收 tile:video(舞台级)不来凑
    st = FakeState(focus="text:0", texts=["a"], videos=["v"])
    assert st._stage_ids() == ["text:0"]


def test_float_focus_empty_stage():
    # 悬浮级焦点不成台(遗留 focus 值兜底)
    st = FakeState(focus="timer", timer="60")
    assert st._stage_ids() == []


def test_panel_focus_joins_tiling_last():
    # 裸 id 焦点(panel)不在 arrival,参与平铺排末位
    st = FakeState(focus="agenda", texts=["a"])
    assert st._stage_ids() == ["text:0", "agenda"]


def test_stage_items_web_blocked():
    # StageItem 物化:拒嵌前缀摘掉进 url,blocked 置位
    st = FakeState(focus="web:0", web_urls=["blocked://https://x.com"])
    items = st._stage_items()
    assert (items[0].kind, items[0].blocked, items[0].url) == ("web", True, "https://x.com")


def test_stage_items_panel_url():
    # panel 焦点:iframe 源取注册表 url
    st = FakeState(focus="agenda")
    items = st._stage_items()
    assert items[0].kind == "panel"
    assert items[0].url.startswith("http://127.0.0.1:")


# ── 3.68 boost(语义级升降级 override)──

def test_boost_single_overrides_focus():
    # 单 id 独占舞台,压过焦点推导
    st = FakeState(focus="video:0", videos=["v"], images=[object()], boost="image:0")
    assert st._stage_ids() == ["image:0"]


def test_boost_pair_side_by_side():
    # 双 id 并排分屏(含双舞台级)
    st = FakeState(focus="text:0", texts=["a"],
                   videos=["v1", "v2"], boost="video:0 video:1")
    assert st._stage_ids() == ["video:0", "video:1"]


def test_boost_invalid_ids_fallback():
    # boost 全失效 → 回纯推导
    st = FakeState(focus="text:0", texts=["a"], boost="image:5")
    assert st._stage_ids() == ["text:0"]


def test_sync_boost_cleans_removed():
    st = FakeState(texts=["a"], boost="image:0 text:0")
    st._sync_boost()
    assert st.boost == "text:0"


# ── 3.685 无效焦点守卫 + 字段名归一化(实机 bad case:set_focus t="folders:0")──

def test_invalid_focus_never_staged():
    # 垃圾焦点(手滑拼错 kind)不产未知壳窗:舞台空,内容全员卫星
    st = FakeState(focus="vdeo:9", texts=["a"])
    assert st._stage_ids() == []
    assert [a.id for a in st._aux_panes()] == ["text:0"]


def test_dangling_instance_focus_not_staged():
    # 悬空实例索引(text:5 但只有 1 个)不上台
    st = FakeState(focus="text:5", texts=["a"])
    assert st._stage_ids() == []


def test_bare_unregistered_focus_not_staged():
    st = FakeState(focus="nonsense", texts=["a"])
    assert st._stage_ids() == []


def test_bare_registered_focus_staged():
    # 裸内容类型焦点(text 空窗)是合法路径:注册 pane 即可上台
    st = FakeState(focus="text")
    assert st._stage_ids() == ["text"]


def test_normalize_field_name_focus():
    # AI 写字段名 folders:0 → 归一化为 pane id folder:0,正常上台
    st = FakeState(focus="folders:0", folders=["/tmp"])
    st._normalize_scene_ids()
    assert st.focus == "folder:0"
    assert st._stage_ids() == ["folder:0"]


def test_normalize_bare_field_name():
    st = FakeState(focus="texts")
    st._normalize_scene_ids()
    assert st.focus == "text"


def test_normalize_boost_tokens():
    st = FakeState(images=[object(), object()], boost="images:0 images:1")
    st._normalize_scene_ids()
    assert st.boost == "image:0 image:1"


def test_normalize_scroll_id():
    st = FakeState(texts=["a"], scroll="texts:0 down")
    st._normalize_scene_ids()
    assert st.scroll == "text:0 down"


def test_normalize_leaves_valid_ids():
    st = FakeState(focus="text:0", texts=["a"], boost="text:0", scroll="text:0 down")
    st._normalize_scene_ids()
    assert (st.focus, st.boost, st.scroll) == ("text:0", "text:0", "text:0 down")


# ── 3.687 folder 辅点卡携带条目(降级不失信息量)──

def test_aux_folder_carries_entries(tmp_path):
    for i in range(12):
        (tmp_path / f"f{i:02d}.txt").write_text("x")
    # 舞台级焦点独占舞台 → folder 降级卫星
    st = FakeState(focus="video:0", videos=["v"], folders=[str(tmp_path)])
    st._sync_folder_views()
    aux = [a for a in st._aux_panes() if a.kind == "folder"][0]
    assert aux.folder_path == str(tmp_path)
    assert aux.folder_missing is False
    # 卡片 3 列 × 3 行,截前 9 条
    assert len(aux.folder_entries) == 9


def test_aux_folder_missing_path():
    st = FakeState(focus="video:0", videos=["v"], folders=["/no/such/dir"])
    st._sync_folder_views()
    aux = [a for a in st._aux_panes() if a.kind == "folder"][0]
    assert aux.folder_missing is True
    assert aux.folder_entries == []


# ── 3.6875 卫星在场信号(舞台上限收缩的 CSS 开关)──

def test_has_aux_with_satellite():
    st = FakeState(focus="video:0", videos=["v"], texts=["t"])
    assert st._has_aux() == "1"


def test_has_aux_with_float_only():
    st = FakeState(focus="video:0", videos=["v"], timer="60")
    assert st._has_aux() == "1"


def test_has_aux_empty_when_all_staged():
    st = FakeState(focus="video:0", videos=["v"])
    assert st._has_aux() == ""


# ── 3.688 scroll 命令(重触发序号)──

def test_scroll_seq_bumps_on_each_set():
    # 同一命令连发两次,seq 递增两次 → JS 桥值必变,可重触发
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


# ── 3.6885 ping 命令(瞬时强调,同 scroll 重触发模式)──

def test_ping_seq_bumps_on_each_set():
    # 同一强调连发两次也要重触发(桥值必变)
    st = FakeState()
    for _ in range(2):
        st.ping = "image:1"
        st._sync_scroll(SetEvent(field="ping", data="image:1"))
    assert st.ping_seq == 2


def test_ping_seq_no_bump_on_clear():
    st = FakeState(ping="")
    st._sync_scroll(ClearEvent(field="ping"))
    assert st.ping_seq == 0


def test_normalize_ping_id():
    # AI 写字段名 images:1 → 归一化为 pane id image:1,档位原样保留
    st = FakeState(images=[object(), object()], ping="images:1 glow")
    st._normalize_scene_ids()
    assert st.ping == "image:1 glow"


def test_normalize_ping_bare_id():
    st = FakeState(texts=["a"], ping="texts:0")
    st._normalize_scene_ids()
    assert st.ping == "text:0"


# ── 3.69 arrival 追踪(实例身份随增删修复)──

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
    # 删中间实例:同 kind 更高索引左移,boost 同步修复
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
    # 整列表替换:旧实例身份不可考,按新列表顺序重建
    st = FakeState(texts=["x", "y", "z"], images=[object()],
                   arrival=["image:0", "text:0"])
    st._sync_arrival(SetEvent(field="texts", data=["x", "y", "z"]), pre=1)
    assert st.arrival == ["image:0", "text:0", "text:1", "text:2"]


def test_arrival_noop_events_ignored():
    # 越界 remove / 空列表 pop 是 no-op,arrival 不动
    st = FakeState(texts=["a"], arrival=["text:0"])
    st._sync_arrival(RemoveEvent(field="texts", index=5), pre=1)
    st._sync_arrival(PopEvent(field="images"), pre=0)
    assert st.arrival == ["text:0"]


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
    # 默认 pane 的 kind 均有内置渲染分支（_stage_cell 的 rx.match 各臂）
    assert [p.kind for p in DEFAULT_PANES] == [
        "text", "image", "diagram", "chart", "video", "web", "folder",
        "panel", "panel", "panel", "timer",
    ]


def test_default_pane_tiers():
    # 体量三级制注册:video/web 舞台级,timer/genimg 悬浮级,其余并列级
    assert {p.id: p.tier for p in DEFAULT_PANES} == {
        "text": "tile", "image": "tile", "diagram": "tile", "chart": "tile",
        "video": "stage", "web": "stage",
        "folder": "tile", "agenda": "tile", "email": "tile",
        "genimg": "float", "timer": "float",
    }


def test_panel_panes_have_urls():
    # panel 类 pane 的 iframe 源:PaneSpec 默认值即服务发现
    urls = {p.id: p.url for p in DEFAULT_PANES if p.kind == "panel"}
    assert set(urls) == {"agenda", "email", "genimg"}
    assert all(u.startswith("http://") for u in urls.values())


def test_default_pane_rings():
    # 内环(0) = 流式内容，外环(1) = 窗口/工具
    assert {p.id: p.ring for p in DEFAULT_PANES} == {
        "text": 0, "image": 0, "diagram": 0, "chart": 0, "video": 0,
        "web": 1, "folder": 1, "agenda": 1, "email": 1, "genimg": 1, "timer": 1,
    }


def test_pane_spec_defaults():
    p = PaneSpec(id="foo", label="自定义")
    assert p.kind == "shell"
    assert p.icon == "·"
    assert p.ring == 0
    assert p.url == ""
    assert p.tier == "tile"
