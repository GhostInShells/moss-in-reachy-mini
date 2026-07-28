"""Home 主布局 —— 心核 + 三维应用光环 + 毛玻璃多窗口。

空间模型:
- 心核(canvas 球体)永远在最底层呼吸,随 orb_mood 变换颜色与形态;
  有焦点窗口时缩小退后,成为毛玻璃背后活着的背景。
- 无焦点时,panes 以三维倾斜轨道环绕心核公转(icon-only,悬停浮出标签);
  轨道有两条:内环正转、外环反向公转且反向倾斜(ring 字段决定归属):
  转到后侧的图标缩小、变暗、轻微失焦,但轨道纵向半径大于球体投影半径,
  几何上从球的上缘外侧经过,永远不被真正遮挡。
  canvas 里画同参数的椭圆轨道线,后段被球体遮住、前段明亮——3D 感由轨道线承担。
- 有焦点时,焦点窗以毛玻璃大窗居于屏幕正中(与心核同心),
  其余内容实例成为辅点小窗,环绕焦点窗按「槽位 + 种子抖动」散布——
  永不重叠、带缓慢漂浮,同一实例的位置稳定(空间记忆)。

内容模型(内容即实例):
- 每类内容一个列表字段(texts / images / videos / web_urls),
  列表的每个元素就是一个可聚焦的窗口实例,同类内容可开任意多个。
- focus 取值:"kind:index" 指向某个内容实例;裸 id 表示该类型空窗或
  自定义 shell pane;"" 为全景。
- 轨道图标仍是类型级(4 个 + 自定义),角标显示实例数量,
  聚焦切换由 AI 命令驱动。

注意力模型(体量三级制:一个指针 + 一条纯函数推导):
- 每类 pane 有内在体量等级(PaneSpec.tier):舞台级 stage 独占舞台
  (video/web);并列级 tile 可共享舞台、最多 TILE_CAP 个平铺
  (text/image/folder/panel);悬浮级 float 永不进舞台(timer),
  活跃即常驻浮卡——全景态也浮着,不需要焦点。
- focus 是唯一存储的注意力指针,舞台构成由纯函数推导(_stage_ids):
  焦点实例上台;tile 焦点时按 arrival 最近的同级实例补足平铺;
  其余内容实例降为卫星辅点。
- 内容冒头按等级:新实例等级 ≥ 焦点所在等级才抢焦点(视频到场抢台,
  文本在视频台下进场即卫星);实例被删除后焦点钳到同类末尾,
  同类清空则按 arrival 晋升最近实例(浮卡永不晋升)。
- boost 是实例级 override(AI 语义命令「放大/并排」):1 个实例 id
  独占舞台,2 个空格分隔并排分屏,清空恢复纯推导;失效 id 自动清理。
- arrival(AI 隐身)记录实例到达顺序:平铺淘汰最旧、显示顺序稳定
  (空间记忆),索引随删除事件同步修复。
- 用户点击与 AI 命令共用同一条事件总线,AI 看到的快照与用户操作始终一致。

AI 向的使用说明维护在同目录 LAYOUT.md(正文注入模型上下文),本文件的
docstring 只面向开发者。
"""

import asyncio
import logging
from pathlib import Path

import reflex as rx

from viewkit.events import (
    AppendEvent,
    ClearEvent,
    EventModel,
    ImageLocator,
    PopEvent,
    RemoveEvent,
    ReplaceEvent,
    SetEvent,
    VideoLocator,
)
from viewkit.helpers.folder_scan import FolderView, diff_folder, scan_folder
from viewkit.helpers.mixin import LayoutMixin
from viewkit.layouts.home.components import focus_area, headline_layer, orbit, topbar, web_layer
from viewkit.layouts.home.panes import (
    CONTENT_FIELD_PANES,
    DEFAULT_PANES,
    PANE_CONTENT_FIELDS,
    TIER_RANK,
    TILE_CAP,
    WEB_BLOCKED_PREFIX,
    AuxItem,
    ChipView,
    HeadlineItem,
    NoteItem,
    PaneSpec,
    StageItem,
    WebSlot,
)
from viewkit.layouts.home.webembed import frame_block_reason
from viewkit.runtime.bus import QUEUE

logger = logging.getLogger(__name__)

# 场景推导 var 的显式依赖集(动态 getattr 让自动追踪失明)
_SCENE_DEPS = [
    "focus", "boost", "arrival", "panes",
    "texts", "images", "diagrams", "charts",
    "videos", "web_urls", "folders", "folder_views", "timer", "float_panels", "notes",
]

_ASSETS = Path(__file__).parent
# 心核动画 JS 与样式:真文件便于高亮/lint/diff。改 orb.js 必须递增其内的 VER。
_ORB_JS = (_ASSETS / "orb.js").read_text(encoding="utf-8")
_HOME_CSS = (_ASSETS / "home.css").read_text(encoding="utf-8")


# 注入方式:不用 rx.script —— 它经 react-helmet 且 defer=True,head 变更在
# rAF 回调里提交;QtWebEngine 隐藏页(MOSHI 壳后台预热)挂起 rAF,脚本会
# 永远进不了 <head>。这里用 defer=False 的 Helmet 强制同步提交。
class _HelmetSync(rx.Component):
    library = "react-helmet@6.1.0"
    tag = "Helmet"

    defer: rx.Var[bool]


async def _probe_web_embed(url: str) -> None:
    """异步后置探测:站点拒绝内嵌(X-Frame-Options/CSP)时,把 web_urls 中的
    URL 原地替换为 blocked:// 标记。值寻址(ReplaceEvent),不受索引漂移影响;
    窗口先开(loading 蒙层下),确认拒嵌后前端换渲染拒嵌卡片。"""
    reason = await frame_block_reason(url)
    if reason:
        logger.info("web embed blocked: %s (%s)", url, reason)
        QUEUE.put_nowait(ReplaceEvent(
            field="web_urls", old=url, new=WEB_BLOCKED_PREFIX + url,
        ))


class OrbMoodMixin(rx.State, mixin=True):
    """心核状态 mixin —— 刻意不写在 HomeLayout 的 annotations 里。

    event_generator.build() 和 LayoutSnapshot 都按
    layout State 的 __annotations__ 扫描字段;mixin 字段不进子类
    annotations,因此 orb_mood 不生成 AI 命令、不进状态快照,
    对模型完全不可见。状态切换由运行时(Topic 原生)驱动。
    """

    # 心核状态:idle / listening / thinking / speaking / executing,未知值回退 idle
    orb_mood: str = "idle"


class FolderViewMixin(rx.State, mixin=True):
    """文件夹条目视图 mixin —— 与 OrbMoodMixin 同款的 AI 隐身模式。

    mixin 字段不进 HomeLayout 的 __annotations__,因此 folder_views
    不生成 AI 命令、不进状态快照:AI 面只有路径列表 folders,
    条目与 diff 状态是纯渲染数据,由 layout_poller 周期驱动。
    """

    # path → 最新 FolderView(含条目 diff 状态),整体重赋值触发前端更新
    folder_views: dict[str, FolderView] = {}


class SceneMixin(rx.State, mixin=True):
    """场景推导内部状态 mixin —— 与 OrbMoodMixin 同款的 AI 隐身模式。

    arrival 记录内容实例的到达顺序("kind:index" 列表):平铺溢出淘汰
    最旧、平铺显示顺序稳定(空间记忆)。索引随删除类事件在 _sync_arrival
    中同步修复。AI 面只需 focus/boost,推导规则在 LAYOUT.md 说明。
    """

    arrival: list[str] = []

    # scroll 命令的重触发序号:同一滚动命令连发两次,桥值也要变(JS 按值比对)
    scroll_seq: int = 0

    # ping 命令的重触发序号(同 scroll_seq 模式)
    ping_seq: int = 0

    # chart_action 命令的重触发序号(同 scroll_seq 模式)
    chart_action_seq: int = 0


class PaneRegistryMixin(rx.State, mixin=True):
    """面板类型注册表 mixin —— 与 OrbMoodMixin 同款的 AI 隐身模式。

    panes 是渲染基础设施(pane 类型定义/轨道/体量等级),不是内容数据。
    对 AI 完全不可见:不生成命令、不进状态快照。注册表由 DEFAULT_PANES
    静态定义,运行时不需要 AI 增删改。
    """

    panes: list[PaneSpec] = DEFAULT_PANES


class HomeLayout(rx.ComponentState, OrbMoodMixin, FolderViewMixin, SceneMixin, PaneRegistryMixin, LayoutMixin):
    """Home 主布局(内容即实例:每个列表元素 = 一个可聚焦窗口,同类可开多个)。

    AI 向使用说明见同目录 LAYOUT.md;字段命令面由 event_generator 按
    annotations 自动生成。
    """

    # 注意力:focus 是唯一存储的注意力指针,舞台构成由体量三级制纯函数推导
    focus: str = ""

    # 语义级升降级 override:1 个实例 id = 独占舞台;2 个空格分隔 = 并排分屏;
    # 空 = 纯推导。失效 id 每次事件后自动清理。
    boost: str = ""

    # 内容实例列表:每个元素 = 一个窗口
    texts: list[str] = []
    # 存资源 URL 而非 PIL 对象:大图 base64 进 websocket 增量会拖垮传输
    images: list[ImageLocator] = []
    # 结构图:Mermaid 源码(流程图/思维导图/时序图…),客户端乐观重渲染
    diagrams: list[str] = []
    # 数据图:ECharts option(折线/饼/雷达…),整 spec 原子投放。
    # dict 而非 str:CTML 对属性值 literal_eval,JSON 属性到达命令时天然是 dict,
    # 声明 str 会被框架 str(dict) 强转成 Python repr(前端 JSON.parse 必挂)。
    charts: list[dict] = []
    videos: list[VideoLocator] = []
    web_urls: list[str] = []
    folders: list[str] = []

    # 纯文本便签:仅浮动级,永不进舞台,支持大小/加粗/斜体
    notes: list[NoteItem] = []

    # 影院大字:全屏覆盖层,最新一行居中巨字压场,旧行退居上/下缘小字;
    # 独立于三级体量制,不参与焦点/舞台推导(_SCENE_DEPS 无须包含)
    headlines: list[HeadlineItem] = []

    # 倒计时:"秒" 或 "秒:标签"(如 "300:泡面");前端 deadline 制走字,归零脉冲
    timer: str = ""

    # 激活中的悬浮面板 id(如 "genimg"):值 = float tier 的 panel pane id,
    # 挂/收进度卡即 append/remove。字段按机制命名,不绑生图语义。
    float_panels: list[str] = []

    # 滚动命令:"实例id 方向",方向 down|up|top|bottom(如 "text:0 down");
    # 前端执行后停在目标位置,值本身只记录最后一次滚动操作
    scroll: str = ""

    # 瞬时强调:"实例id" 或 "实例id 档位",档位 pulse(默认)|glow;
    # 目标窗口闪跳几秒后自动回位,值本身只记录最后一次强调
    ping: str = ""

    # 图表交互:"chart:N highlight D" 高亮系列 0 的第 D 个数据点(D 从 0 起);
    # "chart:N highlight D S" 指定系列 S;"chart:N downplay" 取消所有高亮。
    # 效果与鼠标悬浮完全一致(ECharts emphasis 动画)
    chart_action: str = ""

    @classmethod
    def name(cls) -> str:
        return "home"

    # ── 后端辅助(不进前端)──
    def _parse_focus(self) -> tuple[str, int]:
        """focus → (kind, index);非实例焦点 index 为 -1。"""
        kind, sep, idx = self.focus.partition(":")
        if sep:
            try:
                return kind, int(idx)
            except ValueError:
                return kind, -1
        return kind, -1

    def _count_for(self, pane_id: str) -> int:
        field = PANE_CONTENT_FIELDS.get(pane_id)
        if not field:
            return 0
        val = getattr(self, field, None)
        return len(val) if isinstance(val, list) else 0

    # ── 推导(不存储)──
    # 动态 getattr 让自动依赖追踪失明,所有内容字段须显式声明 deps
    def _tier_of(self, pane_id: str) -> str:
        return next((p.tier for p in self.panes if p.id == pane_id), "tile")

    def _valid_instance(self, iid: str) -> bool:
        """实例 id 是否仍在场:"kind:index" 查列表范围;裸 id 查 panel 注册/活跃 timer。"""
        kind, sep, idx = iid.partition(":")
        if sep:
            field = PANE_CONTENT_FIELDS.get(kind)
            if not field:
                return False
            try:
                i = int(idx)
            except ValueError:
                return False
            return 0 <= i < len(getattr(self, field))
        if iid == "timer":
            return bool(self.timer)
        return any(p.id == iid and p.kind == "panel" for p in self.panes)

    def _stageable(self, iid: str) -> bool:
        """id 可否上台:实例 id 须在场;裸 id 须是注册 pane(空窗/panel 路径)。"""
        kind, sep, _ = iid.partition(":")
        if sep:
            return self._valid_instance(iid)
        return any(p.id == iid for p in self.panes)

    # ── 场景推导(体量三级制核心,纯函数)──
    def _stage_ids(self) -> list[str]:
        """舞台构成:boost 压过一切;否则焦点上台,tile 焦点补足平铺。"""
        boosted = [i for i in self.boost.split() if self._valid_instance(i)][:2]
        if boosted:
            return boosted
        # 非法焦点(悬空实例/未注册 id)永不上台,否则渲染出无内容的未知壳窗
        if not self.focus or not self._stageable(self.focus):
            return []
        tier = self._tier_of(self._parse_focus()[0])
        if tier == "float":
            return []
        if tier == "stage":
            return [self.focus]
        # tile:焦点 + 按 arrival 最近的其他 tile 实例,补足 TILE_CAP(溢出者即卫星)
        chosen = {self.focus}
        for iid in reversed(self.arrival):
            if len(chosen) >= TILE_CAP:
                break
            if iid in chosen or not self._valid_instance(iid):
                continue
            if self._tier_of(iid.partition(":")[0]) == "tile":
                chosen.add(iid)
        # 显示顺序 = arrival 顺序(空间记忆);裸 id 焦点(panel)不在 arrival,排末位
        ordered = [iid for iid in self.arrival if iid in chosen]
        if self.focus not in ordered:
            ordered.append(self.focus)
        return ordered

    def _stage_items(self) -> list[StageItem]:
        labels = {p.id: p.label for p in self.panes}
        items: list[StageItem] = []
        for iid in self._stage_ids():
            kind, sep, idx_s = iid.partition(":")
            if not sep:
                spec = next((p for p in self.panes if p.id == iid), None)
                items.append(StageItem(
                    id=iid, kind=spec.kind if spec else iid,
                    label=labels.get(iid, iid), url=spec.url if spec else "",
                ))
                continue
            idx = int(idx_s)
            item = StageItem(id=iid, kind=kind, index=idx, label=f"{labels.get(kind, kind)} {idx + 1}")
            if kind == "web":
                raw = self.web_urls[idx]
                item.blocked = raw.startswith(WEB_BLOCKED_PREFIX)
                item.url = raw.removeprefix(WEB_BLOCKED_PREFIX)
            elif kind == "folder":
                path = self.folders[idx]
                view = self.folder_views.get(path) or FolderView(path=path)
                item.folder_path = view.path
                item.folder_missing = view.missing
                item.folder_entries = view.entries
            items.append(item)
        return items

    @rx.var(deps=_SCENE_DEPS)
    def stage_panes(self) -> list[StageItem]:
        return self._stage_items()

    @rx.var(deps=_SCENE_DEPS)
    def stage_count(self) -> int:
        return len(self._stage_ids())

    # ── 常驻 web iframe 层(seat 模式)──
    # iframe 永不卸载/换父(那是仅有的两个浏览器重载触发点):焦点窗/辅点卡只
    # 渲染空座位,iframe 全部住在常驻层里,由 orb.js 每帧贴到座位几何上。
    def _web_slots(self) -> list[WebSlot]:
        return [
            WebSlot(index=i, url=u.removeprefix(WEB_BLOCKED_PREFIX))
            for i, u in enumerate(self.web_urls)
        ]

    @rx.var(deps=["web_urls"])
    def web_slots(self) -> list[WebSlot]:
        """常驻层数据源:src 恒为真实 URL,拒嵌标记替换不改 src、不重载。"""
        return self._web_slots()

    # FolderView 整体作 var 会撞 Reflex ObjectVar 的 .entries() 方法
    # (属性访问返回 bound method 而非字段),folder 条目在 _stage_items
    # 中摊平进 StageItem,此处无独立 folder var。

    @rx.var(deps=["panes", "texts", "images", "diagrams", "charts", "videos", "web_urls", "folders"])
    def chips_view(self) -> list[ChipView]:
        """轨道图标数据源:类型 + 实例数量角标。"""
        return [
            ChipView(
                id=p.id, label=p.label, icon=p.icon, kind=p.kind, ring=p.ring,
                count=self._count_for(p.id),
            )
            for p in self.panes
        ]

    def _aux_panes(self) -> list[AuxItem]:
        """降级卫星 = 非舞台的内容实例(悬浮级另走 float_panes,永不在此)。"""
        labels = {p.id: p.label for p in self.panes}
        on_stage = set(self._stage_ids())
        items = []
        for kind, field in PANE_CONTENT_FIELDS.items():
            if self._tier_of(kind) == "float":
                continue
            values = getattr(self, field)
            for i in range(len(values)):
                iid = f"{kind}:{i}"
                if iid in on_stage:
                    continue
                item = AuxItem(
                    id=iid, kind=kind, index=i, field=field,
                    label=f"{labels.get(kind, kind)} {i + 1}",
                )
                if kind == "web":
                    item.blocked = values[i].startswith(WEB_BLOCKED_PREFIX)
                    item.url = values[i].removeprefix(WEB_BLOCKED_PREFIX)
                elif kind == "folder":
                    view = self.folder_views.get(values[i]) or FolderView(path=values[i])
                    item.folder_path = view.path
                    item.folder_missing = view.missing
                    # 卡片 360px 宽 3 列,截前 9 条(3 行)够传达「里面有什么」
                    item.folder_entries = view.entries[:9]
                items.append(item)
        return items

    @rx.var(deps=_SCENE_DEPS)
    def aux_panes(self) -> list[AuxItem]:
        return self._aux_panes()

    def _float_panes(self) -> list[AuxItem]:
        """悬浮级常驻卡:活跃即在场(全景态也浮着),被 boost 上台时让位。

        两个触发源:timer 值驱动(内容即字段值,保持特判);float_panels
        引用驱动(内容在 app 面板页里,字段只存 pane id)。
        """
        on_stage = set(self._stage_ids())
        items: list[AuxItem] = []
        if self.timer and "timer" not in on_stage:
            label = next((p.label for p in self.panes if p.id == "timer"), "计时器")
            items.append(AuxItem(id="timer", kind="timer", index=-1, field="timer", label=label))
        for i in range(len(self.notes)):
            iid = f"note:{i}"
            if iid in on_stage:
                continue
            label = next((p.label for p in self.panes if p.id == "note"), "便签")
            items.append(AuxItem(id=iid, kind="note", index=i, field="notes", label=label))
        for pid in self.float_panels:
            if pid in on_stage:
                continue
            spec = next((p for p in self.panes if p.id == pid and p.kind == "panel"), None)
            if spec is None:
                continue  # 未注册 id:不渲染,快照里字段值原样可见,AI 自纠
            items.append(AuxItem(
                id=spec.id, kind="panel", index=-1, field="float_panels",
                label=spec.label, url=spec.url,
            ))
        return items

    @rx.var(deps=_SCENE_DEPS)
    def float_panes(self) -> list[AuxItem]:
        return self._float_panes()

    def _has_aux(self) -> str:
        """有卫星在场("1"/""):舞台上限收一档,给环带留呼吸空间。"""
        return "1" if (self._aux_panes() or self._float_panes()) else ""

    @rx.var(deps=_SCENE_DEPS)
    def has_aux(self) -> str:
        return self._has_aux()

    # ── LayoutMixin 覆写:通用 reducer 之后做跨字段联动 ──
    def apply_event(self, event: EventModel) -> None:
        field = getattr(event, "field", "")
        pre = len(getattr(self, field)) if field in CONTENT_FIELD_PANES else -1
        super().apply_event(event)
        self._normalize_scene_ids()
        self._sync_scroll(event)
        self._sync_arrival(event, pre)
        self._sync_focus(event)
        self._sync_boost()

    @staticmethod
    def _normalize_id(iid: str) -> str:
        """宽容解析:kind 段写成字段名(folders/texts/...)时重写为 pane id。"""
        kind, sep, idx = iid.partition(":")
        pane_id = CONTENT_FIELD_PANES.get(kind)
        if pane_id is None:
            return iid
        return f"{pane_id}:{idx}" if sep else pane_id

    def _normalize_scene_ids(self) -> None:
        """focus/boost/scroll/ping 中的字段名 token 归一化为 pane id(AI 的自然错误,直接宽容)。"""
        self.focus = self._normalize_id(self.focus)
        if self.boost:
            self.boost = " ".join(self._normalize_id(i) for i in self.boost.split())
        if self.scroll:
            iid, _, rest = self.scroll.partition(" ")
            self.scroll = f"{self._normalize_id(iid)} {rest}".strip()
        if self.ping:
            iid, _, rest = self.ping.partition(" ")
            self.ping = f"{self._normalize_id(iid)} {rest}".strip()
        if self.chart_action:
            iid, _, rest = self.chart_action.partition(" ")
            self.chart_action = f"{self._normalize_id(iid)} {rest}".strip()

    def _sync_scroll(self, event: EventModel) -> None:
        """命令重触发序号:同一命令连发两次,桥值也要变(JS 按值比对)。"""
        field = getattr(event, "field", "")
        if field == "scroll" and self.scroll:
            self.scroll_seq += 1
        if field == "ping" and self.ping:
            self.ping_seq += 1
        if field == "chart_action" and self.chart_action:
            self.chart_action_seq += 1

    def _sync_arrival(self, event: EventModel, pre: int) -> None:
        """arrival/boost 的实例身份修复:增删事件后保持 id 与列表元素对应。

        pre 是事件应用前的列表长度,用来区分 no-op(越界 remove、空列表 pop)。
        """
        pane_id = CONTENT_FIELD_PANES.get(getattr(event, "field", ""))
        if pane_id is None:
            return
        n = len(getattr(self, event.field))
        if isinstance(event, AppendEvent):
            if n > pre:
                self.arrival.append(f"{pane_id}:{n - 1}")
        elif isinstance(event, PopEvent):
            if pre > 0:
                self._drop_instance(pane_id, pre - 1)
        elif isinstance(event, RemoveEvent):
            if 0 <= event.index < pre:
                self._drop_instance(pane_id, event.index)
        elif isinstance(event, ClearEvent):
            self.arrival = [i for i in self.arrival if i.partition(":")[0] != pane_id]
        elif isinstance(event, SetEvent):
            # 整列表替换:旧实例身份不可考,该 kind 按新列表顺序重建
            kept = [i for i in self.arrival if i.partition(":")[0] != pane_id]
            self.arrival = kept + [f"{pane_id}:{k}" for k in range(n)]

    def _drop_instance(self, kind: str, idx: int) -> None:
        """从 arrival/boost 删除实例 id,同 kind 更高索引左移一位。"""
        def remap(iid: str) -> str | None:
            k, sep, s = iid.partition(":")
            if not sep or k != kind:
                return iid
            try:
                i = int(s)
            except ValueError:
                return iid
            if i == idx:
                return None
            return f"{k}:{i - 1}" if i > idx else iid

        self.arrival = [r for i in self.arrival if (r := remap(i)) is not None]
        if self.boost:
            self.boost = " ".join(r for i in self.boost.split() if (r := remap(i)) is not None)

    def _sync_boost(self) -> None:
        """清理 boost 中失效/超额的 id,防止残留 id 误指后来的新实例。"""
        if not self.boost:
            return
        kept = [i for i in self.boost.split() if self._valid_instance(i)][:2]
        cleaned = " ".join(kept)
        if cleaned != self.boost:
            self.boost = cleaned

    def _sync_focus(self, event: EventModel) -> None:
        """内容冒头 + 焦点修复。直接改 self,快照由事后全量投影同步。

        - 冒头按等级:新内容实例到达(AppendEvent),其体量等级 ≥ 焦点所在
          等级才抢焦点(视频到场抢台;文本在视频台下进场即卫星)。
        - 修复:焦点实例被删(remove/pop/clear)后索引悬空,
          钳到同类末尾实例;同类清空则按 arrival 晋升最近实例,
          没有才回全景。
        - timer 是悬浮级:浮卡由推导常驻,永不进舞台、不碰焦点。
        """
        field = event.field
        if field == "timer":
            return
        pane_id = CONTENT_FIELD_PANES.get(field)
        if pane_id is None:
            return
        if field == "folders":
            # 同步首扫:AI append 后立即有条目可看,不等 poller 周期
            self._sync_folder_views()
        n = len(getattr(self, field))
        if isinstance(event, AppendEvent) and n > 0:
            if field == "web_urls":
                url = self.web_urls[-1]
                if url and not url.startswith(WEB_BLOCKED_PREFIX):
                    asyncio.create_task(_probe_web_embed(url))
            cur_rank = (
                TIER_RANK.get(self._tier_of(self._parse_focus()[0]), 1)
                if self.focus else -1
            )
            if TIER_RANK.get(self._tier_of(pane_id), 1) >= cur_rank:
                self.focus = f"{pane_id}:{n - 1}"
            return
        if not self.focus:
            if n > 0:
                self.focus = f"{pane_id}:{n - 1}"
            return
        kind, idx = self._parse_focus()
        if kind == pane_id and idx >= n:
            self.focus = f"{pane_id}:{n - 1}" if n > 0 else self._promote_aux()

    def _promote_aux(self) -> str:
        """主窗被关且同类清空:按 arrival 晋升最近的在场实例当新焦点
        (浮卡不在 arrival,永不晋升),没有才回全景。"""
        for iid in reversed(self.arrival):
            if self._valid_instance(iid):
                return iid
        return ""

    # ── 文件夹视图:AI 不可见的渲染数据,扫描/diff 逻辑在 helpers/folder_scan ──
    def _sync_folder_views(self) -> None:
        """按 folders 对齐 folder_views:新路径立即首扫,消失路径丢弃视图。"""
        views = {p: self.folder_views.get(p) or scan_folder(p) for p in self.folders}
        if set(views) != set(self.folder_views):
            self.folder_views = views

    def on_poll(self) -> None:
        """周期钩子(LayoutMixin):layout_poller 调用。重扫 folders 并 diff,
        把文件夹操作行为(增/删/改)翻译成条目状态供 CSS 可视化。"""
        if not self.folders:
            if self.folder_views:
                self.folder_views = {}
            return
        views = {p: diff_folder(self.folder_views.get(p), scan_folder(p)) for p in self.folders}
        if views != self.folder_views:
            self.folder_views = views

    # ── 用户交互:统一走事件总线,与 AI 命令同一条路径 ──
    @rx.event
    def open_instance(self, instance_id: str):
        if instance_id == self.focus:
            return
        QUEUE.put_nowait(SetEvent(field="focus", data=instance_id))

    # ── 渲染 ──
    @classmethod
    def get_component(cls, **props) -> rx.Component:
        return rx.box(
            # 心核画布:永远铺满全屏、垫底,有焦点时由 JS 缩小退后
            rx.el.canvas(id="home-orb", class_name="home-orb-canvas"),
            # state → JS 数据桥:JS 每帧读取,避免 websocket 洪泛
            rx.box(
                id="home-orb-data",
                custom_attrs={
                    "data-mood": cls.orb_mood,
                    "data-focused": rx.cond(cls.stage_count > 0, "1", "0"),
                    "data-focus": cls.focus,
                    "data-timer": cls.timer,
                    "data-scroll": cls.scroll + "#" + cls.scroll_seq.to_string(),
                    "data-ping": cls.ping + "#" + cls.ping_seq.to_string(),
                    "data-chart-action": cls.chart_action + "#" + cls.chart_action_seq.to_string(),
                },
                display="none",
            ),
            topbar(cls),
            # 轨道/星河常驻渲染:聚焦态不熄屏,由上层 dim 遮罩压暗、玻璃窗透出
            orbit(cls),
            rx.box(
                class_name=rx.cond(
                    cls.stage_count > 0, "home-dim home-dim-on", "home-dim"
                ),
            ),
            # 舞台在场或浮卡在场都要渲染焦点区(timer 全景态也浮着)
            rx.cond(
                (cls.stage_count > 0) | (cls.float_panes.length() > 0),
                focus_area(cls),
            ),
            # 常驻 web iframe 层:无条件挂载(全景时 JS 隐藏),切焦点永不重载
            web_layer(cls),
            # 影院大字覆盖层:压在一切内容窗之上(仅次于全屏光效)
            headline_layer(cls),
            _HelmetSync.create(
                rx.el.script(src="/vendor/mermaid.min.js"),
                rx.el.script(src="/vendor/echarts.min.js"),
                rx.el.script(_ORB_JS),
                defer=False,
            ),
            rx.html(f"<style>{_HOME_CSS}</style>"),
            class_name="home-root",
            **props,
        )
