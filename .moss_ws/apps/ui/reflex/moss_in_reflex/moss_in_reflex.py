import asyncio
import importlib
import logging
import os
import signal
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import reflex as rx
from ghoshell_common.contracts import YamlConfig, WorkspaceConfigs, DefaultFileStorage
from ghoshell_moss import PyChannel, Message, Text, Matrix, Observe

from ghoshell_moss.core import ChannelCtx, PyCommand
from ghoshell_moss.core.concepts.channel import ChannelRuntime
from pydantic import Field

from viewkit.events import LayoutEvent, StreamEvent, SetEvent, AppendEvent, UpdateEvent, PopEvent, ClearEvent, RemoveEvent, ReplaceEvent
from viewkit.helpers.layout_snapshot import LayoutSnapshot
from viewkit.runtime.bus import QUEUE
from viewkit.runtime.event_generator import build
from viewkit.runtime.manifest import layout_summary, layout_description

# =========================== System ===========================
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s %(levelname)-5s %(name)s | %(message)s",
    datefmt="%H:%M:%S",
    force=True,
)
logger = logging.getLogger(__name__)


class Config(YamlConfig):
    relative_path = "config.yaml"

    layouts: list[str] = Field(default_factory=list, description="List of layout names")


def _load_config() -> Config:
    config_dir = Path(__file__).parent.absolute()
    store = WorkspaceConfigs(DefaultFileStorage(dir_=str(config_dir)))

    mode_name = os.environ.get("MOSS_MODE_NAME")
    if mode_name and (config_dir / f"config.{mode_name}.yaml").exists():
        Config.relative_path = f"config.{mode_name}.yaml"

    return store.get_or_create(Config())


CONFIG = _load_config()

def load_layouts() -> list:
    """从 config 按 Python 类路径动态加载 Layout 类。"""
    layouts = []
    for module_path in CONFIG.layouts:
        module_name, class_name = module_path.rsplit(".", 1)
        module = importlib.import_module(module_name)
        cls = getattr(module, class_name)
        layouts.append(cls)
        logger.info(f"Loaded layout: {module_path}")
    return layouts

# 外部系统和Reflex系统通信媒介 —— 定义在 viewkit.runtime.bus，
# layout 内的用户交互 handler 与 channel 命令共用同一条队列。

# 注册可用的LAYOUT（从 layouts.toml 动态加载）
LAYOUTS = load_layouts()

# 动态生成LAYOUT运行时
LAYOUT_COMPONENTS = [(l.name(), l.create()) for l in LAYOUTS]
LAYOUT_CHANNEL_STATES = []

for _l, (_n, _lc) in zip(LAYOUTS, LAYOUT_COMPONENTS):
    LAYOUT_CHANNEL_STATES.append(build(_n, _lc.State, QUEUE, description=layout_summary(_l)))

# Layout 状态镜像 — Reflex State 的模块级只读缓存
# self.layout 是权威数据源（持久化，hot-reload 存活），_LAYOUT 是模块级镜像
# moss_listener 同步写，context_messages() 只读
@dataclass
class _LayoutMirror:
    name: str = LAYOUTS[0].name()

    def get_component(self) -> rx.Component:
        for n, c in LAYOUT_COMPONENTS:
            if n == self.name:
                return c
        return LAYOUT_COMPONENTS[0][1]

_LAYOUT = _LayoutMirror()

# layout_poller 周期(秒):LayoutMixin.on_poll 钩子的调用间隔
_POLL_INTERVAL = 2.5

# Layout 状态快照 — moss_listener 循环末尾一把读，context_messages() 消费
_SNAPSHOT_DIR = Path(__file__).resolve().parent / "snapshots"
_SNAPSHOTS: dict[str, LayoutSnapshot] = {
    name: LayoutSnapshot(name, component.State, _SNAPSHOT_DIR)
    for name, component in LAYOUT_COMPONENTS
}

# =========================== System ===========================

# =========================== Reflex ===========================
class State(rx.State):
    """The app state."""

    layout: str = LAYOUTS[0].name()

    @rx.event(background=True)
    async def layout_poller(self):
        """周期协议 hook:调用当前 layout 的 on_poll(LayoutMixin,默认 no-op)。

        用于事件流之外的时间驱动更新(如 home 的文件夹重扫 + diff)。
        多标签页幂等:state 共享,后来的 poller 看到无 diff 即无操作。
        """
        while True:
            try:
                await asyncio.sleep(_POLL_INTERVAL)
            except asyncio.CancelledError:
                return
            try:
                current = _LAYOUT.get_component()
                if not current:
                    continue
                async with self:
                    substate = await self.get_state(current.State)
                    substate.on_poll()
                    _SNAPSHOTS[_LAYOUT.name].refresh_from(substate)
            except asyncio.CancelledError:
                return
            except Exception:
                logger.exception("layout_poller tick failed")

    @rx.event(background=True)
    async def moss_listener(self):
        # Yield immediately so Reflex can finish on_load and render the page
        # yield

        # hot-reload 后模块全局变量被重置，从 Reflex State 权威恢复
        # self.layout 存储在 Reflex StateManager 中，不随模块 reload 丢失
        if self.layout != _LAYOUT.name:
            _LAYOUT.name = self.layout
            logger.info("Layout 从 Reflex State 恢复: %s", self.layout)

        logger.info(
            "moss_listener STARTED — queue_id=%s loop_id=%s",
            id(QUEUE), id(asyncio.get_running_loop()),
        )
        while True:
            # 先取事件；若 background task 被取消，get() 抛 CancelledError，
            # 此时没有取到 item，直接退出，绝不能调用 task_done()（否则超调）。
            try:
                event = await QUEUE.get()
            except asyncio.CancelledError:
                return

            # 取到 item 后，无论处理成功与否，finally 都恰好 task_done() 一次，
            # 与 get() 一一对应。
            fut = event.future  # 命令侧通过 _await_event 塞入，否则为 None

            try:
                logger.info(f"moss_listener {event}")

                if isinstance(event, LayoutEvent):
                    _LAYOUT.name = event.layout
                    async with self:
                        self.layout = event.layout

                current = _LAYOUT.get_component()
                if not current:
                    logger.warning("Current layout is None")
                    if fut and not fut.done():
                        fut.set_exception(RuntimeError("no active layout"))
                    continue

                if isinstance(event, (StreamEvent, SetEvent, AppendEvent, UpdateEvent, PopEvent, ClearEvent, RemoveEvent, ReplaceEvent)):
                    if hasattr(current.State, event.field):
                        async with self:
                            substate = await self.get_state(current.State)
                            # LayoutMixin 协议:通用 reducer + layout 覆写的跨字段联动
                            # (如 home 的「内容冒头」)一次完成,快照事后全量投影。
                            substate.apply_event(event)
                            _SNAPSHOTS[_LAYOUT.name].refresh_from(substate)
                    else:
                        logger.warning("Layout %r has no field %r", _LAYOUT.name, event.field)
                        if fut and not fut.done():
                            fut.set_exception(
                                RuntimeError(f"field {event.field} not found on layout {_LAYOUT.name}")
                            )

            except asyncio.CancelledError:
                if fut and not fut.done():
                    fut.cancel()
                return
            except Exception as ex:
                logger.error(f"Exception: {ex}")
                if fut and not fut.done():
                    fut.set_exception(ex)
            else:
                if fut and not fut.done():
                    fut.set_result(None)
            finally:
                QUEUE.task_done()


def index() -> rx.Component:
    return rx.box(
        rx.match(
            State.layout,
            *LAYOUT_COMPONENTS,
            rx.text("default")
        ),
    )
# =========================== Reflex ===========================

# =========================== MOSS ===========================
def _describe_state(data: dict) -> str:
    """将快照数据格式化为 ghost 友好的状态描述。

    分组:注意力 → 内容实例(带下标) → 面板 & 信号。
    """
    lines: list[str] = []

    # ── 舞台 ──
    boost = data.get("boost", "")
    float_layout = data.get("float_layout", "")
    lines.append("── 舞台 ──")
    lines.append(f"boost: {boost or '(none)'}")
    if float_layout:
        lines.append(f"float_layout: {float_layout}")

    # ── 内容实例 ──
    lines.append("\n── 内容实例 (boost 用 kind:下标 引用) ──")
    content_fields = [
        ("texts", "text"),
        ("images", "image"),
        ("diagrams", "diagram"),
        ("charts", "chart"),
        ("videos", "video"),
        ("web_urls", "web"),
        ("folders", "folder"),
        ("notes", "note"),
    ]
    for field, _kind in content_fields:
        val = data.get(field)
        if val is None:
            continue
        s = str(val)
        lines.append(f"{field}:")
        if "\n" in s:
            for sub in s.split("\n"):
                lines.append(f"  {sub}")
        else:
            lines.append(f"  {s}")

    # ── 面板 & 即时信号 ──
    signal_fields = [
        ("timer", "timer"),
        ("scroll", "scroll"),
        ("ping", "ping"),
        ("chart_action", "chart_action"),
    ]
    signal_parts: list[str] = []
    for field, _label in signal_fields:
        val = data.get(field)
        if val is None:
            continue
        s = str(val)
        if not s or s == "(empty)" or s == "0":
            continue
        signal_parts.append(f"{field}: {s}")
    if signal_parts:
        lines.append("\n── 面板 & 信号 ──")
        lines.extend(signal_parts)

    return "\n".join(lines)


async def context_messages():
    # 层级1 披露:当前 layout 的使用说明(LAYOUT.md 正文,回退 docstring)
    usage = ""
    for l in LAYOUTS:
        if l.name() == _LAYOUT.name:
            usage = layout_description(l)
            break
    messages = [
        Message.new(tag="current-layout").with_content(
            Text(text=usage or f"(layout {_LAYOUT.name} 无使用说明)")
        )
    ]

    snap = _SNAPSHOTS.get(_LAYOUT.name)
    if snap is not None:
        data = snap.get()
        if data:
            messages.append(
                Message.new(tag="current-state").with_content(
                    Text(text=_describe_state(data))
                )
            )

    # 资源由 Resource Channel 统一管理，不再全量注入
    # AI 需要资源时应使用 resource_channel:search_resources(query) 查询
    return messages


def _frontend_url():
    host, port = "localhost", 3000
    try:
        from reflex.config import get_config
        cfg = get_config()
        port = cfg.frontend_port or port
    except Exception:
        pass
    return f"当前前端页面地址为 http://{host}:{port}"


def _instruction() -> str:
    """channel instruction:前端地址 + 切换指引。

    可选 layout 名录(name + summary)由框架的 <states> 常驻输出,
    此处不再重复;正文只在进入该 layout 时由 <current-layout> 注入。
    """
    return f"{_frontend_url()}\n用 switch_layout 切换 layout,可选 layout 见 <states>。"


async def switch_layout(layout_name: str) -> Observe:
    """切换当前布局和 ChannelState，并强制模型观察新上下文，调用当前command后，需要等待返回值才能继续渲染"""
    valid = {l.name() for l in LAYOUTS}
    if layout_name not in valid:
        return Observe.new(
            f"Unknown layout '{layout_name}'. Available: {', '.join(sorted(valid))}"
        )

    # 通过 kernel 的 switch_state 切换 ChannelState
    # 内部 on_startup 会发送 LayoutEvent 触发 Reflex UI 切换
    runtime = ChannelCtx.runtime()
    if runtime is not None and hasattr(runtime, "switch_state"):
        await runtime.switch_state(layout_name)

    logger.info("switch_layout: %s", layout_name)
    return Observe.new(f"Switched to layout: {layout_name}")


async def moss():
    chan = PyChannel(name="reflex", description="提供基于Reflex框架的流式GUI页面，用于AI实时渲染")
    chan.build.instruction(_instruction)
    chan.build.context_messages(context_messages)

    first = True
    for state in LAYOUT_CHANNEL_STATES:
        if first:
            chan.with_state(state, is_default=True)
            first = False
            continue

        chan.with_state(state)

    chan.build.add_command(PyCommand(
        func = switch_layout,
    ))

    matrix = Matrix.discover()
    async with matrix:
        # ── 心核接线:audio/runtime + hearing + thinking → orb_mood ──
        # speaking: AudioRuntimeTopic(device_name=="speaker", running=True/False)
        #   TTS 硬信号,发布端 miniaudio_player 已防抖。
        # listening: HearingTopic(kind="started"/"final"/"aborted")
        #   话语生命周期,listener pipeline 发布。
        # thinking: ThinkingTopic(kind="started"/"ended")
        #   思考段生命周期,lynn articulate 内发布。
        # 优先级: deliberate listening > speaking > thinking > ambient listening。
        # 三路任一变化统一 eval,避免竞争覆盖。
        try:
            from ghoshell_moss.topics.audio import AudioRuntimeTopic
            from framework.topics.hearing import HearingTopic
            from framework.topics.thinking import ThinkingTopic

            _rt_loop = asyncio.get_running_loop()
            _runtime_window = matrix.session.topics.create_window_for(
                AudioRuntimeTopic, max_size=10,
            )
            _hearing_window = matrix.session.topics.create_window_for(
                HearingTopic, max_size=5,
            )
            _thinking_window = matrix.session.topics.create_window_for(
                ThinkingTopic, max_size=5,
            )
            await _runtime_window.wait_started()
            await _hearing_window.wait_started()
            await _thinking_window.wait_started()

            _last_mood = [""]
            _last_speaker_at = [0.0]  # monotonic timestamp of last observed speaker running=True
            _last_thinking_at = [0.0]  # monotonic timestamp of last observed thinking started

            def _eval_mood():
                # 优先级: deliberate listening > speaking > thinking > ambient listening > idle
                # deliberate 可打断 speaking;thinking 不抢 speaking;ambient 不抢 thinking。

                # 1) deliberate listening — 最高优先级，可打断 speaking
                for topic in reversed(_hearing_window.values()):
                    if topic.deliberate and topic.kind in ("started", "partial"):
                        return "listening"
                    elif topic.deliberate and topic.kind in ("final", "aborted"):
                        break  # deliberate 结束，释放优先级，继续往下看

                # 2) speaking — 下降沿 holdoff: 流式 TTS 句间/生成停顿可能导致
                # running=False 短暂出现，但上游仍在持续推 chunk。holdoff 确保
                # 心核不会在句间哑掉，又在句子真正结束后及时回落。
                for topic in reversed(_runtime_window.values()):
                    if topic.device_name == "speaker":
                        if topic.running:
                            _last_speaker_at[0] = time.monotonic()
                            return "speaking"
                        break

                _SPEAKING_HOLDOFF = 2.0
                if _last_speaker_at[0] > 0 and time.monotonic() - _last_speaker_at[0] < _SPEAKING_HOLDOFF:
                    return "speaking"

                # 3) thinking — 思考段间隙 holdoff: interleaved 段间 / 回复生成间隙不闪断。
                # ended 后短暂维持 thinking,等 speaking 起来接管,或段间隙里续上 started。
                for topic in reversed(_thinking_window.values()):
                    if topic.kind == "started":
                        _last_thinking_at[0] = time.monotonic()
                        return "thinking"
                    break  # 最新是 ended,释放优先级往下看

                _THINKING_HOLDOFF = 2.0
                if _last_thinking_at[0] > 0 and time.monotonic() - _last_thinking_at[0] < _THINKING_HOLDOFF:
                    return "thinking"

                # 4) ambient listening — 不抢 speaking/thinking
                for topic in reversed(_hearing_window.values()):
                    if not topic.deliberate and topic.kind in ("started", "partial"):
                        return "listening"
                    elif not topic.deliberate and topic.kind in ("final", "aborted"):
                        return "idle"

                return "idle"

            def _on_mood_change(_window):
                mood = _eval_mood()
                if mood == _last_mood[0]:
                    return
                _last_mood[0] = mood
                logger.info("ORB_MOOD -> %s", mood)
                _rt_loop.call_soon_threadsafe(
                    QUEUE.put_nowait, SetEvent(field="orb_mood", data=mood),
                )

            _runtime_window.on_change(_on_mood_change)
            _hearing_window.on_change(_on_mood_change)
            _thinking_window.on_change(_on_mood_change)
            logger.info("audio/runtime + hearing + thinking windows ready — orb_mood wiring active")
        except Exception:
            logger.exception("Failed to subscribe orb_mood topics")

        await matrix.provide_channel(chan)

# =========================== MOSS ===========================

# =========================== Bootstrap ===========================
@asynccontextmanager
async def lifespan():
    task = asyncio.create_task(moss())

    # moss() 挂掉时立刻在日志喊出来——否则异常挂在 task 上直到 shutdown 才浮现，
    # 表现为 UI 正常但 channel 无声消失，极难排查。
    def _moss_died(t: asyncio.Task):
        if not t.cancelled() and t.exception() is not None:
            logger.error("moss channel task DIED — channel 未 provide", exc_info=t.exception())

    task.add_done_callback(_moss_died)
    yield  # ← 在 yield 之前是 startup，之后是 shutdown
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


app = rx.App()
app.register_lifespan_task(lifespan)
app.add_page(index, on_load=[State.moss_listener, State.layout_poller])
# =========================== Bootstrap ===========================
