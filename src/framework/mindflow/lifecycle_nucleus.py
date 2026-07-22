"""LifecycleNucleus — 自身生命状态变化 → 正常仲裁 → LLM 自由回应。

设计定稿: hearing-architecture/design/lifecycle-nucleus.md 议题9。

与 GreetingNucleus 的关键区别:
- 过大脑(LLM 自己想说什么),不用固定词池
- 走正常仲裁(竞争失败就闭嘴),不直发 shell
- 事件情境注入 fact:核在产 impulse 时动态拼时段/日期语义/睡了多久/开机异常等运行时事实

v1: 仅 woke kind。__aenter__ 内直接 add_signal 自触发,走正常 signal→impulse 通路。其余 kind(bored/sleeping/shutting_down)是
枚举扩展,加一行 LifecycleConfig 表项即可。

hint / effort / fact 走 ConfigStore(configs/lifecycle.yml)按 kind 索引,热改生效。
"""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from random import choice
from typing import Callable, Iterable

from pydantic import BaseModel, Field
from typing_extensions import Self

from ghoshell_container import IoCContainer
from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.contracts import ConfigType, ConfigStore
from ghoshell_moss.contracts.logger import get_moss_logger
from ghoshell_moss.core.blueprint.mindflow import (
    Impulse,
    Nucleus,
    NucleusMeta,
    Priority,
    Signal,
    SignalMeta,
    SignalName,
    ThinkingEffort,
)
from ghoshell_moss.message import Message

__all__ = [
    "LifecycleConfig",
    "LifecycleNucleus",
    "LifecycleNucleusMeta",
    "LifecycleSignal",
]

KIND_WOKE = "woke"


# ---------------------------------------------------------------------------
# 事件情境函数 — 零依赖、同步、确定,逐个产出 fact 片段
# ---------------------------------------------------------------------------


def _fact_time_of_day(now: datetime | None = None) -> str:
    """时段陈述:口语 12 小时制,如「现在是晚上9点多」"""
    now = now or datetime.now()
    h = now.hour
    if h < 5:
        period = "凌晨"
    elif h < 9:
        period = "清晨"
    elif h < 12:
        period = "上午"
    elif h < 14:
        period = "中午"
    elif h < 18:
        period = "下午"
    elif h < 23:
        period = "晚上"
    else:
        period = "深夜"
    clock = h % 12 or 12
    return f"现在是{period}{clock}点多"


def _fact_date_semantic(now: datetime | None = None) -> str:
    """日期语义:星期几 + 工作日/周末,如「今天是周一,工作日」"""
    now = now or datetime.now()
    names = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
    weekday = names[now.weekday()]
    category = "工作日" if now.weekday() < 5 else "周末"
    return f"今天是{weekday},{category}"


_last_alive_file: Path | None = None


def _fact_sleep_gap(now: datetime | None = None) -> str | None:
    """睡了多久:读 last_alive 时间戳,算 gap。无记录 / <5min 返回 None。"""
    now = now or datetime.now()
    try:
        if _last_alive_file is None or not _last_alive_file.exists():
            return None
        last_str = _last_alive_file.read_text().strip()
        last_alive = datetime.fromisoformat(last_str)
        gap = now - last_alive
        if gap < timedelta(minutes=5):
            return None
        if gap < timedelta(hours=1):
            return f"你只睡了不到{gap.seconds // 60}分钟"
        hours = gap.total_seconds() / 3600
        return f"你睡了大约{hours:.0f}小时"
    except Exception:
        return None


def _fact_boot_anomaly(now: datetime | None = None) -> str | None:
    """深夜/凌晨开机标注:时段已说明具体时间,这里只显式标注异常性。"""
    now = now or datetime.now()
    if now.hour < 5:
        return "深夜开机,这个点被唤醒挺意外的"
    return None


# 按注册顺序依次拼入 fact,加新情境 = 写一个函数 + 在这列表里加一行
_EVENT_FACTS = [_fact_time_of_day, _fact_date_semantic, _fact_sleep_gap, _fact_boot_anomaly]


def _assemble_event_facts(now: datetime | None = None) -> list[str]:
    """调用所有事件情境函数,收集结果。"""
    now = now or datetime.now()
    results: list[str] = []
    for fn in _EVENT_FACTS:
        try:
            result = fn(now)
            if result:
                results.append(result.strip("。"))
        except Exception:
            pass
    return results


def _write_last_alive() -> None:
    """落盘当前时间戳,供下次 woke 算 sleep gap。"""
    if _last_alive_file is None:
        return
    try:
        _last_alive_file.parent.mkdir(parents=True, exist_ok=True)
        _last_alive_file.write_text(datetime.now().isoformat())
    except Exception:
        pass


def _pick_random(item: str | list[str]) -> str:
    """hint / fact 支持单字符串或列表。列表则随机抽一句。"""
    if isinstance(item, list):
        return choice(item)
    return item




class _LifecycleEntry(BaseModel):
    """一个 kind 对应的反应配置:方向(hint) + 思考强度(effort) + 事实(fact)。

    hint / fact 可以是单字符串或列表——列表则每次随机抽一句,增加灵动感。
    """

    hint: str | list[str] = Field(description="给大脑的方向提示,不是固定文案;列表则随机抽")
    effort: ThinkingEffort = Field(
        default="", description="思考强度建议;空串=默认"
    )
    fact: str | list[str] = Field(
        default="",
        description="作为 percept 灌给大脑的事实陈述。列表则随机抽。时段由核动态追加。",
    )


class LifecycleConfig(ConfigType):
    """生命周期反应表 — kind → {hint, effort, fact}。人格内容,热改生效。"""

    entries: dict[str, _LifecycleEntry] = Field(
        default_factory=lambda: {
            KIND_WOKE: _LifecycleEntry(
                hint=(
                    "你刚苏醒,自然地打个招呼,一两句就好。"
                    "如果记得之前聊过什么,可以自然接上。"
                ),
                fact="你刚刚苏醒过来。",
            ),
        }
    )

    @classmethod
    def conf_name(cls) -> str:
        return "lifecycle"


class LifecycleSignal(SignalMeta):
    """自身生命状态变化信号 — kind 标识哪一族事实(苏醒/无聊/入睡/关机…)。"""

    kind: str = Field(description="lifecycle event kind, e.g. 'woke'")

    @classmethod
    def signal_name(cls) -> str:
        return "lifecycle"

    @classmethod
    def priority(cls) -> Priority:
        return Priority.INFO


class LifecycleNucleus(Nucleus):
    """生命周期核——收 LifecycleSignal → 查表 → 产 complete 思考 impulse → 走仲裁。

    __aenter__ 内直接 add_signal 自触发 woke,走正常 signal→impulse 通路。
    """

    NAME = "lifecycle_nucleus"

    def __init__(
        self,
        config: LifecycleConfig,
        *,
        name: str = NAME,
        logger: LoggerItf | None = None,
    ):
        self._config = config
        self._name = name
        self._logger = logger or get_moss_logger()
        self._is_running = False

        # -- 总线 --
        self._signal_broadcast: Callable[[Signal], None] | None = None
        self._impulse_notify: Callable[[Impulse], None] | None = None

        # -- 待发 impulse(单槽,生命周期同时最多一个在进行) --
        self._impulse: Impulse | None = None

    # =====================================================================
    # Nucleus ABC
    # =====================================================================

    def name(self) -> str:
        return self._name

    def description(self) -> str:
        return "lifecycle nucleus — ghost state changes → impulse → arbitration → LLM"

    def status(self) -> str:
        return ""

    def signals(self) -> list[SignalName]:
        return [LifecycleSignal.signal_name()]

    def is_running(self) -> bool:
        return self._is_running

    def with_bus(
        self,
        signal_broadcast: Callable[[Signal], None],
        impulse_notify: Callable[[Impulse], None],
    ) -> None:
        self._signal_broadcast = signal_broadcast
        self._impulse_notify = impulse_notify

    # =====================================================================
    # Signal → Impulse
    # =====================================================================

    def add_signal(self, signal: Signal) -> None:
        if not self._is_running:
            return
        impulse = self._build_impulse(signal)
        if impulse is None:
            return
        self._impulse = impulse
        if self._impulse_notify:
            self._impulse_notify(impulse)

    def _build_impulse(self, signal: Signal) -> Impulse | None:
        meta = LifecycleSignal.from_signal(signal)
        if meta is None:
            return None
        entry = self._config.entries.get(meta.kind)
        if entry is None:
            self._logger.info("Lifecycle: unmapped kind %r, ignored", meta.kind)
            return None

        # 事实 percept 驱动思考 + hint 塑形语气 + effort 建议强度。
        # 事件情境(时段/日期语义等)是运行时事实,由核动态注入,不烧进静态 yml。
        hint = _pick_random(entry.hint)
        parts = []
        base = _pick_random(entry.fact or meta.kind).rstrip("。")
        if base:
            parts.append(base)
        parts.extend(_assemble_event_facts())
        fact = "。".join(parts) + "。"

        impulse = Impulse(
            source=self._name,
            priority=Priority.INFO,
            complete=True,
            hint=hint,
            thinking_effort=entry.effort,
            messages=[Message.new(tag="lifecycle").with_content(fact)],
            description="Ghost woke up",
            stale_timeout=10.0,
        )
        self._logger.info(
            "Lifecycle: kind=%s → impulse (effort=%r)", meta.kind, entry.effort
        )
        return impulse

    # =====================================================================
    # Impulse 队列(单槽)
    # =====================================================================

    def peek(self, no_stale: bool = True) -> Impulse | None:
        imp = self._impulse
        if imp is None:
            return None
        if no_stale and imp.is_stale():
            self._impulse = None
            return None
        return imp

    def pop_impulse(self, impulse: Impulse) -> None:
        if self._impulse is not None and self._impulse.id == impulse.id:
            self._impulse = None

    def suppress(self, suppress_by: Impulse) -> None:
        if self._impulse is not None and self._impulse.id == suppress_by.id:
            self._impulse = None

    def clear(self) -> None:
        self._impulse = None

    # =====================================================================
    # 生命周期
    # =====================================================================

    async def __aenter__(self) -> Self:
        self._is_running = True
        if self._config.entries.get(KIND_WOKE):
            signal = LifecycleSignal(kind=KIND_WOKE).to_signal()
            self.add_signal(signal)
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        self._is_running = False
        self.clear()
        _write_last_alive()
        return None


class LifecycleNucleusMeta(NucleusMeta):
    """生产 LifecycleNucleus — 从 ConfigStore 读 LifecycleConfig(热改)。"""

    def name(self) -> str:
        return LifecycleNucleus.NAME

    def description(self) -> str:
        return "lifecycle nucleus — ghost state changes → normal arbitration"

    def signals(self) -> Iterable[type[SignalMeta]]:
        yield LifecycleSignal

    def factory(self, container: IoCContainer) -> Nucleus:
        global _last_alive_file
        if _last_alive_file is None:
            from ghoshell_moss.contracts.workspace import Workspace

            ws = container.force_fetch(Workspace)
            _last_alive_file = ws.runtime().sub_storage("lifecycle").abspath() / "last_alive.txt"

        store = container.force_fetch(ConfigStore)
        config = store.get_or_create(LifecycleConfig())
        return LifecycleNucleus(
            config=config,
            logger=container.get(LoggerItf),
        )
