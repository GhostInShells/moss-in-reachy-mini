"""Live signal nucleus — replaces manual per-app aggregation loops.

Gift events (priority >= GIFT_THRESHOLD) fire immediately.
Normal events batch until snapshot_interval elapses, then fire as a group.
reaction_instruction is selected per-batch: gift_prompt for gift-only,
idle_task_prompt for mixed or normal-only.
"""
import asyncio
import time
import threading
from typing import Callable

from typing_extensions import Self
from ghoshell_container import IoCContainer
from ghoshell_moss.contracts.logger import LoggerItf, get_moss_logger
from ghoshell_moss.core.blueprint.mindflow import (
    Nucleus,
    NucleusMeta,
    Signal,
    SignalMeta,
    Impulse,
    Priority,
    Message,
)

# 通过 description 中的事件类型识别礼物（不依赖 Priority 枚举，最高只到 5）
_GIFT_EVENT_TYPES = {"super_gift", "medium_gift"}


def _is_gift_signal(signal: Signal) -> bool:
    """判断是否为礼物事件，通过 description 中的事件类型识别。"""
    desc = signal.description or ""
    for t in _GIFT_EVENT_TYPES:
        if t in desc:
            return True
    return False


class LiveSignal(SignalMeta):
    """Live signal metadata — signal name 'live'."""

    @classmethod
    def signal_name(cls) -> str:
        return "live"

    @classmethod
    def priority(cls) -> Priority:
        return Priority.NOTICE


class LiveSignalNucleus(Nucleus):
    """Aggregates 'live' signals with gift/normal tiered batching.

    Gift events (description contains super_gift / medium_gift): fire immediately.
    Normal events: suppress_seconds = snapshot_interval, batched.
    reaction_instruction: gift batch → gift_prompt, mixed/normal → idle_task_prompt.
    """

    DEFAULT_SNAPSHOT_INTERVAL = 10
    DEFAULT_BUFFER_SIZE = 50

    def __init__(
        self,
        *,
        name: str = "live_signal_nucleus",
        description: str = "live signal nucleus — gift immediate, normal batched",
        gift_prompt: str = "",
        idle_task_prompt: str = "",
        snapshot_interval: float | None = None,
        buffer_size: int = DEFAULT_BUFFER_SIZE,
        logger: LoggerItf | None = None,
    ):
        self._name = name
        self._description = description
        self._gift_prompt = gift_prompt
        self._idle_task_prompt = idle_task_prompt
        self._snapshot_interval = snapshot_interval or self.DEFAULT_SNAPSHOT_INTERVAL
        self._buffer_size = buffer_size
        self._logger = logger or get_moss_logger()

        # Buffers
        self._signals: list[Signal] = []
        self._has_gift: bool = False
        self._lock = threading.Lock()

        # Impulse
        self._impulse_cache: Impulse | None = None
        self._created_idx: int = 0
        self._suppress_until: float = 0.0

        # Timer for normal batch flush
        self._flush_task: asyncio.Task | None = None
        self._flush_scheduled_at: float = 0.0

        # Bus
        self._broadcast_cb: Callable[[Signal], None] | None = None
        self._notify_cb: Callable[[Impulse], None] | None = None
        self._event_loop: asyncio.AbstractEventLoop | None = None
        self._running = False

    # ==================================================================
    # Nucleus ABC
    # ==================================================================

    def name(self) -> str:
        return self._name

    def description(self) -> str:
        return self._description

    def status(self) -> str:
        with self._lock:
            n = len(self._signals)
        if n == 0:
            return ""
        return f"live pending: {n}" + (" (gift)" if self._has_gift else "")

    def signals(self) -> list[str]:
        return ["live"]

    def clear(self) -> None:
        with self._lock:
            self._signals.clear()
            self._has_gift = False
            self._impulse_cache = None
        self._cancel_flush()

    def is_running(self) -> bool:
        return self._running and self._event_loop is not None

    # ==================================================================
    # bus wiring
    # ==================================================================

    def with_bus(
        self,
        signal_broadcast: Callable[[Signal], None],
        impulse_notify: Callable[[Impulse], None],
    ) -> None:
        self._broadcast_cb = signal_broadcast
        self._notify_cb = impulse_notify

    # ==================================================================
    # signal ingress (must be fast, non-blocking)
    # ==================================================================

    def add_signal(self, signal: Signal) -> None:
        if not self.is_running():
            return
        if signal.name != "live":
            return
        if signal.is_stale():
            return

        is_gift = _is_gift_signal(signal)

        with self._lock:
            self._signals = [s for s in self._signals if not s.is_stale()]
            self._signals.append(signal)
            if len(self._signals) > self._buffer_size:
                self._signals.pop(0)

            if is_gift:
                self._has_gift = True
                self._impulse_cache = self._rebuild_impulse()
                self._suppress_until = 0.0  # gifts bypass suppress
                self._notify_impulse()
            else:
                self._impulse_cache = self._rebuild_impulse()
                self._maybe_schedule_flush()

    # ==================================================================
    # impulse lifecycle
    # ==================================================================

    def suppress(self, suppress_by: Impulse) -> None:
        self._suppress_until = time.monotonic() + self._snapshot_interval

    def pop_impulse(self, impulse: Impulse) -> None:
        with self._lock:
            self._signals.clear()
            self._has_gift = False
            self._impulse_cache = None
        self._cancel_flush()

    def peek(self, no_stale: bool = True) -> Impulse | None:
        if self._impulse_cache is None:
            return None
        if no_stale and self._impulse_cache.is_stale():
            return None
        return self._impulse_cache

    # ==================================================================
    # lifecycle
    # ==================================================================

    async def __aenter__(self) -> Self:
        self._running = True
        self._event_loop = asyncio.get_running_loop()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self._running = False
        self._cancel_flush()

    # ==================================================================
    # internal
    # ==================================================================

    def _rebuild_impulse(self) -> Impulse | None:
        """Caller holds _lock."""
        valid = [s for s in self._signals if not s.is_stale()]
        if not valid:
            return None

        max_priority = max(s.priority for s in valid)
        max_strength = max(s.strength for s in valid)

        all_msgs: list[Message] = []
        for s in valid:
            all_msgs.extend(s.messages)

        latest = valid[-1]

        # Select reaction_instruction: gift prompt for gift-only, idle for mixed
        if self._has_gift:
            instruction = latest.prompt or self._gift_prompt
        else:
            instruction = latest.prompt or self._idle_task_prompt

        event_types = {s.description.split(":", 1)[-1] if ":" in (s.description or "") else "" for s in valid}
        desc_parts = sorted(event_types - {""})
        desc = f"live:batch({','.join(desc_parts)})" if desc_parts else "live:batch"

        self._created_idx += 1
        return Impulse(
            source=self._name,
            source_idx=self._created_idx,
            id=latest.id,
            priority=max_priority,
            strength=max_strength,
            messages=all_msgs,
            description=desc,
            reaction_instruction=instruction,
            complete=all(s.complete for s in valid),
            stale_timeout=latest.stale_timeout,
        )

    def _maybe_schedule_flush(self) -> None:
        """Schedule a delayed flush if not already scheduled. Caller holds _lock."""
        now = time.monotonic()
        if self._flush_task and not self._flush_task.done():
            return  # already scheduled

        delay = self._snapshot_interval
        self._flush_scheduled_at = now + delay
        self._flush_task = self._schedule(delay, self._on_flush)

    def _on_flush(self) -> None:
        """Timer fired — notify if we have accumulated signals and suppress has passed."""
        with self._lock:
            self._flush_task = None
            if not self._signals:
                return
            self._impulse_cache = self._rebuild_impulse()
            if self._impulse_cache and time.monotonic() > self._suppress_until:
                self._notify_impulse()

    def _notify_impulse(self) -> None:
        if self._notify_cb and self._impulse_cache:
            if self._event_loop and self._event_loop.is_running():
                self._event_loop.call_soon_threadsafe(
                    self._do_notify, self._impulse_cache
                )

    def _do_notify(self, impulse: Impulse) -> None:
        if self._notify_cb and time.monotonic() > self._suppress_until:
            self._notify_cb(impulse)

    def _schedule(self, delay: float, callback: Callable[[], None]) -> asyncio.Task:
        async def _waiter():
            await asyncio.sleep(delay)
            callback()

        if self._event_loop is None:
            raise RuntimeError("LiveSignalNucleus not started")
        return self._event_loop.create_task(_waiter())

    def _cancel_flush(self) -> None:
        if self._flush_task and not self._flush_task.done():
            self._flush_task.cancel()
        self._flush_task = None


# ==================================================================
# NucleusMeta — manifest registration
# ==================================================================

class LiveSignalNucleusMeta(NucleusMeta):
    """Factory for LiveSignalNucleus. Registered in mode nuclei manifests."""

    def __init__(
        self,
        gift_prompt: str = "",
        idle_task_prompt: str = "",
        snapshot_interval: float | None = None,
    ):
        self._gift_prompt = gift_prompt
        self._idle_task_prompt = idle_task_prompt
        self._snapshot_interval = snapshot_interval

    def name(self) -> str:
        return "live_signal_nucleus"

    def description(self) -> str:
        return (
            "直播信号核：监听 'live' signal，礼物事件立即触发 (suppress=0)，"
            "普通事件按 snapshot_interval 攒批。"
            "reaction_instruction 按批次内容动态选择 gift_prompt / idle_task_prompt。"
        )

    def signals(self) -> list[type[SignalMeta]]:
        return [LiveSignal]

    def factory(self, container: IoCContainer) -> Nucleus:
        logger = container.force_fetch(LoggerItf)
        return LiveSignalNucleus(
            gift_prompt=self._gift_prompt,
            idle_task_prompt=self._idle_task_prompt,
            snapshot_interval=self._snapshot_interval,
            logger=logger,
        )
