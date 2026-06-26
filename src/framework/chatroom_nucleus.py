"""Chatroom aggregation nucleus — per-sender head/body/flush buffering.

Protocol:
  head  → sender is about to speak, cancel stale timer
  body  → text chunk arrived, buffer + (re)start merge timer
  flush → sender explicitly finished, merge + push impulse
  timer → safety net: 1.5s after last body without head/flush, auto-merge
"""
import asyncio
import threading
from typing import Callable

from ghoshell_container import IoCContainer
from ghoshell_moss.contracts.logger import LoggerItf, get_moss_logger
from ghoshell_moss.core.blueprint.mindflow import (
    Impulse,
    Message,
    Nucleus,
    NucleusMeta,
    Priority,
    Signal,
    SignalMeta,
    InputSignal,
)
from MOSS.manifests.nuclei import SafetyStopNucleus
from typing_extensions import Self


class ChatroomSignal(SignalMeta):
    """Chatroom message signal — per-sender aggregation metadata."""

    sender: str = ""
    message_type: str = "body"  # head | body | flush
    text: str = ""

    @classmethod
    def signal_name(cls) -> str:
        return "chatroom"

    @classmethod
    def priority(cls) -> Priority:
        return Priority.WARNING


class ChatroomAggregationNucleus(Nucleus):
    """Aggregates chatroom signals per sender with head/body/flush protocol.

    head cancels any pending merge timer for the sender.
    body appends text and starts a merge_window timer.
    flush immediately merges and pushes.
    Timer expiry is the safety net for a missing flush.
    """

    DEFAULT_MERGE_WINDOW = 1.5

    def __init__(
        self,
        *,
        name: str = "chatroom_aggregation_nucleus",
        description: str = "chatroom aggregation nucleus — per-sender head/body/flush",
        merge_window: float | None = None,
        logger: LoggerItf | None = None,
    ):
        self._name = name
        self._description = description
        self._merge_window = merge_window or self.DEFAULT_MERGE_WINDOW
        self._logger = logger or get_moss_logger()

        self._buffers: dict[str, list[str]] = {}
        self._timers: dict[str, asyncio.Task] = {}
        self._sender_order: list[str] = []
        self._timer_versions: dict[str, int] = {}

        self._impulse_cache: Impulse | None = None
        self._created_idx: int = 0

        self._broadcast_cb: Callable[[Signal], None] | None = None
        self._notify_cb: Callable[[Impulse], None] | None = None
        self._event_loop: asyncio.AbstractEventLoop | None = None
        self._running = False
        self._lock = threading.Lock()

    # ==================================================================
    # Nucleus ABC
    # ==================================================================

    def name(self) -> str:
        return self._name

    def description(self) -> str:
        return self._description

    def status(self) -> str:
        with self._lock:
            total = sum(len(chunks) for chunks in self._buffers.values())
            if total == 0:
                return ""
            senders = ", ".join(self._sender_order)
        return f"chatroom pending: {total} from [{senders}]"

    def signals(self) -> list[str]:
        return ["chatroom"]

    def clear(self) -> None:
        with self._lock:
            self._buffers.clear()
            self._sender_order.clear()
            self._timer_versions.clear()
            self._impulse_cache = None
            for task in self._timers.values():
                if not task.done():
                    task.cancel()
            self._timers.clear()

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
    # signal ingress (may be called from Zenoh I/O thread)
    # ==================================================================

    def add_signal(self, signal: Signal) -> None:
        if not self.is_running():
            return
        if signal.name != "chatroom":
            return
        if signal.is_stale():
            return

        meta = ChatroomSignal.from_signal(signal)
        if meta is None:
            return

        sender = meta.sender
        if not sender:
            return

        if meta.message_type == "head":
            with self._lock:
                self._cancel_timer(sender)
                if sender not in self._buffers:
                    self._buffers[sender] = []

        elif meta.message_type == "body":
            with self._lock:
                if sender not in self._buffers:
                    self._buffers[sender] = []
                if not self._buffers[sender]:
                    self._sender_order.append(sender)
                self._buffers[sender].append(meta.text)
                self._start_timer(sender)

        elif meta.message_type == "flush":
            with self._lock:
                self._cancel_timer(sender)
                self._merge_and_push(sender)

    # ==================================================================
    # impulse lifecycle
    # ==================================================================

    def suppress(self, suppress_by: Impulse) -> None:
        pass

    def pop_impulse(self, impulse: Impulse) -> None:
        with self._lock:
            self._impulse_cache = None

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
        with self._lock:
            for task in self._timers.values():
                if not task.done():
                    task.cancel()
            self._timers.clear()
            self._timer_versions.clear()

    # ==================================================================
    # internal — caller must hold self._lock
    # ==================================================================

    def _start_timer(self, sender: str) -> None:
        self._cancel_timer(sender)
        self._timers[sender] = self._schedule(
            self._merge_window,
            lambda: self._on_timer(sender, self._timer_versions[sender]),
        )

    def _cancel_timer(self, sender: str) -> None:
        task = self._timers.pop(sender, None)
        if task and not task.done():
            task.cancel()
        # Bump version so any already-scheduled _on_timer callback is rejected.
        # Without this, a head arriving right as the timer fires would still
        # see a matching version and merge prematurely.
        self._timer_versions[sender] = self._timer_versions.get(sender, 0) + 1

    def _on_timer(self, sender: str, version: int) -> None:
        """Safety net — merge and push when LLM forgets flush."""
        with self._lock:
            # Stale timer check: ignore if a newer timer was started for this sender
            if self._timer_versions.get(sender) != version:
                return
            self._timers.pop(sender, None)
            self._merge_and_push(sender)

    def _merge_and_push(self, sender: str) -> None:
        chunks = self._buffers.pop(sender, None)
        if not chunks:
            return
        if sender in self._sender_order:
            self._sender_order.remove(sender)

        merged = "".join(chunks)
        msg = Message.new().with_content(
            f"[chatroom] [{sender}]: {merged}"
        )

        self._created_idx += 1
        impulse = Impulse(
            source=self._name,
            source_idx=self._created_idx,
            id=f"chatroom_{sender}_{self._created_idx}",
            priority=Priority.WARNING,
            messages=[msg],
            description=f"chatroom:merged({sender})",
            complete=True,
        )
        self._impulse_cache = impulse
        self._notify_impulse()

    def _notify_impulse(self) -> None:
        if self._notify_cb and self._impulse_cache:
            if self._event_loop and self._event_loop.is_running():
                self._event_loop.call_soon_threadsafe(
                    self._do_notify, self._impulse_cache
                )

    def _do_notify(self, impulse: Impulse) -> None:
        if self._notify_cb:
            self._notify_cb(impulse)

    def _schedule(self, delay: float, callback: Callable[[], None]) -> asyncio.Task:
        async def _waiter():
            await asyncio.sleep(delay)
            callback()

        if self._event_loop is None:
            raise RuntimeError("ChatroomAggregationNucleus not started")
        return self._event_loop.create_task(_waiter())


# ==================================================================
# NucleusMeta — manifest registration
# ==================================================================


class ChatroomAggregationNucleusMeta(NucleusMeta):
    """Factory for ChatroomAggregationNucleus. Register in mode nuclei manifests."""

    def __init__(self, merge_window: float | None = None):
        self._merge_window = merge_window

    def name(self) -> str:
        return "chatroom_aggregation_nucleus"

    def description(self) -> str:
        return (
            "聊天室聚合感知核：监听 'chatroom' signal，"
            "按 sender 缓冲 head/body/flush，合并后推送完整 impulse。"
        )

    def signals(self) -> list[type[SignalMeta]]:
        return [ChatroomSignal]

    def factory(self, container: IoCContainer) -> Nucleus:
        logger = container.force_fetch(LoggerItf)
        return ChatroomAggregationNucleus(
            merge_window=self._merge_window,
            logger=logger,
        )


# ==================================================================
# DebateInputNucleus — shared by aff/neg modes
# ==================================================================


class DebateInputNucleus(SafetyStopNucleus):
    """Extends SafetyStopNucleus — filters chatroom signals to avoid duplicates.

    Chatroom body messages arrive as BOTH InputSignal (backward compat path)
    AND ChatroomSignal (aggregation path). The ChatroomAggregationNucleus
    handles the aggregation path; this nucleus suppresses the InputSignal
    path for chatroom messages so the ghost sees only the merged impulse.
    """

    def _process_signal(self, signal: Signal) -> None:
        if signal.description and signal.description.startswith("chatroom:"):
            return
        super()._process_signal(signal)


class DebateInputNucleusMeta(NucleusMeta):
    """Overrides global input_signal_nucleus for debate modes."""

    def name(self) -> str:
        return "input_signal_nucleus"

    def description(self) -> str:
        return "Debate input nucleus: filters chatroom signals, delegates to SafetyStopNucleus"

    def signals(self) -> list[type[SignalMeta]]:
        return [InputSignal]

    def factory(self, container: IoCContainer) -> Nucleus:
        return DebateInputNucleus()
