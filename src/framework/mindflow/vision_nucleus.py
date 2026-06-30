import threading
import time
from typing import Callable

from ghoshell_moss.contracts import LoggerItf
from ghoshell_moss.core.blueprint.mindflow import Nucleus, Signal, Impulse, SignalName, Priority


class VisionSignalNucleus(Nucleus):
    """
    视觉事件感知核 — 替换式，只保留最新一个视觉信号。

    设计要点：
    - 不做聚合，新 signal 直接覆盖旧 impulse
    - 低优先级（INFO + 低 strength），安静时能被选中，但不会打断 audio/input
    - 被 suppress 后有冷静期，避免抖动
    """

    def __init__(
        self,
        *,
        name: str = "vision_nucleus",
        description: str = "visual perception nucleus — replace-on-arrival, low priority",
        target_signal: str = "vision",
        suppress_seconds: float = 1.0,
        min_priority: Priority = Priority.INFO,
        default_priority: Priority = Priority.INFO,
        default_strength: int = 50,
        logger: LoggerItf | None = None,
    ):
        self._name = name
        self._description = description
        self._target_signal = target_signal
        self._suppress_seconds = suppress_seconds
        self._min_priority = min_priority
        self._default_priority = default_priority
        self._default_strength = default_strength
        self._logger = logger

        self._latest_impulse: Impulse | None = None
        self._lock = threading.Lock()
        self._suppress_until: float = 0.0
        self._broadcast_cb: Callable[[Signal], None] | None = None
        self._notify_cb: Callable[[Impulse], None] | None = None
        self._running = False

    # -- Nucleus ABC --

    def name(self) -> str:
        return self._name

    def description(self) -> str:
        return self._description

    def is_running(self) -> bool:
        return self._running

    def status(self) -> str:
        with self._lock:
            imp = self._latest_impulse
        if imp is None:
            return ""
        return f"latest: {imp.description[:50]}" if imp.description else "pending"

    def signals(self) -> list[SignalName]:
        return [self._target_signal]

    def clear(self) -> None:
        with self._lock:
            self._latest_impulse = None

    def with_bus(
        self,
        signal_broadcast: Callable[[Signal], None],
        impulse_notify: Callable[[Impulse], None],
    ) -> None:
        self._broadcast_cb = signal_broadcast
        self._notify_cb = impulse_notify

    def add_signal(self, signal: Signal) -> None:
        if not self.is_running():
            return
        if signal.name != self._target_signal:
            return
        if signal.priority < self._min_priority:
            return

        # 替换式：直接生成新 impulse，覆盖旧的
        impulse = self._build_impulse(signal)
        with self._lock:
            self._latest_impulse = impulse

        if time.monotonic() > self._suppress_until and self._notify_cb is not None:
            self._notify_cb(impulse)

    def suppress(self, suppress_by: Impulse) -> None:
        self._suppress_until = time.monotonic() + self._suppress_seconds

    def pop_impulse(self, impulse: Impulse) -> None:
        if not self.is_running():
            return
        with self._lock:
            if self._latest_impulse is impulse:
                self._latest_impulse = None

    def peek(self, no_stale: bool = True) -> Impulse | None:
        with self._lock:
            imp = self._latest_impulse
        if imp is None:
            return None
        if no_stale and imp.is_stale():
            return None
        return imp

    # -- lifecycle --

    async def __aenter__(self):
        self._running = True
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self._running = False
        self.clear()

    # -- internal --

    def _build_impulse(self, signal: Signal) -> Impulse:
        # 视觉事件低优：默认 INFO + strength=50，可被 audio/input 压制
        priority = signal.priority if signal.priority is not None else self._default_priority
        strength = signal.strength if signal.strength is not None else self._default_strength

        stale_timeout = signal.stale_timeout
        if stale_timeout > 0:
            stale_timeout = stale_timeout - (time.time() - signal.created_at.timestamp())

        return Impulse(
            source=self._name,
            trace_id=signal.trace_id or signal.id,
            priority=priority,
            strength=strength,
            messages=signal.messages.copy(),
            description=signal.description,
            reaction_instruction=signal.prompt,
            complete=signal.complete,
            stale_timeout=stale_timeout,
        )
