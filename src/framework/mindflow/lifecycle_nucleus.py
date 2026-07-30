"""LifecycleNucleus — ghost self-lifecycle state changes → impulse → normal arbitration → LLM free response.

Design: .ai_partners/features/workstreams/2026/07/hearing-architecture/design/lifecycle-nucleus.md issue 9.

Key differences from the retired GreetingNucleus:
- Goes through the brain (LLM decides what to say), no fixed phrase pool.
- Goes through normal arbitration (loses competition = stays silent), no direct shell push.

Architecture:
- LifecycleSignal: kind-only marker. All semantics (hint/messages/priority) carried via to_signal().
  Whoever produces the signal owns its semantics. Adding a new kind = sender writes one to_signal()
  call; the nucleus needs zero changes.
- Nucleus: pure signal → impulse translation. One rule for all kinds — no kind-specific logic,
  no dynamic event-fact injection (that's the sender's job).
- WokeConfig(ConfigType): hot-editable persona config for the woke event only.
  The nucleus __aenter__ self-triggers woke via _build_woke_signal(), which resolves hints
  from config, injects static fact + dynamic event facts (sleep gap, boot anomaly), then sends
  through the normal add_signal → _build_impulse path.
- Steady-state environment facts (time/date/uptime) live in EnvironmentChannel(context_messages),
  fed per-frame via Shell → moss_dynamic. They do not belong in the woke impulse.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from pathlib import Path
from random import choice
from typing import Callable, Iterable

from pydantic import Field
from typing_extensions import Self

from ghoshell_container import IoCContainer
from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.contracts.configs import ConfigStore, ConfigType
from ghoshell_moss.contracts.logger import get_moss_logger
from ghoshell_moss.core.blueprint.mindflow import (
    Impulse,
    Nucleus,
    NucleusMeta,
    Priority,
    Signal,
    SignalMeta,
    SignalName,
)
from ghoshell_moss.message import Message

__all__ = [
    "KIND_APP_READY",
    "KIND_WOKE",
    "LifecycleNucleus",
    "LifecycleNucleusMeta",
    "LifecycleSignal",
    "WokeConfig",
]

KIND_WOKE = "woke"
KIND_APP_READY = "app_ready"


# ---------------------------------------------------------------------------
# Event fact functions — zero-dependency, synchronous, deterministic
# ---------------------------------------------------------------------------


def _fact_sleep_gap(
    now: datetime | None = None, last_alive_file: Path | None = None,
) -> str | None:
    """Compute sleep duration from last_alive timestamp. No record or <5min → None."""
    now = now or datetime.now()
    try:
        if last_alive_file is None or not last_alive_file.exists():
            return None
        last_str = last_alive_file.read_text().strip()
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
    """Flag deep-night boot as anomalous."""
    now = now or datetime.now()
    if now.hour < 5:
        return "深夜开机，这个点被唤醒挺意外的"
    return None


def _assemble_event_facts(
    now: datetime | None = None, last_alive_file: Path | None = None,
) -> list[str]:
    """Collect dynamic event facts. Called only for woke signal construction."""
    now = now or datetime.now()
    results: list[str] = []
    for fn, kwargs in [
        (_fact_sleep_gap, {"last_alive_file": last_alive_file}),
        (_fact_boot_anomaly, {}),
    ]:
        try:
            result = fn(now, **kwargs)
            if result:
                results.append(result.strip("。"))
        except Exception:
            pass
    return results


def _write_last_alive(last_alive_file: Path) -> None:
    """Persist current timestamp for next woke's sleep-gap computation."""
    try:
        last_alive_file.parent.mkdir(parents=True, exist_ok=True)
        last_alive_file.write_text(datetime.now().isoformat())
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


class WokeConfig(ConfigType):
    """Persona config for the woke event. Hot-editable via lifecycle.yml.

    Other lifecycle kinds (app_ready, etc.) do not need config entries — their
    senders own the semantics and pass everything through to_signal().
    """

    hints: list[str] = Field(
        default_factory=list,
        description="behavior hints for the LLM; one randomly picked per woke",
    )
    fact: str = Field(
        default="",
        description="static fact injected as percept (e.g. system readiness state)",
    )
    stale_timeout: float = Field(
        default=60.0,
        description="seconds the woke impulse stays consumable before being silently "
        "dropped; raise this if slow startup makes the greeting expire before the "
        "brain is ready",
    )

    @classmethod
    def conf_name(cls) -> str:
        return "lifecycle"


# ---------------------------------------------------------------------------
# Signal
# ---------------------------------------------------------------------------


class LifecycleSignal(SignalMeta):
    """Self-lifecycle state change signal. Kind-only marker; semantics via to_signal().

    Adding a new kind requires nothing more than::

        LifecycleSignal(kind="my_event").to_signal(
            "some context message",
            hint="how the ghost should react",
            description="short summary",
            priority=Priority.NOTICE,
        )

    The nucleus does pure translation — no kind-specific branching, no config lookups.
    """

    kind: str = Field(description="lifecycle event kind, e.g. 'woke', 'app_ready'")

    @classmethod
    def signal_name(cls) -> str:
        return "lifecycle"

    @classmethod
    def priority(cls) -> Priority:
        return Priority.INFO


# ---------------------------------------------------------------------------
# Nucleus
# ---------------------------------------------------------------------------


class LifecycleNucleus(Nucleus):
    """Pure signal → impulse translation for lifecycle events.

    __aenter__ self-triggers woke via _build_woke_signal(), which resolves
    hints from WokeConfig + static fact + dynamic event facts, then sends
    through the normal add_signal → _build_impulse path.

    External events (app_ready, etc.) carry their own semantics via to_signal() —
    the nucleus translates them without any kind-specific logic.
    """

    NAME = "lifecycle_nucleus"

    def __init__(
        self,
        config: WokeConfig | None = None,
        *,
        name: str = NAME,
        logger: LoggerItf | None = None,
        last_alive_file: Path | None = None,
    ):
        self._config = config or WokeConfig()
        self._name = name
        self._logger = logger or get_moss_logger()
        self._is_running = False
        self._last_alive_file = last_alive_file

        # -- bus --
        self._signal_broadcast: Callable[[Signal], None] | None = None
        self._impulse_notify: Callable[[Impulse], None] | None = None

        # -- pending impulse (single-slot; at most one lifecycle impulse at a time) --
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
    # Signal → Impulse (pure translation)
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
        impulse = Impulse(
            source=self._name,
            priority=signal.priority,
            complete=True,
            hint=signal.hint,
            messages=list(signal.messages),
            description=signal.description or f"Lifecycle: {meta.kind}",
            stale_timeout=signal.stale_timeout or 10.0,
        )
        self._logger.info("Lifecycle: kind=%s → impulse", meta.kind)
        return impulse

    # =====================================================================
    # Woke signal construction
    # =====================================================================

    def _build_woke_signal(self) -> Signal:
        """Construct woke signal from config hints/fact + dynamic event facts."""
        hint = choice(self._config.hints) if self._config.hints else ""
        parts: list[str] = []
        if self._config.fact:
            parts.append(self._config.fact.rstrip("。"))
        event_facts = _assemble_event_facts(last_alive_file=self._last_alive_file)
        parts.extend(event_facts)
        messages: list[Message] = []
        if parts:
            fact_text = "。".join(parts) + "。"
            messages.append(Message.new(tag="lifecycle").with_content(fact_text))
        return LifecycleSignal(kind=KIND_WOKE).to_signal(
            *messages,
            hint=hint,
            description="Ghost woke up",
            stale_timeout=self._config.stale_timeout,
        )

    # =====================================================================
    # Impulse queue (single-slot)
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
    # Lifecycle
    # =====================================================================

    async def __aenter__(self) -> Self:
        self._is_running = True
        asyncio.create_task(self._delayed_woke_signal())
        return self

    async def _delayed_woke_signal(self) -> None:
        await asyncio.sleep(1)
        self.add_signal(self._build_woke_signal())

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        self._is_running = False
        self.clear()
        if self._last_alive_file is not None:
            _write_last_alive(self._last_alive_file)
        return None


# ---------------------------------------------------------------------------
# Meta
# ---------------------------------------------------------------------------


class LifecycleNucleusMeta(NucleusMeta):
    """Factory for LifecycleNucleus — loads WokeConfig from ConfigStore."""

    def name(self) -> str:
        return LifecycleNucleus.NAME

    def description(self) -> str:
        return "lifecycle nucleus — ghost state changes → normal arbitration"

    def signals(self) -> Iterable[type[SignalMeta]]:
        yield LifecycleSignal

    def factory(self, container: IoCContainer) -> Nucleus:
        from ghoshell_moss.contracts.workspace import Workspace
        from ghoshell_moss.core.blueprint.session import Session

        ws = container.force_fetch(Workspace)
        session = container.force_fetch(Session)
        last_alive_file = (
            ws.runtime()
            .sub_storage("lifecycle")
            .sub_storage(session.session_scope)
            .abspath()
            / "last_alive.txt"
        )

        store = container.force_fetch(ConfigStore)
        config = store.get_or_create(WokeConfig())
        return LifecycleNucleus(
            config=config,
            logger=container.get(LoggerItf),
            last_alive_file=last_alive_file,
        )
