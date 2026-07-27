"""LifecycleNucleus tests: woke signal construction / pure translation / event facts / queue."""
import asyncio
from pathlib import Path

import pytest

from framework.mindflow.lifecycle_nucleus import (
    KIND_WOKE,
    _assemble_event_facts,
    _fact_boot_anomaly,
    _fact_sleep_gap,
    _write_last_alive,
    LifecycleNucleus,
    LifecycleSignal,
    WokeConfig,
)
from ghoshell_moss.core.blueprint.mindflow import ChallengeMode, Signal


class _FakeBus:
    """Records signal_broadcast / impulse_notify calls."""

    def __init__(self):
        self.signals: list = []
        self.impulses: list = []

    def broadcast(self, signal):
        self.signals.append(signal)

    def notify(self, impulse):
        self.impulses.append(impulse)


def _nucleus(config=None, last_alive_file=None):
    """Create a wired LifecycleNucleus with a fake bus collecting impulses."""
    if config is None:
        config = WokeConfig()
    notified: list = []
    n = LifecycleNucleus(config=config, last_alive_file=last_alive_file)
    n.with_bus(signal_broadcast=lambda s: None, impulse_notify=notified.append)
    return n, notified


async def _enter(n, bus=None):
    if bus is None:
        bus = _FakeBus()
    n.with_bus(bus.broadcast, bus.notify)
    await n.__aenter__()
    return bus


# =====================================================================
# Signal → Impulse (pure translation)
# =====================================================================


@pytest.mark.asyncio
async def test_signal_produces_impulse():
    """Any lifecycle signal — with hint, messages, description — produces an impulse."""
    n, notified = _nucleus()
    n._is_running = True
    n.add_signal(LifecycleSignal(kind=KIND_WOKE).to_signal(
        "醒了。",
        hint="自然地打个招呼",
        description="test woke",
    ))
    assert len(notified) == 1
    imp = notified[0]
    assert imp.complete
    assert imp.hint == "自然地打个招呼"
    assert imp.source == LifecycleNucleus.NAME
    assert imp.description == "test woke"
    assert imp.mode in ("", ChallengeMode.default.value)
    assert n.peek() is imp


@pytest.mark.asyncio
async def test_unknown_kind_passes_through():
    """Kinds not known to the nucleus (e.g. 'bored') pass through unchanged."""
    n, notified = _nucleus()
    n._is_running = True
    n.add_signal(LifecycleSignal(kind="bored").to_signal(
        "有点无聊。",
        hint="随便说点什么",
        description="ghost is bored",
    ))
    assert len(notified) == 1
    assert notified[0].description == "ghost is bored"
    assert notified[0].hint == "随便说点什么"


@pytest.mark.asyncio
async def test_signal_without_hint_still_produces_impulse():
    """Signal with no hint/messages still translates to an impulse (sender chose not to)."""
    n, notified = _nucleus()
    n._is_running = True
    n.add_signal(LifecycleSignal(kind="custom").to_signal())
    assert len(notified) == 1
    assert notified[0].hint == ""
    assert notified[0].messages == []


@pytest.mark.asyncio
async def test_signal_stale_timeout_respected():
    """Signal's stale_timeout is passed through to the impulse."""
    n, notified = _nucleus()
    n._is_running = True
    n.add_signal(LifecycleSignal(kind=KIND_WOKE).to_signal(
        stale_timeout=30.0,
    ))
    assert notified[0].stale_timeout == 30.0


# =====================================================================
# Woke signal construction
# =====================================================================


@pytest.mark.asyncio
async def test_woke_signal_from_config_hints():
    """_build_woke_signal picks randomly from config.hints."""
    cfg = WokeConfig()
    cfg.hints = ["hint-a", "hint-b", "hint-c"]
    n, notified = _nucleus(config=cfg)
    async with n:
        assert len(notified) == 1
        assert notified[0].hint in ["hint-a", "hint-b", "hint-c"]


@pytest.mark.asyncio
async def test_woke_signal_empty_hints():
    """Empty hints → woke hint is empty string."""
    cfg = WokeConfig()
    cfg.hints = []
    n, notified = _nucleus(config=cfg)
    async with n:
        assert len(notified) == 1
        assert notified[0].hint == ""


@pytest.mark.asyncio
async def test_woke_signal_includes_config_fact():
    """Config.fact is injected as a lifecycle message."""
    cfg = WokeConfig()
    cfg.fact = "你刚苏醒。身体、应用还在启动中。"
    n, notified = _nucleus(config=cfg)
    async with n:
        imp = notified[0]
        assert len(imp.messages) >= 1
        fact_text = imp.messages[0].contents[0]["text"]
        assert "身体" in fact_text


@pytest.mark.asyncio
async def test_woke_signal_includes_event_context(tmp_path):
    """Woke impulse includes dynamic event facts (sleep_gap), not steady-state facts."""
    from datetime import datetime, timedelta
    f = tmp_path / "last_alive.txt"
    last = datetime.now() - timedelta(hours=7)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(last.isoformat())

    n, notified = _nucleus(last_alive_file=f)
    async with n:
        imp = notified[0]
        # event facts are injected by _build_woke_signal
        assert any("睡了" in m.contents[0]["text"] for m in imp.messages)
        # steady-state facts (time/date) are NOT in woke impulse
        for m in imp.messages:
            text = m.contents[0]["text"] if m.contents else ""
            assert "现在是" not in text
            assert "今天是周" not in text


@pytest.mark.asyncio
async def test_woke_signal_no_event_facts_when_none():
    """No last_alive file → no event facts in impulse (still has config fact if any)."""
    from pathlib import Path as _Path
    n, notified = _nucleus(last_alive_file=_Path("/nonexistent/path"))
    async with n:
        imp = notified[0]
        assert not any("睡了" in m.contents[0]["text"] for m in imp.messages)


@pytest.mark.asyncio
async def test_external_kind_no_event_facts():
    """app_ready (or any non-woke kind) does NOT get event facts. Only woke injects them."""
    n, notified = _nucleus()
    n._is_running = True
    n.add_signal(LifecycleSignal(kind="app_ready").to_signal(
        "MOSHI 已就绪。",
        hint="介绍系统能力",
        description="moshi:ready",
    ))
    assert len(notified) == 1
    # messages are just what the sender passed; no sleep_gap or boot_anomaly injected
    for m in notified[0].messages:
        text = m.contents[0]["text"] if m.contents else ""
        assert "睡了" not in text
        assert "深夜开机" not in text


# =====================================================================
# Impulse queue (single-slot)
# =====================================================================


@pytest.mark.asyncio
async def test_pop_clears_pending():
    n, notified = _nucleus()
    async with n:
        n.add_signal(LifecycleSignal(kind=KIND_WOKE).to_signal(hint="test"))
        imp = n.peek(no_stale=False)
        assert imp is not None
        n.pop_impulse(imp)
        assert n.peek(no_stale=False) is None


@pytest.mark.asyncio
async def test_suppress_clears_pending():
    n, notified = _nucleus()
    async with n:
        n.add_signal(LifecycleSignal(kind=KIND_WOKE).to_signal(hint="test"))
        imp = n.peek(no_stale=False)
        n.suppress(imp)
        assert n.peek(no_stale=False) is None


@pytest.mark.asyncio
async def test_clear_clears_pending():
    n, notified = _nucleus()
    async with n:
        n.add_signal(LifecycleSignal(kind=KIND_WOKE).to_signal(hint="test"))
        assert n.peek(no_stale=False) is not None
        n.clear()
        assert n.peek(no_stale=False) is None


# =====================================================================
# Lifecycle
# =====================================================================


@pytest.mark.asyncio
async def test_not_running_ignores_signal():
    n, notified = _nucleus()
    n.add_signal(LifecycleSignal(kind=KIND_WOKE).to_signal(hint="test"))
    assert notified == []
    assert n.peek(no_stale=False) is None


@pytest.mark.asyncio
async def test_exit_stops_and_clears():
    n = LifecycleNucleus(config=WokeConfig())
    bus = _FakeBus()
    await _enter(n, bus)
    assert n.is_running()

    await n.__aexit__(None, None, None)
    assert not n.is_running()

    await asyncio.sleep(0)
    assert bus.signals == []


@pytest.mark.asyncio
async def test_exit_clears_pending_impulse():
    n, notified = _nucleus()
    async with n:
        n.add_signal(LifecycleSignal(kind=KIND_WOKE).to_signal(hint="test"))
        assert n.peek(no_stale=False) is not None
    # __aexit__ cleared
    assert n.peek(no_stale=False) is None


@pytest.mark.asyncio
async def test_self_broadcast_on_start():
    """__aenter__ self-triggers woke via _build_woke_signal → impulse."""
    n = LifecycleNucleus(config=WokeConfig())
    bus = _FakeBus()
    await _enter(n, bus)

    assert len(bus.impulses) == 1
    assert bus.impulses[0].source == LifecycleNucleus.NAME


# =====================================================================
# LifecycleSignal
# =====================================================================


def test_signal_name():
    assert LifecycleSignal.signal_name() == "lifecycle"


def test_signal_priority():
    assert LifecycleSignal.priority().value == 0  # INFO


def test_signal_kind_required():
    with pytest.raises(Exception):
        LifecycleSignal()


def test_signal_from_signal_mismatch():
    wrong = Signal(name="wrong_name", priority=0)
    assert LifecycleSignal.from_signal(wrong) is None


def test_signal_from_signal_match():
    sig_signal = LifecycleSignal(kind="woke").to_signal()
    restored = LifecycleSignal.from_signal(sig_signal)
    assert restored is not None
    assert restored.kind == "woke"


# =====================================================================
# WokeConfig
# =====================================================================


def test_woke_config_defaults():
    cfg = WokeConfig()
    assert cfg.hints == []
    assert cfg.fact == ""
    assert cfg.conf_name() == "lifecycle"


# =====================================================================
# Event fact functions
# =====================================================================


def test_fact_sleep_gap_no_file_returns_none(tmp_path):
    from datetime import datetime
    assert _fact_sleep_gap(
        datetime(2026, 7, 21, 8, 30),
        last_alive_file=tmp_path / "nonexistent.txt",
    ) is None


def test_fact_sleep_gap_short_gap(tmp_path):
    from datetime import datetime
    f = tmp_path / "last_alive.txt"
    f.write_text("2026-07-21T08:29:30")
    assert _fact_sleep_gap(
        datetime(2026, 7, 21, 8, 30, 0), last_alive_file=f
    ) is None


def test_fact_sleep_gap_minutes(tmp_path):
    from datetime import datetime
    f = tmp_path / "last_alive.txt"
    f.write_text("2026-07-21T08:20:00")
    result = _fact_sleep_gap(datetime(2026, 7, 21, 8, 30, 0), last_alive_file=f)
    assert "不到" in result
    assert "分钟" in result


def test_fact_sleep_gap_hours(tmp_path):
    from datetime import datetime
    f = tmp_path / "last_alive.txt"
    f.write_text("2026-07-21T01:00:00")
    result = _fact_sleep_gap(datetime(2026, 7, 21, 8, 30, 0), last_alive_file=f)
    assert "睡了大约" in result
    assert "小时" in result


def test_write_last_alive_creates_file(tmp_path):
    from datetime import datetime
    f = tmp_path / "last_alive.txt"
    _write_last_alive(f)
    assert f.exists()
    parsed = datetime.fromisoformat(f.read_text().strip())
    assert isinstance(parsed, datetime)


def test_fact_boot_anomaly_deep_night():
    from datetime import datetime
    result = _fact_boot_anomaly(datetime(2026, 7, 21, 3, 0))
    assert result is not None
    assert "深夜" in result


def test_fact_boot_anomaly_morning():
    from datetime import datetime
    assert _fact_boot_anomaly(datetime(2026, 7, 21, 8, 30)) is None


def test_fact_boot_anomaly_boundary():
    from datetime import datetime
    assert _fact_boot_anomaly(datetime(2026, 7, 21, 4, 59)) is not None
    assert _fact_boot_anomaly(datetime(2026, 7, 21, 5, 0)) is None


def test_assemble_event_facts_includes_both():
    """_assemble_event_facts returns only event facts (sleep/boot), not time/date."""
    from datetime import datetime
    import tempfile

    p = Path(tempfile.mkdtemp()) / "last_alive.txt"
    p.write_text("2026-07-21T05:00:00")
    try:
        results = _assemble_event_facts(
            datetime(2026, 7, 21, 8, 30), last_alive_file=p
        )
        assert not any("现在是" in r for r in results), f"should not contain time: {results}"
        assert not any("今天是周" in r for r in results), f"should not contain date: {results}"
        assert any("睡了" in r for r in results), f"should contain sleep gap: {results}"
    finally:
        p.unlink(missing_ok=True)


# =====================================================================
# Environment channel tests (cross-module, unchanged)
# =====================================================================


def test_fact_time_of_day_morning():
    from datetime import datetime
    from framework.channels.environment import _fetch_time_of_day
    phrase = _fetch_time_of_day(datetime(2026, 7, 21, 8, 30))
    assert "8点多" in phrase
    assert "清晨" in phrase or "上午" in phrase


def test_fact_time_of_day_evening():
    from datetime import datetime
    from framework.channels.environment import _fetch_time_of_day
    phrase = _fetch_time_of_day(datetime(2026, 7, 21, 21, 15))
    assert "9点多" in phrase
    assert "晚上" in phrase


def test_fact_time_of_day_midnight():
    from datetime import datetime
    from framework.channels.environment import _fetch_time_of_day
    phrase = _fetch_time_of_day(datetime(2026, 7, 21, 2, 0))
    assert "凌晨" in phrase


def test_fact_date_semantic_weekday():
    from datetime import datetime
    from framework.channels.environment import _fetch_date_semantic
    phrase = _fetch_date_semantic(datetime(2026, 7, 21, 12, 0))
    assert "周二" in phrase
    assert "工作日" in phrase


def test_fact_date_semantic_weekend():
    from datetime import datetime
    from framework.channels.environment import _fetch_date_semantic
    phrase = _fetch_date_semantic(datetime(2026, 7, 25, 12, 0))
    assert "周六" in phrase
    assert "周末" in phrase
