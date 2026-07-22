"""LifecycleNucleus 单测: woke → impulse + 事件情境注入 / config 热改 / 未知 kind。"""
import asyncio

import pytest

from framework.mindflow.lifecycle_nucleus import (
    KIND_WOKE,
    _assemble_event_facts,
    _fact_boot_anomaly,
    _fact_sleep_gap,
    _last_alive_file,
    _write_last_alive,
    LifecycleConfig,
    LifecycleNucleus,
    LifecycleSignal,
)
from ghoshell_moss.core.blueprint.mindflow import ChallengeMode, Signal


class _FakeBus:
    """记录 signal_broadcast / impulse_notify 调用的假总线。"""

    def __init__(self):
        self.signals: list = []
        self.impulses: list = []

    def broadcast(self, signal):
        self.signals.append(signal)

    def notify(self, impulse):
        self.impulses.append(impulse)


def _nucleus(config: LifecycleConfig | None = None):
    """创建接线好的 LifecycleNucleus,用假总线收集 impulse。"""
    if config is None:
        config = LifecycleConfig()
    notified: list = []
    n = LifecycleNucleus(config=config)
    n.with_bus(signal_broadcast=lambda s: None, impulse_notify=notified.append)
    return n, notified


async def _enter(n: LifecycleNucleus, bus: _FakeBus | None = None):
    if bus is None:
        bus = _FakeBus()
    n.with_bus(bus.broadcast, bus.notify)
    await n.__aenter__()
    return bus


# =====================================================================
# woke → impulse(含事件情境注入)
# =====================================================================


@pytest.mark.asyncio
async def test_woke_produces_thinking_impulse():
    """woke 信号 → complete 思考 impulse,带 hint,不走 logos。messages 可为空(动态事实全空时 hint 已说明苏醒)。"""
    n, notified = _nucleus()
    n._is_running = True
    n.add_signal(LifecycleSignal(kind=KIND_WOKE).to_signal())
    assert len(notified) == 1
    imp = notified[0]
    assert imp.complete
    assert imp.hint
    assert "苏醒" in imp.hint if isinstance(imp.hint, str) else any("苏醒" in h for h in imp.hint)
    assert imp.logos == "", "生命周期核不发固定词池 logos"
    assert imp.mode in ("", ChallengeMode.default.value)
    assert imp.source == LifecycleNucleus.NAME
    assert n.peek() is imp


@pytest.mark.asyncio
async def test_fact_includes_event_context(tmp_path, monkeypatch):
    """impulse 的 fact 包含事件事实(sleep_gap),不含稳态环境事实(时间/日期已拆入 environment_channel)。"""
    from datetime import datetime, timedelta
    f = tmp_path / "last_alive.txt"
    monkeypatch.setattr("framework.mindflow.lifecycle_nucleus._last_alive_file", f)
    last = datetime.now() - timedelta(hours=7)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(last.isoformat())

    n, notified = _nucleus()
    async with n:
        n.add_signal(LifecycleSignal(kind=KIND_WOKE).to_signal())
        fact_text = notified[0].messages[0].contents[0]["text"]
        assert "睡了" in fact_text
        # 稳态环境事实不应在 woke impulse 里
        assert "现在是" not in fact_text
        assert "今天是周" not in fact_text


# =====================================================================
# 未知 kind / 空 config
# =====================================================================


@pytest.mark.asyncio
async def test_unknown_kind_ignored():
    """表里没有的 kind 静默忽略,不产 impulse。"""
    n, notified = _nucleus()
    n._is_running = True
    n.add_signal(LifecycleSignal(kind="bored").to_signal())
    assert notified == []
    assert n.peek() is None


@pytest.mark.asyncio
async def test_missing_woke_entry_no_broadcast():
    """config 里没有 woke entry → __aenter__ 不调度 woke 任务。"""
    cfg = LifecycleConfig()
    cfg.entries = {}  # 清空
    n = LifecycleNucleus(config=cfg)
    bus = _FakeBus()
    await _enter(n, bus)
    await asyncio.sleep(0)
    await asyncio.sleep(0)

    assert bus.signals == []
    assert n.peek(no_stale=False) is None


# =====================================================================
# effort 来自 config
# =====================================================================


@pytest.mark.asyncio
async def test_effort_from_config():
    cfg = LifecycleConfig()
    cfg.entries[KIND_WOKE].effort = "low"
    n, notified = _nucleus(config=cfg)
    async with n:
        n.add_signal(LifecycleSignal(kind=KIND_WOKE).to_signal())
        assert notified[0].thinking_effort == "low"


# =====================================================================
# Impulse 队列(单槽)
# =====================================================================


@pytest.mark.asyncio
async def test_pop_clears_pending():
    n, notified = _nucleus()
    async with n:
        n.add_signal(LifecycleSignal(kind=KIND_WOKE).to_signal())
        imp = n.peek(no_stale=False)
        assert imp is not None
        n.pop_impulse(imp)
        assert n.peek(no_stale=False) is None


@pytest.mark.asyncio
async def test_suppress_clears_pending():
    n, notified = _nucleus()
    async with n:
        n.add_signal(LifecycleSignal(kind=KIND_WOKE).to_signal())
        imp = n.peek(no_stale=False)
        n.suppress(imp)
        assert n.peek(no_stale=False) is None


@pytest.mark.asyncio
async def test_clear_clears_pending():
    n, notified = _nucleus()
    async with n:
        n.add_signal(LifecycleSignal(kind=KIND_WOKE).to_signal())
        assert n.peek(no_stale=False) is not None
        n.clear()
        assert n.peek(no_stale=False) is None


# =====================================================================
# 生命周期
# =====================================================================


@pytest.mark.asyncio
async def test_not_running_ignores_signal():
    n, notified = _nucleus()
    n.add_signal(LifecycleSignal(kind=KIND_WOKE).to_signal())
    assert notified == []
    assert n.peek(no_stale=False) is None


@pytest.mark.asyncio
async def test_exit_cancels_wake_task():
    n = LifecycleNucleus(config=LifecycleConfig())
    bus = _FakeBus()
    await _enter(n, bus)
    assert n.is_running()

    await n.__aexit__(None, None, None)
    assert not n.is_running()

    await asyncio.sleep(0)
    assert bus.signals == []  # woke 任务被取消，未广播


@pytest.mark.asyncio
async def test_exit_clears_pending_impulse():
    n, notified = _nucleus()
    async with n:
        n.add_signal(LifecycleSignal(kind=KIND_WOKE).to_signal())
        assert n.peek(no_stale=False) is not None
    # __aexit__ 清空
    assert n.peek(no_stale=False) is None


# =====================================================================
# 自广播(WakeSignal)
# =====================================================================


@pytest.mark.asyncio
async def test_self_broadcast_on_start():
    """__aenter__ 内直接 add_signal 自触发 woke → impulse。"""
    n = LifecycleNucleus(config=LifecycleConfig())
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
# 事件情境函数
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
    # 2026-07-21 是周二(weekday=1),工作日
    phrase = _fetch_date_semantic(datetime(2026, 7, 21, 12, 0))
    assert "周二" in phrase
    assert "工作日" in phrase


def test_fact_date_semantic_weekend():
    from datetime import datetime
    from framework.channels.environment import _fetch_date_semantic
    # 2026-07-25 是周六(weekday=5),周末
    phrase = _fetch_date_semantic(datetime(2026, 7, 25, 12, 0))
    assert "周六" in phrase
    assert "周末" in phrase


def test_assemble_event_facts_includes_both():
    """_assemble_event_facts 只返回事件事实(睡眠/异常),不含时段/日期(已拆到 environment_channel)。"""
    from datetime import datetime
    from pathlib import Path
    import tempfile

    # 设一个 last_alive 让 sleep_gap 有产出
    p = Path(tempfile.mkdtemp()) / "last_alive.txt"
    p.write_text("2026-07-21T05:00:00")
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(
        "framework.mindflow.lifecycle_nucleus._last_alive_file", p
    )
    try:
        results = _assemble_event_facts(datetime(2026, 7, 21, 8, 30))
        # 只含事件事实,不含时间/日期
        assert not any("现在是" in r for r in results), f"should not contain time: {results}"
        assert not any("今天是周" in r for r in results), f"should not contain date: {results}"
        # sleep_gap 应该产出
        assert any("睡了" in r for r in results), f"should contain sleep gap: {results}"
    finally:
        monkeypatch.undo()
        p.unlink(missing_ok=True)


def test_fact_sleep_gap_no_file_returns_none(tmp_path, monkeypatch):
    """无 last_alive 文件 → 返回 None。"""
    monkeypatch.setattr(
        "framework.mindflow.lifecycle_nucleus._last_alive_file",
        tmp_path / "nonexistent.txt",
    )
    from datetime import datetime
    assert _fact_sleep_gap(datetime(2026, 7, 21, 8, 30)) is None


def test_fact_sleep_gap_short_gap(tmp_path, monkeypatch):
    """间隔小于 1 分钟 → 返回 None(可能是重启,不用提)。"""
    from datetime import datetime
    f = tmp_path / "last_alive.txt"
    monkeypatch.setattr(
        "framework.mindflow.lifecycle_nucleus._last_alive_file", f
    )
    f.write_text("2026-07-21T08:29:30")
    assert _fact_sleep_gap(datetime(2026, 7, 21, 8, 30, 0)) is None


def test_fact_sleep_gap_minutes(tmp_path, monkeypatch):
    """间隔几分钟 → 「你只睡了不到X分钟」。"""
    from datetime import datetime
    f = tmp_path / "last_alive.txt"
    monkeypatch.setattr(
        "framework.mindflow.lifecycle_nucleus._last_alive_file", f
    )
    f.write_text("2026-07-21T08:20:00")
    result = _fact_sleep_gap(datetime(2026, 7, 21, 8, 30, 0))
    assert "不到" in result
    assert "分钟" in result


def test_fact_sleep_gap_hours(tmp_path, monkeypatch):
    """间隔几小时 → 「你睡了大约X小时」。"""
    from datetime import datetime
    f = tmp_path / "last_alive.txt"
    monkeypatch.setattr(
        "framework.mindflow.lifecycle_nucleus._last_alive_file", f
    )
    f.write_text("2026-07-21T01:00:00")
    result = _fact_sleep_gap(datetime(2026, 7, 21, 8, 30, 0))
    assert "睡了大约" in result
    assert "小时" in result


def test_write_last_alive_creates_file(tmp_path, monkeypatch):
    """_write_last_alive 落盘时间戳文件。"""
    from datetime import datetime
    f = tmp_path / "last_alive.txt"
    monkeypatch.setattr(
        "framework.mindflow.lifecycle_nucleus._last_alive_file", f
    )
    _write_last_alive()
    assert f.exists()
    # 能 roundtrip 解析
    parsed = datetime.fromisoformat(f.read_text().strip())
    assert isinstance(parsed, datetime)


@pytest.mark.asyncio
async def test_fact_includes_sleep_gap_when_present(tmp_path, monkeypatch):
    """有 last_alive 记录时,woke impulse 的 fact 包含 sleep gap。"""
    f = tmp_path / "last_alive.txt"
    monkeypatch.setattr(
        "framework.mindflow.lifecycle_nucleus._last_alive_file", f
    )
    from datetime import datetime, timedelta
    last = datetime.now() - timedelta(hours=7)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(last.isoformat())

    n, notified = _nucleus()
    async with n:
        n.add_signal(LifecycleSignal(kind=KIND_WOKE).to_signal())
        fact_text = notified[0].messages[0].contents[0]["text"]
        assert "睡了大约" in fact_text


def test_fact_boot_anomaly_deep_night():
    """凌晨 0-5 点 → 标注异常开机。"""
    from datetime import datetime
    result = _fact_boot_anomaly(datetime(2026, 7, 21, 3, 0))
    assert result is not None
    assert "深夜" in result


def test_fact_boot_anomaly_morning():
    """早晨 6 点后 → 不标注。"""
    from datetime import datetime
    assert _fact_boot_anomaly(datetime(2026, 7, 21, 8, 30)) is None


def test_fact_boot_anomaly_boundary():
    """凌晨 4:59 标注,5:00 不标注。"""
    from datetime import datetime
    assert _fact_boot_anomaly(datetime(2026, 7, 21, 4, 59)) is not None
    assert _fact_boot_anomaly(datetime(2026, 7, 21, 5, 0)) is None


def test_config_default_has_only_woke():
    cfg = LifecycleConfig()
    assert list(cfg.entries) == [KIND_WOKE]
    assert cfg.entries[KIND_WOKE].hint


# =====================================================================
# _pick_random
# =====================================================================


def test_pick_random_single_string():
    from framework.mindflow.lifecycle_nucleus import _pick_random
    assert _pick_random("hello") == "hello"


def test_pick_random_from_list():
    from framework.mindflow.lifecycle_nucleus import _pick_random
    items = ["a", "b", "c"]
    for _ in range(20):
        assert _pick_random(items) in items


# =====================================================================
# =====================================================================
# hint / fact 列表随机抽取(集成)
# =====================================================================


@pytest.mark.asyncio
async def test_hint_list_random_pick():
    """hint 为列表时,impulse 的 hint 应为其中一句。"""
    n, notified = _nucleus()
    cfg = LifecycleConfig()
    cfg.entries[KIND_WOKE].hint = ["hint-a", "hint-b", "hint-c"]
    n2, notified2 = _nucleus(config=cfg)
    async with n2:
        n2.add_signal(LifecycleSignal(kind=KIND_WOKE).to_signal())
        assert notified2[0].hint in ["hint-a", "hint-b", "hint-c"]


@pytest.mark.asyncio
async def test_fact_list_random_pick():
    """fact 为列表时,impulse 的 fact 应包含其中一句。"""
    cfg = LifecycleConfig()
    cfg.entries[KIND_WOKE].fact = ["醒来了。", "苏醒。", "刚醒。"]
    n, notified = _nucleus(config=cfg)
    async with n:
        n.add_signal(LifecycleSignal(kind=KIND_WOKE).to_signal())
        fact_text = notified[0].messages[0].contents[0]["text"]
        assert any(variant.rstrip("。") in fact_text for variant in ["醒来了", "苏醒", "刚醒"])


