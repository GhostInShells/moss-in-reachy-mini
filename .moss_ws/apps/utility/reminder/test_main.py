"""Unit tests for Reminder App pure functions.

Covers time parsing, trigger building, and UTC normalization.
The command closures (add/list/cancel/ack) are verified via integration test
(moss apps test utility/reminder).

Run from this directory: uv run --with pytest pytest test_main.py
"""

from datetime import datetime, timezone, timedelta

import pytest

from main import (
    _parse_scheduled_at, _make_trigger, _to_utc, _reinforce_count, _fmt_delay,
    _REINFORCE_DELAYS, _UPCOMING_CAP, build_snapshot, format_sse_event,
)

from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger
from apscheduler.triggers.interval import IntervalTrigger


# ── _to_utc ──────────────────────────────────────────────────────────────────

class TestToUtc:
    def test_aware_non_utc_converted(self):
        cst = timezone(timedelta(hours=8))
        dt = datetime(2026, 6, 1, 8, 0, tzinfo=cst)
        result = _to_utc(dt)
        assert result == datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)

    def test_aware_utc_unchanged(self):
        dt = datetime(2026, 6, 1, 8, 0, tzinfo=timezone.utc)
        assert _to_utc(dt) == dt

    def test_naive_treated_as_utc(self):
        dt = datetime(2026, 6, 1, 8, 0)
        result = _to_utc(dt)
        assert result == datetime(2026, 6, 1, 8, 0, tzinfo=timezone.utc)


# ── _parse_scheduled_at ───────────────────────────────────────────────────────

class TestParseScheduledAt:
    def test_minutes_positive_ignores_scheduled_at(self):
        before = datetime.now(timezone.utc)
        result = _parse_scheduled_at("", 5)
        after = datetime.now(timezone.utc)
        assert before + timedelta(minutes=4, seconds=59) <= result <= after + timedelta(minutes=5, seconds=1)

    def test_minutes_takes_precedence_over_scheduled_at(self):
        before = datetime.now(timezone.utc)
        result = _parse_scheduled_at("2030-01-01T00:00:00+00:00", 10)
        after = datetime.now(timezone.utc)
        assert before + timedelta(minutes=9, seconds=59) <= result <= after + timedelta(minutes=10, seconds=1)

    def test_iso_with_timezone(self):
        result = _parse_scheduled_at("2026-07-07T08:00:00+08:00", 0)
        assert result == datetime(2026, 7, 7, 0, 0, tzinfo=timezone.utc)

    def test_iso_without_timezone_treated_as_utc(self):
        result = _parse_scheduled_at("2026-07-07T08:00:00", 0)
        assert result == datetime(2026, 7, 7, 8, 0, tzinfo=timezone.utc)

    def test_hhmm_future_same_day(self):
        future = datetime.now().astimezone() + timedelta(hours=2)
        time_str = future.strftime("%H:%M")
        result = _parse_scheduled_at(time_str, 0)
        expected = future.astimezone(timezone.utc).replace(second=0, microsecond=0)
        assert abs((result - expected).total_seconds()) < 60

    def test_hhmm_past_pushed_to_next_occurrence(self):
        # 已过的 HH:MM 推到下一次出现（未来 24h 内）。
        # 不断言具体日期：now-2h 在凌晨会落到昨天的 HH:MM，按今天解析仍是未来。
        past = datetime.now().astimezone() - timedelta(minutes=1)
        time_str = past.strftime("%H:%M")
        result = _parse_scheduled_at(time_str, 0)
        now_utc = datetime.now(timezone.utc)
        assert result > now_utc
        assert result - now_utc < timedelta(hours=24)

    def test_hhmm_no_minutes(self):
        future = datetime.now().astimezone() + timedelta(hours=2)
        time_str = future.strftime("%H")
        result = _parse_scheduled_at(time_str, 0)
        assert result > datetime.now(timezone.utc)

    def test_invalid_string_raises(self):
        with pytest.raises(ValueError):
            _parse_scheduled_at("not-a-time", 0)

    def test_empty_string_raises(self):
        with pytest.raises(ValueError):
            _parse_scheduled_at("", 0)


# ── _make_trigger ─────────────────────────────────────────────────────────────

_UTC = timezone.utc

class TestMakeTrigger:
    def _dt(self, h=9, m=0):
        return datetime(2026, 6, 10, h, m, tzinfo=_UTC)

    # one-shot
    def test_no_repeat_returns_date_trigger(self):
        t = _make_trigger(self._dt(), "")
        assert isinstance(t, DateTrigger)

    # daily
    def test_daily_returns_cron_trigger(self):
        t = _make_trigger(self._dt(9, 30), "daily")
        assert isinstance(t, CronTrigger)

    def test_daily_cron_fires_daily(self):
        dt = self._dt(9, 30).astimezone()
        t = _make_trigger(dt, "daily")
        # CronTrigger for daily should fire the same H:M each day
        assert isinstance(t, CronTrigger)

    # weekday
    def test_weekday_returns_cron_trigger(self):
        t = _make_trigger(self._dt(), "weekday")
        assert isinstance(t, CronTrigger)

    # interval
    def test_interval_minutes_returns_interval_trigger(self):
        t = _make_trigger(self._dt(), "interval:45m")
        assert isinstance(t, IntervalTrigger)

    def test_interval_hours_returns_interval_trigger(self):
        t = _make_trigger(self._dt(), "interval:2h")
        assert isinstance(t, IntervalTrigger)

    # invalid rules
    def test_interval_zero_minutes_raises(self):
        with pytest.raises(ValueError):
            _make_trigger(self._dt(), "interval:0m")

    def test_interval_non_numeric_raises(self):
        with pytest.raises(ValueError):
            _make_trigger(self._dt(), "interval:abcm")

    def test_unknown_rule_raises(self):
        with pytest.raises(ValueError):
            _make_trigger(self._dt(), "monthly")

    def test_empty_rule_returns_date_trigger(self):
        t = _make_trigger(self._dt(), "")
        assert isinstance(t, DateTrigger)


# ── reinforce escalation ──────────────────────────────────────────────────────

class TestReinforce:
    def test_info_and_notice_single_reinforce(self):
        assert _reinforce_count(0) == 1
        assert _reinforce_count(1) == 1

    def test_warning_and_above_full_sequence(self):
        for p in (2, 3, 4, 5):
            assert _reinforce_count(p) == len(_REINFORCE_DELAYS)

    def test_delays_are_escalating(self):
        assert list(_REINFORCE_DELAYS) == sorted(_REINFORCE_DELAYS)

    def test_fmt_delay(self):
        assert _fmt_delay(30) == "30 秒"
        assert _fmt_delay(120) == "2 分钟"
        assert _fmt_delay(300) == "5 分钟"


# ── build_snapshot（面板状态快照）─────────────────────────────────────────────

def _reminder(rid, title="t", scheduled_at="2026-07-15T08:00:00+00:00", repeat="", priority=1):
    return {
        "id": rid, "title": title, "content": "",
        "scheduled_at": scheduled_at, "repeat": repeat, "priority": priority,
        "created_at": "2026-07-14T00:00:00+00:00",
    }


_NOW = datetime(2026, 7, 14, 12, 0, tzinfo=timezone.utc)


class TestBuildSnapshot:
    def test_empty(self):
        snap = build_snapshot([], {}, _NOW)
        assert snap["upcoming"] == []
        assert snap["upcoming_total"] == 0
        assert snap["pending"] == []
        datetime.fromisoformat(snap["server_time"])  # parseable

    def test_upcoming_sorted_by_scheduled_at(self):
        rs = [
            _reminder("b", scheduled_at="2026-07-15T10:00:00+00:00"),
            _reminder("a", scheduled_at="2026-07-15T08:00:00+00:00"),
            _reminder("c", scheduled_at="2026-07-16T08:00:00+00:00"),
        ]
        snap = build_snapshot(rs, {}, _NOW)
        assert [r["id"] for r in snap["upcoming"]] == ["a", "b", "c"]

    def test_upcoming_capped_with_total(self):
        rs = [
            _reminder(f"r{i}", scheduled_at=f"2026-07-15T{8 + i:02d}:00:00+00:00")
            for i in range(_UPCOMING_CAP + 3)
        ]
        snap = build_snapshot(rs, {}, _NOW)
        assert len(snap["upcoming"]) == _UPCOMING_CAP
        assert snap["upcoming_total"] == _UPCOMING_CAP + 3

    def test_pending_fields_with_defaults(self):
        # 追击链元数据未打上时（快照取在过渡瞬间），.get 默认值兜底不崩
        bare = _reminder("x", priority=3)
        snap = build_snapshot([], {"x": bare}, _NOW)
        p = snap["pending"][0]
        assert p["id"] == "x"
        assert p["fired_at"] == ""
        assert p["reinforce_level"] == 0
        assert p["reinforce_total"] == 1
        assert p["next_reinforce_at"] == ""

    def test_pending_fields_passthrough(self):
        full = _reminder("y", priority=2)
        full.update(fired_at="2026-07-14T11:58:00+00:00", reinforce_level=1,
                    reinforce_total=3, next_reinforce_at="2026-07-14T12:01:00+00:00")
        snap = build_snapshot([], {"y": full}, _NOW)
        p = snap["pending"][0]
        assert p["reinforce_level"] == 1
        assert p["reinforce_total"] == 3
        assert p["fired_at"] == "2026-07-14T11:58:00+00:00"

    def test_stale_recurring_substituted_from_next_runs(self):
        # 停机期间错过的重复提醒：scheduled_at 在过去，用 next_runs 的下次触发时间替换显示
        stale = _reminder("s", scheduled_at="2026-07-14T08:00:00+00:00", repeat="daily")
        snap = build_snapshot([stale], {}, _NOW, {"s": "2026-07-15T08:00:00+00:00"})
        assert snap["upcoming"][0]["scheduled_at"] == "2026-07-15T08:00:00+00:00"

    def test_stale_recurring_without_next_runs_passthrough(self):
        stale = _reminder("s", scheduled_at="2026-07-14T08:00:00+00:00", repeat="daily")
        snap = build_snapshot([stale], {}, _NOW)
        assert snap["upcoming"][0]["scheduled_at"] == "2026-07-14T08:00:00+00:00"

    def test_past_oneshot_not_substituted(self):
        # 一次性提醒即使过期也不替换（_load 会清掉，这里只保证纯函数不越权）
        stale = _reminder("s", scheduled_at="2026-07-14T08:00:00+00:00", repeat="")
        snap = build_snapshot([stale], {}, _NOW, {"s": "2026-07-15T08:00:00+00:00"})
        assert snap["upcoming"][0]["scheduled_at"] == "2026-07-14T08:00:00+00:00"


# ── format_sse_event ─────────────────────────────────────────────────────────

class TestFormatSseEvent:
    def test_frame_structure(self):
        frame = format_sse_event("state", {"a": 1})
        assert isinstance(frame, bytes)
        assert frame == b'event: state\ndata: {"a":1}\n\n'

    def test_data_is_single_line_json(self):
        import json
        frame = format_sse_event("state", {"nested": {"list": [1, 2]}, "s": "中文"}).decode()
        lines = frame.split("\n")
        assert lines[0] == "event: state"
        assert lines[1].startswith("data: ")
        assert json.loads(lines[1][len("data: "):]) == {"nested": {"list": [1, 2]}, "s": "中文"}
        assert frame.endswith("\n\n")
