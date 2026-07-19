import asyncio
import logging
from unittest.mock import MagicMock

from framework.vision.presence_detector import PresenceEvent
from moss_in_reachy_mini.state import waken as waken_module
from moss_in_reachy_mini.state.waken import WakenState


def _make_state(head, perceiver, tracker):
    """绕过 __init__（会构造一堆 PyCommand），只装配感知信号路径需要的字段。"""
    ws = WakenState.__new__(WakenState)
    ws._head = head
    ws._perceiver = perceiver
    ws._head_tracker = tracker
    ws.logger = logging.getLogger("test_waken")
    return ws


def _left_event(track_id="track_1", name="王世奇"):
    return PresenceEvent(
        type="person_left", name=name, timestamp=0.0, is_known=True, track_id=track_id,
    )


def _signal_text(sig):
    parts = []
    for msg in sig.messages:
        for c in msg.contents:
            if isinstance(c, dict) and c.get("type") == "text":
                parts.append(c.get("text", ""))
    return "".join(parts)


def test_on_idle_person_left_emits_no_signal(monkeypatch):
    """person_left 不再产 signal（e0a1aba 收敛视觉 signal：
    _VISION_DESC 已注释掉 person_left，认识的人离开也不发）；
    shell 也不驱动扫视——找不找、怎么找交给 ghost 自主决定。"""
    head = MagicMock()
    perceiver = MagicMock()
    tracker = MagicMock()
    tracker.track_id = ""
    ws = _make_state(head, perceiver, tracker)

    captured = []
    monkeypatch.setattr(waken_module.CommandUtil, "send_signal", lambda sig: captured.append(sig))

    drained = [[_left_event()]]
    perceiver.drain_events.side_effect = lambda: drained.pop(0) if drained else []

    async def _inner():
        async def _idle():
            await asyncio.sleep(0.05)  # head_task 短暂 pending，让 idle 回路跑一轮 drain
        head.on_idle = _idle
        task = asyncio.create_task(ws.on_idle())
        await asyncio.sleep(0.15)
        if not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    asyncio.run(_inner())

    # person_left 被 _VISION_DESC 过滤，不发任何 signal
    assert captured == []
    # Head 上已无扫视方法，shell 不驱动找人
    assert not hasattr(head, "search") or not head.search.called


def _appeared(track_id, name, is_known=True):
    return PresenceEvent(
        type="person_appeared", name=name, timestamp=0.0, is_known=is_known, track_id=track_id,
    )


def _gesture(track_id, name):
    return PresenceEvent(
        type="gesture_open_palm", name=name, timestamp=0.0, is_known=True, track_id=track_id,
    )


def test_on_idle_dedups_events_per_user(monkeypatch):
    """走真 on_idle：同一 track 的 appeared+left 只保留最新的 left
    （left 无文案被过滤，故 Alice 完全不出现——若 dedup 坏了 appeared 会存活并发文案），
    不同 track 各留一条，最终压进同一条 <vision> 信号。"""
    head = MagicMock()
    perceiver = MagicMock()
    tracker = MagicMock()
    tracker.track_id = ""
    ws = _make_state(head, perceiver, tracker)

    captured = []
    monkeypatch.setattr(waken_module.CommandUtil, "send_signal", lambda sig: captured.append(sig))

    drained = [[
        _appeared("track_1", "Alice"),
        _left_event("track_1", "Alice"),
        _gesture("track_2", "Bob"),
    ]]
    perceiver.drain_events.side_effect = lambda: drained.pop(0) if drained else []

    async def _inner():
        async def _idle():
            await asyncio.sleep(0.05)
        head.on_idle = _idle
        task = asyncio.create_task(ws.on_idle())
        await asyncio.sleep(0.15)
        if not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    asyncio.run(_inner())

    assert len(captured) == 1
    text = _signal_text(captured[0])
    # track_1 真 dedup 只留最新的 left（left 无文案），appeared 被丢弃 → Alice 不出现。
    # 若 dedup 坏了（appeared 存活），这里会出现 "视野中出现了 Alice" 而失败。
    assert "Alice" not in text
    # track_2 独立保留
    assert "Bob 向你张开手掌" in text


def test_emit_compresses_batch_into_single_signal(monkeypatch):
    """一批多人的感知文案压成一条 <vision> signal，文案换行拼接。"""
    tracker = MagicMock()
    tracker.track_id = ""
    ws = _make_state(MagicMock(), MagicMock(), tracker)
    captured = []
    monkeypatch.setattr(waken_module.CommandUtil, "send_signal", lambda sig: captured.append(sig))

    descriptions = [ws._describe(_appeared("track_1", "Alice")),
                    ws._describe(_gesture("track_2", "Bob"))]
    descriptions = [d for d in descriptions if d is not None]
    ws._emit_vision_signal(descriptions)

    assert len(captured) == 1  # 压成一条
    text = _signal_text(captured[0])
    assert "视野中出现了 Alice" in text
    assert "Bob 向你张开手掌" in text
    assert captured[0].messages[0].meta.tag == "vision"


def test_emit_empty_sends_nothing(monkeypatch):
    ws = _make_state(MagicMock(), MagicMock(), MagicMock())
    captured = []
    monkeypatch.setattr(waken_module.CommandUtil, "send_signal", lambda sig: captured.append(sig))
    ws._emit_vision_signal([])
    assert captured == []


def test_describe_left_returns_none():
    """person_left 已从 _VISION_DESC 摘除（e0a1aba 收敛视觉 signal），
    认识的人离开也不再产文案——找不找人由 ghost 自主决定。"""
    tracker = MagicMock()
    tracker.track_id = ""
    ws = _make_state(MagicMock(), MagicMock(), tracker)
    assert ws._describe(_left_event(name="Alice")) is None


def test_describe_filters_stranger_left_and_tracked_gesture():
    """陌生人 left 与『已在追踪对象』的手势都被过滤（返回 None）。"""
    tracker = MagicMock()
    tracker.track_id = "track_9"
    ws = _make_state(MagicMock(), MagicMock(), tracker)
    # 陌生人离开 → None
    stranger_left = PresenceEvent("person_left", "", 0.0, is_known=False, track_id="track_5")
    assert ws._describe(stranger_left) is None
    # 正在追踪的人打招呼 → None（冗余）
    assert ws._describe(_gesture("track_9", "Alice")) is None
    # 非追踪对象打招呼 → 有文案
    assert ws._describe(_gesture("track_3", "Bob")) is not None
