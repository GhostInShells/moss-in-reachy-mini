"""TaskSignal + TaskNucleus tests: serialization roundtrip / thinking_effort forwarding / FIFO."""
import asyncio

import pytest

from framework.mindflow.task_nucleus import TaskNucleus, TaskNucleusMeta, TaskSignal
from ghoshell_moss.core.blueprint.mindflow import Priority, Signal


def _nucleus(notified: list | None = None):
    if notified is None:
        notified = []
    n = TaskNucleus(name="task_nucleus", description="test")
    n.with_bus(signal_broadcast=lambda s: None, impulse_notify=notified.append)
    return n, notified


# =====================================================================
# TaskSignal
# =====================================================================


def test_signal_name():
    assert TaskSignal.signal_name() == "task"


def test_signal_priority():
    assert TaskSignal.priority() == Priority.NOTICE


def test_signal_default_thinking_effort():
    assert TaskSignal().thinking_effort == ""


def test_from_signal_roundtrip():
    s = TaskSignal(
        task_id="gomoku-001",
        title="AI turn",
        content="board...",
        source="gomoku",
        thinking_effort="max",
    ).to_signal("board...", description="gomoku: AI turn")
    restored = TaskSignal.from_signal(s)
    assert restored is not None
    assert restored.task_id == "gomoku-001"
    assert restored.title == "AI turn"
    assert restored.source == "gomoku"
    assert restored.thinking_effort == "max"


def test_from_signal_default_thinking_effort_when_omitted():
    # 默认空串经 exclude_defaults 不进 metadata, from_signal 回落默认
    s = TaskSignal(source="gomoku", title="AI turn").to_signal("board...")
    restored = TaskSignal.from_signal(s)
    assert restored is not None
    assert restored.thinking_effort == ""


def test_from_signal_mismatch():
    wrong = Signal(name="other", priority=0)
    assert TaskSignal.from_signal(wrong) is None


# =====================================================================
# Signal → Impulse
# =====================================================================


@pytest.mark.asyncio
async def test_impulse_forwards_default_thinking_effort():
    # 默认空串 = 不指定, Articulator 自行决定档位
    n, notified = _nucleus()
    async with n:
        n.add_signal(TaskSignal(source="gomoku", title="AI turn").to_signal(
            "Your turn to play White.",
            description="gomoku: AI turn",
        ))
    assert len(notified) == 1
    assert notified[0].thinking_effort == ""
    assert notified[0].priority == Priority.NOTICE


@pytest.mark.asyncio
async def test_impulse_forwards_custom_thinking_effort():
    n, notified = _nucleus()
    async with n:
        n.add_signal(TaskSignal(
            source="gomoku", title="AI turn", thinking_effort="max",
        ).to_signal("Your turn to play White."))
    assert notified[0].thinking_effort == "max"


@pytest.mark.asyncio
async def test_impulse_id_uses_task_id():
    n, notified = _nucleus()
    async with n:
        n.add_signal(TaskSignal(
            task_id="gomoku-42", source="gomoku", title="AI turn",
        ).to_signal("Your turn."))
    assert notified[0].id == "gomoku-42"


@pytest.mark.asyncio
async def test_impulse_id_falls_back_to_signal_id():
    n, notified = _nucleus()
    async with n:
        sig = TaskSignal(source="gomoku", title="AI turn").to_signal("Your turn.")
        n.add_signal(sig)
    assert notified[0].id == sig.id


@pytest.mark.asyncio
async def test_description_composed_from_source_title():
    n, notified = _nucleus()
    async with n:
        n.add_signal(TaskSignal(source="gomoku", title="AI turn").to_signal("Your turn."))
    assert notified[0].description == "gomoku: AI turn"


@pytest.mark.asyncio
async def test_description_uses_signal_description_when_given():
    n, notified = _nucleus()
    async with n:
        n.add_signal(TaskSignal(source="gomoku", title="AI turn").to_signal(
            "Your turn.", description="custom desc",
        ))
    assert notified[0].description == "custom desc"


@pytest.mark.asyncio
async def test_impulse_messages_pass_through():
    n, notified = _nucleus()
    async with n:
        n.add_signal(TaskSignal(source="gomoku", title="AI turn").to_signal(
            "Your turn to play White.",
            hint="<apps.games_gomoku:ai_move />",
        ))
    assert len(notified[0].messages) == 1
    assert notified[0].messages[0].contents[0]["text"] == "Your turn to play White."
    assert notified[0].hint == "<apps.games_gomoku:ai_move />"


@pytest.mark.asyncio
async def test_fifo_aggregates_multiple_tasks():
    n, notified = _nucleus()
    async with n:
        n.add_signal(TaskSignal(source="gomoku", title="move 1").to_signal("first"))
        n.add_signal(TaskSignal(source="reminder", title="water plants").to_signal("second"))
    imp = notified[-1]
    texts = [m.contents[0]["text"] for m in imp.messages]
    assert texts == ["first", "second"]


@pytest.mark.asyncio
async def test_latest_thinking_effort_wins_on_fifo():
    n, notified = _nucleus()
    async with n:
        n.add_signal(TaskSignal(source="gomoku", title="move 1", thinking_effort="low").to_signal("first"))
        n.add_signal(TaskSignal(source="gomoku", title="move 2", thinking_effort="max").to_signal("second"))
    assert notified[-1].thinking_effort == "max"


@pytest.mark.asyncio
async def test_ignores_non_task_signal():
    n, notified = _nucleus()
    async with n:
        n.add_signal(Signal(name="other", priority=Priority.NOTICE))
    assert notified == []
    assert n.peek(no_stale=False) is None


# =====================================================================
# TaskNucleusMeta
# =====================================================================


def test_meta_name_and_signals():
    meta = TaskNucleusMeta()
    assert meta.name() == "task_nucleus"
    assert meta.signals() == [TaskSignal]


def test_meta_factory_produces_nucleus():
    meta = TaskNucleusMeta()
    n = meta.factory(_NullContainer())
    assert isinstance(n, TaskNucleus)
    assert n.name() == "task_nucleus"


class _NullContainer:
    def get(self, itf):
        return None
