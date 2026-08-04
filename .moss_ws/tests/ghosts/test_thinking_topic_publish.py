"""T5 ThinkingTopic 发布单测: _stream_thinking_to_session 生命周期事件.

事件流用真 pydantic-ai ThinkingPart/PartStartEvent/PartDeltaEvent/PartEndEvent
构造, ghost 用真 LynnGhost + MagicMock 容器 (与 test_interrupted_logos 同款),
验证 started/ended 发布边界 (段开始/段结束/残余 flush 补发)、打断不悬挂、
off 档零发布、摘要截断。
"""

import pytest
from unittest.mock import MagicMock

from ghoshell_container import IoCContainer
from ghoshell_moss.core.blueprint.matrix import Matrix
from pydantic_ai.messages import (
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    ThinkingPart,
    ThinkingPartDelta,
)

from framework.topics.thinking import ThinkingTopic
from MOSS.ghosts.lynn import LynnGhost, LynnMeta

pytestmark = pytest.mark.asyncio


def mk_ghost() -> LynnGhost:
    meta = LynnMeta(name="test", description="test", soul_path="test.md")
    container = MagicMock(spec=IoCContainer)
    return LynnGhost(meta=meta, agent=MagicMock(), container=container)


def _published(ghost) -> list[ThinkingTopic]:
    pub = ghost._container.get(Matrix).session.topics.pub
    return [c.args[0] for c in pub.call_args_list]


def _thinking_outputs(ghost) -> list[str]:
    output = ghost._container.get(Matrix).session.output
    return [
        str(c.args[1]) for c in output.call_args_list if c.args and c.args[0] == "thinking"
    ]


async def _run(ghost, events, effort: str = "high") -> None:
    async def _stream():
        for e in events:
            yield e

    await ghost._stream_thinking_to_session(None, _stream(), effort=effort)


def _start(idx, content):
    return PartStartEvent(index=idx, part=ThinkingPart(content))


def _delta(idx, content_delta):
    return PartDeltaEvent(index=idx, delta=ThinkingPartDelta(content_delta=content_delta))


def _end(idx, content):
    return PartEndEvent(index=idx, part=ThinkingPart(content))


async def test_single_segment_started_then_ended():
    ghost = mk_ghost()
    await _run(ghost, [
        _start(0, "第一段思考"),
        _delta(0, "补充"),
        _end(0, "第一段思考补充"),
    ])
    topics = _published(ghost)
    assert [t.kind for t in topics] == ["started", "ended"]
    assert topics[0].ghost == "test"
    assert topics[0].thinking_effort == "high"
    assert topics[1].summary == "第一段思考补充"


async def test_no_thinking_part_publishes_nothing():
    ghost = mk_ghost()
    await _run(ghost, [])
    assert _published(ghost) == []


async def test_interleaved_multiple_segments_emit_pairs():
    ghost = mk_ghost()
    await _run(ghost, [
        _start(0, "第一段"),
        _end(0, "第一段"),
        _start(1, "第二段"),
        _end(1, "第二段"),
    ])
    topics = _published(ghost)
    assert [t.kind for t in topics] == ["started", "ended", "started", "ended"]
    # ended 摘要累计到该点为止
    assert topics[1].summary == "第一段"
    assert topics[3].summary == "第一段\n第二段"


async def test_overlapping_parts_emit_single_pair():
    ghost = mk_ghost()
    await _run(ghost, [
        _start(0, "A"),
        _start(1, "B"),
        _end(1, "B"),
        _end(0, "A"),
    ])
    topics = _published(ghost)
    assert [t.kind for t in topics] == ["started", "ended"]


async def test_residual_flush_publishes_ended_on_truncation():
    # run_stream 截断: 思考 part 开了但没收到 PartEndEvent — finally 里 flush 并补发 ended
    ghost = mk_ghost()
    await _run(ghost, [
        _start(0, "残余思考"),
        _delta(0, "被截断"),
    ])
    topics = _published(ghost)
    assert [t.kind for t in topics] == ["started", "ended"]
    assert topics[1].summary == "残余思考被截断"
    # 残余内容也经 _output_thinking flush 到 session (TUI 可见)
    assert any("被截断" in s for s in _thinking_outputs(ghost))


async def test_started_without_end_is_never_left_hanging():
    # 单开无收尾: started 已发则 ended 必达 (finally 补发)
    ghost = mk_ghost()
    await _run(ghost, [_start(0, "开了就没了")])
    topics = _published(ghost)
    assert [t.kind for t in topics] == ["started", "ended"]


async def test_ended_summary_truncated_at_200():
    ghost = mk_ghost()
    long = "字" * 500
    await _run(ghost, [_start(0, long), _end(0, long)])
    topics = _published(ghost)
    assert len(topics[1].summary) == 200
