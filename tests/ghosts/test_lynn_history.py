"""Lynn 历史重建 (memento 通道) 行为测试.

覆盖:
- model_history 经 Moment.to_history_turns 重建: percepts 带 meta 入史 /
  previous_reaction_messages 渲染 / 无 logos 轮 buffer 进下一回合
- 打断轮: 部分 logos 入史 + 下一轮 stop_reason 注记
- 存量兼容: 旧格式 (logos 在 record 层) 读时注入 moment.logos
- max_turns 截断 → <history_truncated> 标记
- tool 伴随表达 drain: 思考期表达拼在 logos 前, 单轮消费
- articulate 真流: 正常完成落盘 / 中途 cancel 打断轮落盘

真链路: 真 LocalConversation (tmp_path 上的 LocalStorage) + 真 Moment/Reaction;
mock 只在模型边界 (pydantic_ai FunctionModel).
"""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / ".moss_ws" / "src"))

from ghoshell_moss.contracts.workspace import LocalStorage
from ghoshell_moss.core.blueprint.memento import Moment, Reaction
from ghoshell_moss.message import Message
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
)
from pydantic_ai.models.function import FunctionModel

from framework.apps.conversation.local_store import (
    ConversationConfig,
    ConversationMeta,
    LocalConversation,
    _TurnRecord,
)
from MOSS.ghosts.lynn import (
    DEFAULT_THINKING_ENV,
    FLASH_MODEL_ENV,
    INTERLEAVED_ENV,
    LynnMeta,
)


class _FakeContainer:
    def get(self, contract):
        return None


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(DEFAULT_THINKING_ENV, raising=False)
    monkeypatch.delenv(INTERLEAVED_ENV, raising=False)
    monkeypatch.delenv(FLASH_MODEL_ENV, raising=False)
    # 本文件测试 legacy ConversationStore 路径 (仍是受支持的回滚后端);
    # memento 主路径的等价行为在 tests/ghosts/test_lynn_memento.py。
    monkeypatch.setenv("LYNN_MEMORY_BACKEND", "legacy")


# ── 构造工具 ─────────────────────────────────────────


def _convo(tmp_path, max_turns: int = 20) -> LocalConversation:
    return LocalConversation(
        meta=ConversationMeta(id="test-convo", namespace="test"),
        turns=[],
        config=ConversationConfig(max_turns=max_turns),
        storage=LocalStorage(tmp_path),
        filename="test-convo.convo.json",
    )


def _ghost(convo, model=None):
    meta = LynnMeta(
        name="lynn-test",
        soul_content="test soul",
        model=model or FunctionModel(stream_function=_never_stream),
    )
    ghost = meta.factory(_FakeContainer())
    ghost._conversation = convo
    return ghost


async def _never_stream(messages, info):
    raise AssertionError("model should not be called in this test")
    yield  # pragma: no cover


def _moment(text: str, *, previous: Reaction | None = None) -> Moment:
    m = Moment(previous=previous)
    m.with_percepts(
        "mic", [Message.new(tag="user", name="王").with_content(text)]
    )
    return m


def _req_text(msg: ModelRequest) -> str:
    return "\n".join(
        p.content for p in msg.parts if isinstance(getattr(p, "content", None), str)
    )


def _resp_text(msg: ModelResponse) -> str:
    return "".join(p.content for p in msg.parts if isinstance(p, TextPart))


# ── model_history: memento 通道重建 ──────────────────


class TestModelHistory:
    def test_rebuild_turns_with_meta_and_reaction(self, tmp_path):
        convo = _convo(tmp_path)
        m1 = _moment("今天天气不错")
        convo.append_with_logos(m1, "是啊, 很晴朗")

        reaction = Reaction(
            moment_id=m1.id,
            messages=[Message.new(tag="interpretation").with_content("已执行 2 个命令")],
        )
        m2 = _moment("我们去公园吧", previous=reaction)
        convo.append_with_logos(m2, "好呀, 走")

        history = _ghost(convo).model_history()

        assert [type(m) for m in history] == [
            ModelRequest, ModelResponse, ModelRequest, ModelResponse,
        ]
        req1 = _req_text(history[0])
        # percepts 带 Message meta (tag/name) 入史, 不是裸台词
        assert "<user" in req1 and "今天天气不错" in req1
        assert 'name="王"' in req1
        assert _resp_text(history[1]) == "是啊, 很晴朗"
        req2 = _req_text(history[2])
        # previous_reaction_messages 被渲染进下一轮 request
        assert "<interpretation" in req2 and "已执行 2 个命令" in req2
        assert "我们去公园吧" in req2
        assert _resp_text(history[3]) == "好呀, 走"

    def test_empty_logos_turn_buffers_into_next(self, tmp_path):
        convo = _convo(tmp_path)
        convo.append_with_logos(_moment("第一句, 无回应"), "")
        convo.append_with_logos(_moment("第二句"), "收到两句")

        history = _ghost(convo).model_history()

        # 无 logos 轮不产生孤立 user 消息, buffer 进下一回合
        assert [type(m) for m in history] == [ModelRequest, ModelResponse]
        req = _req_text(history[0])
        assert "第一句, 无回应" in req and "第二句" in req
        assert _resp_text(history[1]) == "收到两句"

    def test_interrupted_turn_partial_logos_and_stop_reason(self, tmp_path):
        convo = _convo(tmp_path)
        m1 = _moment("讲个故事")
        convo.append_with_logos(m1, "从前有座山")  # 打断轮: 只流出部分文本

        reaction = Reaction(moment_id=m1.id, stop_reason="interrupted")
        m2 = _moment("继续", previous=reaction)
        convo.append_with_logos(m2, "山里有座庙")

        history = _ghost(convo).model_history()

        assert _resp_text(history[1]) == "从前有座山"
        req2 = _req_text(history[2])
        # stop_reason 经 previous_reaction_messages 注记进下一轮
        assert "<stop_reason" in req2 and "interrupted" in req2

    def test_legacy_record_logos_injected(self, tmp_path):
        convo = _convo(tmp_path)
        m = _moment("旧数据提问")
        # 旧格式: logos 只在 record 层, moment 内为空
        convo.turns.append(_TurnRecord(
            user_input="旧数据提问",
            moment_json=m.to_json(exclude_perspectives=True),
            logos="旧回答",
        ))

        moments = convo.moments()
        assert moments[0].logos == "旧回答"

        history = _ghost(convo).model_history()
        assert [type(m) for m in history] == [ModelRequest, ModelResponse]
        assert _resp_text(history[1]) == "旧回答"

    def test_max_turns_truncation_marker(self, tmp_path):
        convo = _convo(tmp_path, max_turns=2)
        for i in range(4):
            convo.append_with_logos(_moment(f"输入{i}"), f"回应{i}")

        history = _ghost(convo).model_history()

        assert len(history) == 4  # 2 轮 × (req + resp)
        first = _req_text(history[0])
        assert "<history_truncated>2 earlier turns omitted</history_truncated>" in first
        assert "输入2" in first and "输入0" not in first
        assert _resp_text(history[-1]) == "回应3"


# ── 落盘: tool 表达 + thinking 过滤 ──────────────────


class TestPersistTurn:
    def test_tool_expressions_prefix_logos_in_order(self, tmp_path):
        convo = _convo(tmp_path)
        ghost = _ghost(convo)
        log = ghost._lynn_meta.tool_expression_log
        log.add("<face:smile />")
        log.add("<voice:say>嗯哼</voice:say>")

        ghost._persist_turn(_moment("提问"), "正文回答")

        assert convo.turns[-1].logos == (
            "<face:smile />\n<voice:say>嗯哼</voice:say>\n正文回答"
        )
        # drain 是单轮消费: 下一轮不残留
        ghost._persist_turn(_moment("再问"), "又一轮")
        assert convo.turns[-1].logos == "又一轮"

    def test_save_model_request_filters_thinking_parts(self, tmp_path):
        convo = _convo(tmp_path)
        ghost = _ghost(convo)
        response = ModelResponse(parts=[
            ThinkingPart(content="内心戏不入史"),
            TextPart(content="正文"),
        ])

        ghost.save_model_request(_moment("提问"), response)

        assert convo.turns[-1].logos == "正文"
        # 落盘的 moment 本体含 logos, 可直接喂 to_history_turns
        assert convo.moments()[-1].logos == "正文"


# ── articulate 真流: 正常完成与打断落盘 ──────────────


def _articulator(moment: Moment):
    return SimpleNamespace(moment=moment, thinking_effort=lambda: "")


class TestArticulatePersistence:
    @pytest.mark.asyncio
    async def test_normal_completion_persists_full_text(self, tmp_path):
        async def stream_fn(messages, info):
            yield "你好"
            yield "世界"

        convo = _convo(tmp_path)
        ghost = _ghost(convo, model=FunctionModel(stream_function=stream_fn))
        moment = _moment("打个招呼")

        got = [t async for t in ghost.articulate(_articulator(moment))]

        assert "".join(got) == "你好世界"
        assert convo.turn_count == 1
        assert convo.turns[0].logos == "你好世界"
        assert convo.moments()[0].id == moment.id

    @pytest.mark.asyncio
    async def test_cancelled_mid_stream_persists_partial(self, tmp_path):
        first_out = asyncio.Event()

        async def stream_fn(messages, info):
            yield "第一段"
            await asyncio.Event().wait()  # 挂住, 等外部打断

        convo = _convo(tmp_path)
        ghost = _ghost(convo, model=FunctionModel(stream_function=stream_fn))
        moment = _moment("讲个长故事")
        got: list[str] = []

        async def consume():
            async for text in ghost.articulate(_articulator(moment)):
                got.append(text)
                first_out.set()

        task = asyncio.create_task(consume())
        await asyncio.wait_for(first_out.wait(), timeout=5.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # 打断轮落盘: 用户输入 + 已流出的部分输出入史
        assert convo.turn_count == 1
        assert convo.turns[0].logos == "第一段"
        stored = convo.moments()[0]
        assert stored.id == moment.id
        assert "讲个长故事" in "".join(stored.percepts_texts())

    @pytest.mark.asyncio
    async def test_cancelled_turn_keeps_tool_expressions(self, tmp_path):
        first_out = asyncio.Event()

        async def stream_fn(messages, info):
            yield "正文片段"
            await asyncio.Event().wait()

        convo = _convo(tmp_path)
        ghost = _ghost(convo, model=FunctionModel(stream_function=stream_fn))
        ghost._lynn_meta.tool_expression_log.add("<face:nod />")
        moment = _moment("做个动作")

        async def consume():
            async for _ in ghost.articulate(_articulator(moment)):
                first_out.set()

        task = asyncio.create_task(consume())
        await asyncio.wait_for(first_out.wait(), timeout=5.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert convo.turns[0].logos == "<face:nod />\n正文片段"
