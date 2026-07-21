"""验证 Atom.articulate 打断补丁(对 .venv 内 ghoshell_moss 的本地补丁)。

背景:连续输入触发 barge-in 打断时,pydantic_ai 的 stream_text 内层生成器
悬在半途,由事件循环 finalizer 单独 aclose,掐断 SSE 引发的 httpx 传输
异常无人可捕获,漏成 "Unhandled exception in event loop"。

补丁(ghoshell_moss/ghosts/atom/_runtime.py::Atom.articulate):
- 用 contextlib.aclosing 把内层生成器的关闭拉进 articulate 自己的帧;
- 清理异常若发生在 GeneratorExit 处理过程中(打断噪音)则吞掉,
  CancelledError 上下文则还原取消语义,真实错误照常上抛。

运行: uv run pytest tests/test_atom_interrupt_patch.py -v
"""
import asyncio
import inspect
from contextlib import aclosing


def test_patch_present_and_importable():
    """补丁在位且模块可导入(无语法错误)。"""
    import ghoshell_moss.ghosts.atom._runtime as m
    src = inspect.getsource(m.Atom.articulate)
    assert "aclosing" in src, "补丁缺失: aclosing"
    assert "GeneratorExit" in src, "补丁缺失: GeneratorExit 分支"


class FakeTransportError(Exception):
    """模拟 httpx 传输异常。"""


async def _inner_stream():
    """模拟 pydantic_ai stream_text: 被关闭时清理抛传输异常。"""
    try:
        for i in range(100):
            yield f"t{i}"
            await asyncio.sleep(0)
    except GeneratorExit:
        # 模拟: 掐断 SSE 时 httpx 抛错(上下文 = GeneratorExit)
        raise FakeTransportError("stream closed mid-read")


async def _plain_fail():
    yield "x"
    raise FakeTransportError("real network error")


async def _articulate_like(fail_mode: str):
    """复刻补丁后的 articulate 结构。"""
    try:
        source = _inner_stream() if fail_mode == "interrupt" else _plain_fail()
        async with aclosing(source) as deltas:
            async for text in deltas:
                yield text
    except Exception as e:
        ctx = e.__context__
        depth = 0
        while ctx is not None and depth < 8:
            if isinstance(ctx, GeneratorExit):
                return  # 吞掉打断噪音
            if isinstance(ctx, asyncio.CancelledError):
                raise ctx from e
            ctx = ctx.__context__
            depth += 1
        raise


def test_interrupt_cleanup_error_suppressed():
    """barge-in 打断: 清理阶段的传输异常应被吞掉。"""

    async def scenario():
        gen = _articulate_like("interrupt")
        got = []
        async for t in gen:
            got.append(t)
            if len(got) == 2:
                break
        await gen.aclose()  # 显式关闭, 模拟打断
        return got

    got = asyncio.run(scenario())
    assert got == ["t0", "t1"], got


def test_real_error_still_propagates():
    """正常迭代中的真实网络错误不应被吞。"""

    async def scenario():
        gen = _articulate_like("real")
        got = []
        try:
            async for t in gen:
                got.append(t)
        except FakeTransportError:
            return "raised"
        return "swallowed"

    assert asyncio.run(scenario()) == "raised", "真实错误不应被吞!"
