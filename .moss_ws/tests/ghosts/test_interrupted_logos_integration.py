"""Lynn Interrupted Logos Accounting 真链路集成测试。

不 mock Interpretation —— 构造真 CTMLShell + PyChannel,feed 真 CTML,
用 shell.clear() 打断(与 ghost_runtime._check_abort_and_clear 同路径),
验证:

1. 框架侧:Interpretation 记账正确(success / 未执行 / interrupted / done)
2. lynn 侧:_stash_interpretation(真 shell.interpreting())→ 打断 →
   _gen_report 产出正确的 <shell_report>

复现 FEATURE.md 的 motivating scenario:5 个命令,执行 2 个后第 3 个
执行中被打断,ghost 下一轮应能说出 c/d/e 没执行。
"""

import asyncio

import pytest
from unittest.mock import MagicMock

from ghoshell_container import IoCContainer
from ghoshell_moss.core.ctml.shell.ctml_shell import new_ctml_shell
from ghoshell_moss.core.py_channel import PyChannel

from MOSS.ghosts.lynn import LynnGhost, LynnMeta

pytestmark = pytest.mark.asyncio


# ── 测试 channel ──────────────────────────────────────


class ChannelHarness:
    """5 个命令 a/b/c/d/e;c 是慢命令,started 置位后阻塞在 gate 上。"""

    def __init__(self) -> None:
        self.executed: list[str] = []
        self.started = asyncio.Event()
        self.gate = asyncio.Event()
        self.chan = PyChannel(name="t", description="test channel", blocking=True)
        self._register()

    def _register(self) -> None:
        harness = self

        async def a() -> None:
            harness.executed.append("a")

        async def b() -> None:
            harness.executed.append("b")

        async def c() -> None:
            harness.started.set()
            await harness.gate.wait()
            harness.executed.append("c")

        async def d() -> None:
            harness.executed.append("d")

        async def e() -> None:
            harness.executed.append("e")

        for fn in (a, b, c, d, e):
            self.chan.build.command()(fn)


CTML_5_CMDS = "<t:a/><t:b/><t:c/><t:d/><t:e/>"


def mk_ghost(shell) -> LynnGhost:
    meta = LynnMeta(name="test", description="test", soul_path="test.md")
    container = MagicMock(spec=IoCContainer)
    container.get.return_value = shell
    return LynnGhost(meta=meta, agent=MagicMock(), container=container)


async def run_turn(shell, harness: ChannelHarness, *, interrupt: bool, ghost=None, moment_id=None):
    """模拟 ghost_runtime._stream_execute 一个 turn。

    interrupt=True:等 c 开始执行后 shell.clear()(= 上游 abort 路径)。
    ghost 非 None 时在 LLM 流结束点(commit 后)stash —— 与
    save_model_request 的时序一致。
    """
    interpreter = await shell.interpreter(kind="append", clear_after_exit=False)
    interpretation = interpreter.interpretation()
    async with interpreter:
        interpreter.feed(CTML_5_CMDS)
        interpreter.commit()
        await interpreter.wait_compiled()

        # LLM 流结束点:lynn.save_model_request 在此 stash
        if ghost is not None:
            ghost._stash_interpretation(moment_id)

        if interrupt:
            await asyncio.wait_for(harness.started.wait(), timeout=5)
            await asyncio.wait_for(shell.clear(), timeout=5)
        else:
            harness.gate.set()  # c 不阻塞,全部跑完
            await asyncio.wait_for(interpreter.wait_stopped(), timeout=5)
    harness.gate.set()  # 清理:释放可能残留的 c
    return interpretation


# ── 框架侧:Interpretation 记账 ────────────────────────


class TestInterpretationAccounting:
    async def test_interrupt_mid_execution(self):
        """执行 a/b 后 c 执行中打断 → success=2,c/d/e 记为未执行。"""
        harness = ChannelHarness()
        shell = new_ctml_shell()
        shell.main_channel.import_channels(harness.chan)
        async with shell:
            interp = await run_turn(shell, harness, interrupt=True)

        assert interp.done is True
        assert interp.interrupted is True
        assert harness.executed == ["a", "b"]
        assert sorted(interp.success_tasks.values()) == ["t:a", "t:b"]
        unexecuted = (
            set(interp.cancelled_tasks.values())
            | set(interp.failed_tasks.values())
            | set(interp.pending_tasks.values())
        )
        assert unexecuted == {"t:c", "t:d", "t:e"}

    async def test_normal_completion_not_interrupted(self):
        """不打断全部执行完 → interrupted=False,success=5。"""
        harness = ChannelHarness()
        shell = new_ctml_shell()
        shell.main_channel.import_channels(harness.chan)
        async with shell:
            interp = await run_turn(shell, harness, interrupt=False)

        assert interp.done is True
        assert interp.interrupted is False
        assert sorted(interp.success_tasks.values()) == sorted(
            ["t:a", "t:b", "t:c", "t:d", "t:e"]
        )
        assert not interp.cancelled_tasks
        assert not interp.failed_tasks
        assert not interp.pending_tasks


# ── lynn 侧:stash → 打断 → report 全链 ────────────────


class TestLynnFullChain:
    async def test_interrupted_turn_report(self):
        """真 shell 打断后,_gen_report 列出 c/d/e 未执行、a/b 已执行计数。"""
        harness = ChannelHarness()
        shell = new_ctml_shell()
        shell.main_channel.import_channels(harness.chan)
        async with shell:
            ghost = mk_ghost(shell)
            await run_turn(
                shell, harness, interrupt=True, ghost=ghost, moment_id="mom_1"
            )
            report = ghost._gen_report("mom_1")

        assert report is not None
        assert "<shell_report>" in report
        for name in ("t:c", "t:d", "t:e"):
            assert name in report
        assert "已执行 2 个" in report
        # 已执行的命令不出现在"未被执行"列表里
        unexec_section = report.split("未被执行")[1]
        assert "t:a" not in unexec_section
        assert "t:b" not in unexec_section

    async def test_normal_turn_no_report(self):
        """正常轮:stash 命中但 interrupted=False → 零注入。"""
        harness = ChannelHarness()
        shell = new_ctml_shell()
        shell.main_channel.import_channels(harness.chan)
        async with shell:
            ghost = mk_ghost(shell)
            await run_turn(
                shell, harness, interrupt=False, ghost=ghost, moment_id="mom_1"
            )
            assert ghost._gen_report("mom_1") is None

    async def test_stash_uses_live_interpreting(self):
        """stash 的引用即 shell.interpreting() 的 Interpretation,打断后原位终态化。"""
        harness = ChannelHarness()
        shell = new_ctml_shell()
        shell.main_channel.import_channels(harness.chan)
        async with shell:
            ghost = mk_ghost(shell)
            interp = await run_turn(
                shell, harness, interrupt=True, ghost=ghost, moment_id="mom_1"
            )
            assert ghost._interp_stash["mom_1"] is interp
