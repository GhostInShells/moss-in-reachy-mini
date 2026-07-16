"""Lynn Interrupted Logos Accounting 真链路测试。

所有打断场景用真 CTMLShell + PyChannel + 真 CTML + shell.clear() 构造
(与 ghost_runtime._check_abort_and_clear → stop_interpretation 同路径),
不手工构造 Interpretation 状态。mock 只出现在 lynn 自身的边界
(IoC 容器 / conversation store)。

复现 FEATURE.md 的 motivating scenario:N 个命令,执行一部分后被打断,
ghost 下一轮应能说出哪些命令没执行。
"""

import asyncio

import pytest
from unittest.mock import MagicMock

from ghoshell_container import IoCContainer
from ghoshell_moss.core.blueprint.mindflow import Moment, Reaction
from ghoshell_moss.core.ctml.shell.ctml_shell import new_ctml_shell
from ghoshell_moss.core.py_channel import PyChannel
from pydantic_ai.messages import ModelRequest

from framework.apps.conversation.local_store import _TurnRecord
from MOSS.ghosts.lynn import LynnGhost, LynnMeta

pytestmark = pytest.mark.asyncio


# ── 测试 channel ──────────────────────────────────────


class ChannelHarness:
    """真命令集:t 通道(blocking)a/b/d/e 即时、c 慢(started 置位后阻塞在
    gate);u 通道单独放会抛异常的 f —— blocking 通道里命令报错会自动 cancel
    队列后续命令(实测),f 必须并行跑才能与打断并存。"""

    def __init__(self) -> None:
        self.executed: list[str] = []
        self.started = asyncio.Event()
        self.gate = asyncio.Event()
        self.chan = PyChannel(name="t", description="test channel", blocking=True)
        self.chan_u = PyChannel(name="u", description="failing channel", blocking=True)
        self._register()

    def reset(self) -> None:
        self.started = asyncio.Event()
        self.gate = asyncio.Event()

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

        async def f() -> None:
            raise RuntimeError("boom")

        for fn in (a, b, c, d, e):
            self.chan.build.command()(fn)
        self.chan_u.build.command()(f)


def mk_shell(harness: ChannelHarness):
    shell = new_ctml_shell()
    shell.main_channel.import_channels(harness.chan, harness.chan_u)
    return shell


def mk_ghost(shell) -> LynnGhost:
    meta = LynnMeta(name="test", description="test", soul_path="test.md")
    container = MagicMock(spec=IoCContainer)
    container.get.return_value = shell
    return LynnGhost(meta=meta, agent=MagicMock(), container=container)


async def run_turn(
    shell, harness: ChannelHarness, ctml: str, *,
    interrupt: bool, ghost=None, moment_id=None,
):
    """模拟 ghost_runtime._stream_execute 一个 turn。

    interrupt=True:等 c 开始执行后 shell.clear()(= 上游 abort 路径)。
    ghost 非 None 时在 LLM 流结束点(commit 后)stash —— 与
    save_model_request 的时序一致。
    """
    harness.reset()
    interpreter = await shell.interpreter(kind="append", clear_after_exit=False)
    interpretation = interpreter.interpretation()
    async with interpreter:
        interpreter.feed(ctml)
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


CTML_5 = "<t:a/><t:b/><t:c/><t:d/><t:e/>"


def unexec_section(report: str) -> str:
    """report 中"未被执行"之后、"失败"段之前的文本。"""
    tail = report.split("未被执行")[1]
    return tail.split("执行失败")[0]


# ── 框架侧:Interpretation 记账 ────────────────────────


class TestInterpretationAccounting:
    async def test_interrupt_mid_execution(self):
        """执行 a/b 后 c 执行中打断 → success=2,c/d/e 记为未执行。"""
        harness = ChannelHarness()
        async with mk_shell(harness) as shell:
            interp = await run_turn(shell, harness, CTML_5, interrupt=True)

        assert interp.done is True
        assert interp.interrupted is True
        assert harness.executed == ["a", "b"]
        assert sorted(interp.success_tasks.values()) == ["t:a", "t:b"]
        # 打断类错误码(INTERRUPTED)归 cancelled 桶,不污染 failed 桶
        assert not interp.failed_tasks
        unexecuted = (
            set(interp.cancelled_tasks.values())
            | set(interp.pending_tasks.values())
        )
        assert unexecuted == {"t:c", "t:d", "t:e"}

    async def test_failure_cancels_rest_and_is_not_interrupt(self):
        """CTML 顺序语义:命令真失败 → 后续命令(跨通道也)自动 cancel,
        整轮落定且 interrupted=False —— 失败轮不属于打断记账的范围。"""
        harness = ChannelHarness()
        async with mk_shell(harness) as shell:
            interp = await run_turn(
                shell, harness, "<t:a/><u:f/><t:d/><t:e/>", interrupt=False
            )

        assert interp.done is True
        assert interp.interrupted is False
        assert sorted(interp.success_tasks.values()) == ["t:a"]
        assert sorted(interp.failed_tasks.values()) == ["u:f"]
        assert sorted(interp.cancelled_tasks.values()) == ["t:d", "t:e"]

    async def test_normal_completion_not_interrupted(self):
        """不打断全部执行完 → interrupted=False,success=5。"""
        harness = ChannelHarness()
        async with mk_shell(harness) as shell:
            interp = await run_turn(shell, harness, CTML_5, interrupt=False)

        assert interp.done is True
        assert interp.interrupted is False
        assert sorted(interp.success_tasks.values()) == sorted(
            ["t:a", "t:b", "t:c", "t:d", "t:e"]
        )
        assert not interp.cancelled_tasks
        assert not interp.failed_tasks
        assert not interp.pending_tasks


# ── lynn 侧:stash → 打断 → report ────────────────────


class TestLynnReport:
    async def test_interrupted_turn_report(self):
        """打断后 report 列出 c/d/e 未执行、已执行 2 个;a/b 不在未执行列表。"""
        harness = ChannelHarness()
        async with mk_shell(harness) as shell:
            ghost = mk_ghost(shell)
            await run_turn(
                shell, harness, CTML_5, interrupt=True, ghost=ghost, moment_id="m1"
            )
            report = ghost._gen_report("m1")

        assert report is not None
        assert "<shell_report>" in report
        for name in ("t:c", "t:d", "t:e"):
            assert name in unexec_section(report)
        assert "已执行 2 个" in report
        assert "t:a" not in unexec_section(report)
        assert "t:b" not in unexec_section(report)

    async def test_failed_turn_no_report(self):
        """失败轮(非打断):interrupted=False → 零注入。
        失败反馈走框架 Reaction.messages 通道,不归 shell_report 管。"""
        harness = ChannelHarness()
        async with mk_shell(harness) as shell:
            ghost = mk_ghost(shell)
            await run_turn(
                shell, harness, "<t:a/><u:f/><t:d/>",
                interrupt=False, ghost=ghost, moment_id="m1",
            )
            assert ghost._gen_report("m1") is None

    async def test_interrupt_before_any_success(self):
        """首个命令执行中即打断 → 已执行 0 个,全部在未执行名单。"""
        harness = ChannelHarness()
        async with mk_shell(harness) as shell:
            ghost = mk_ghost(shell)
            await run_turn(
                shell, harness, "<t:c/><t:a/><t:b/>",
                interrupt=True, ghost=ghost, moment_id="m1",
            )
            report = ghost._gen_report("m1")

        assert report is not None
        assert "已执行 0 个" in report
        for name in ("t:c", "t:a", "t:b"):
            assert name in unexec_section(report)

    async def test_normal_turn_no_report(self):
        """正常轮:stash 命中但 interrupted=False → 零注入。"""
        harness = ChannelHarness()
        async with mk_shell(harness) as shell:
            ghost = mk_ghost(shell)
            await run_turn(
                shell, harness, CTML_5, interrupt=False, ghost=ghost, moment_id="m1"
            )
            assert ghost._gen_report("m1") is None

    async def test_report_consumed_once(self):
        """终态化后 report 一次性消费:第二次读返回 None。"""
        harness = ChannelHarness()
        async with mk_shell(harness) as shell:
            ghost = mk_ghost(shell)
            await run_turn(
                shell, harness, CTML_5, interrupt=True, ghost=ghost, moment_id="m1"
            )
            assert ghost._gen_report("m1") is not None
            assert ghost._gen_report("m1") is None

    async def test_premature_read_keeps_stash(self):
        """turn 未终态化时读 → None 且 stash 保留;打断终态化后仍能产出 report。"""
        harness = ChannelHarness()
        async with mk_shell(harness) as shell:
            ghost = mk_ghost(shell)
            harness.reset()
            interpreter = await shell.interpreter(kind="append", clear_after_exit=False)
            async with interpreter:
                interpreter.feed(CTML_5)
                interpreter.commit()
                await interpreter.wait_compiled()
                ghost._stash_interpretation("m1")
                await asyncio.wait_for(harness.started.wait(), timeout=5)

                # c 执行中,interp 未终态化:读不产报告,也不销毁 stash
                assert ghost._gen_report("m1") is None
                assert "m1" in ghost._interp_stash

                await asyncio.wait_for(shell.clear(), timeout=5)
            harness.gate.set()

            report = ghost._gen_report("m1")
            assert report is not None
            assert "t:d" in report

    async def test_no_stash_no_report(self):
        """LLM 流被取消(没 stash)/ 跨进程重启 → 零注入。"""
        harness = ChannelHarness()
        async with mk_shell(harness) as shell:
            ghost = mk_ghost(shell)
            assert ghost._gen_report(None) is None
            assert ghost._gen_report("never_stashed") is None

    async def test_stash_uses_live_interpreting(self):
        """stash 的引用即 shell.interpreting() 的 Interpretation,打断后原位终态化。"""
        harness = ChannelHarness()
        async with mk_shell(harness) as shell:
            ghost = mk_ghost(shell)
            interp = await run_turn(
                shell, harness, CTML_5, interrupt=True, ghost=ghost, moment_id="m1"
            )
            assert ghost._interp_stash["m1"] is interp


# ── model_history 注入(真 Interpretation + 真 record)──


class TestModelHistoryInjection:
    def hook_convo(self, ghost: LynnGhost, turns: list[_TurnRecord]) -> None:
        convo = MagicMock()
        convo.config.max_turns = 100
        convo.turns = turns
        ghost._get_conversation = lambda: convo

    async def test_report_injected_before_next_user_input(self):
        """打断轮之后的 user_input 请求最前面注入 shell_report。"""
        harness = ChannelHarness()
        async with mk_shell(harness) as shell:
            ghost = mk_ghost(shell)
            await run_turn(
                shell, harness, CTML_5, interrupt=True, ghost=ghost, moment_id="m1"
            )
            self.hook_convo(ghost, [
                _TurnRecord(
                    moment_json=Moment(id="m1").model_dump_json(), logos=CTML_5
                ),
                _TurnRecord(user_input="继续"),
            ])
            history = ghost.model_history()

        # [0] ModelRequest(m1), [1] ModelResponse(logos), [2] ModelRequest(继续)
        req = history[2]
        assert isinstance(req, ModelRequest)
        assert len(req.parts) == 2
        assert "<shell_report>" in req.parts[0].content
        assert "t:d" in req.parts[0].content
        assert req.parts[1].content == "继续"

    async def test_normal_turn_history_unchanged(self):
        """正常轮:历史与不注入时逐字节一致(回归面为零)。"""
        harness = ChannelHarness()
        async with mk_shell(harness) as shell:
            ghost = mk_ghost(shell)
            await run_turn(
                shell, harness, CTML_5, interrupt=False, ghost=ghost, moment_id="m1"
            )
            self.hook_convo(ghost, [
                _TurnRecord(
                    moment_json=Moment(id="m1").model_dump_json(), logos=CTML_5
                ),
                _TurnRecord(user_input="继续"),
            ])
            history = ghost.model_history()

        req = history[2]
        assert isinstance(req, ModelRequest)
        assert len(req.parts) == 1
        assert req.parts[0].content == "继续"

    # ── 持久层:previous.messages 注记跨重建/跨进程存活 ──

    def turns_with_persisted_reaction(self, interp) -> list[_TurnRecord]:
        """真实存储形态:turn N+1 的 moment_json.previous 携带框架落盘的
        interpretation.as_messages()(计数 + Stop Reason: interrupted)。"""
        reaction = Reaction(moment_id="m1", messages=interp.as_messages())
        return [
            _TurnRecord(
                moment_json=Moment(id="m1").model_dump_json(), logos=CTML_5
            ),
            _TurnRecord(
                user_input="继续",
                moment_json=Moment(id="m2", previous=reaction).model_dump_json(),
            ),
        ]

    async def test_persisted_annotation_survives_rebuilds(self):
        """首次重建:精确 report + 持久注记;stash 消费后再重建:持久注记仍在
        (turn N+2 起不复发幻觉)。"""
        harness = ChannelHarness()
        async with mk_shell(harness) as shell:
            ghost = mk_ghost(shell)
            interp = await run_turn(
                shell, harness, CTML_5, interrupt=True, ghost=ghost, moment_id="m1"
            )
            self.hook_convo(ghost, self.turns_with_persisted_reaction(interp))

            first = ghost.model_history()[2]
            assert "<shell_report>" in first.parts[0].content
            assert "<shell" in first.parts[1].content
            assert "Stop Reason: interrupted" in first.parts[1].content
            assert first.parts[-1].content == "继续"

            # stash 已被上一次重建 pop —— 持久注记独立存活
            second = ghost.model_history()[2]
            texts = [p.content for p in second.parts]
            assert not any("<shell_report>" in t for t in texts)
            assert any("Stop Reason: interrupted" in t for t in texts)
            assert texts[-1] == "继续"

    async def test_restart_without_stash_still_annotated(self):
        """跨进程重启(stash 全空):持久注记照常注入。"""
        harness = ChannelHarness()
        async with mk_shell(harness) as shell:
            ghost = mk_ghost(shell)
            interp = await run_turn(
                shell, harness, CTML_5, interrupt=True, ghost=ghost, moment_id="m1"
            )
            fresh_ghost = mk_ghost(shell)  # 无 stash = 重启后的进程
            self.hook_convo(fresh_ghost, self.turns_with_persisted_reaction(interp))
            req = fresh_ghost.model_history()[2]

        texts = [p.content for p in req.parts]
        assert not any("<shell_report>" in t for t in texts)
        assert any("Stop Reason: interrupted" in t for t in texts)
        assert any("cancelled: 3" in t for t in texts)
        assert texts[-1] == "继续"

    async def test_stop_reason_rendered(self):
        """previous.stop_reason 非空时透出(此前 user_input 短路丢弃它)。"""
        harness = ChannelHarness()
        async with mk_shell(harness) as shell:
            ghost = mk_ghost(shell)
            reaction = Reaction(moment_id="m1", stop_reason="user aborted")
            self.hook_convo(ghost, [
                _TurnRecord(
                    moment_json=Moment(id="m1").model_dump_json(), logos=CTML_5
                ),
                _TurnRecord(
                    user_input="继续",
                    moment_json=Moment(id="m2", previous=reaction).model_dump_json(),
                ),
            ])
            req = ghost.model_history()[2]

        texts = [p.content for p in req.parts]
        assert any("<stop_reason" in t and "user aborted" in t for t in texts)
        assert texts[-1] == "继续"

    async def test_normal_turn_status_also_persisted(self):
        """框架每轮(含正常轮)都把 as_messages 送进 Reaction.messages
        (ghost_runtime L399)——正常轮历史照渲染 done 计数,与 live 轮
        模型实际看到的请求一致(此前 user_input 短路丢弃)。"""
        harness = ChannelHarness()
        async with mk_shell(harness) as shell:
            ghost = mk_ghost(shell)
            interp = await run_turn(
                shell, harness, CTML_5, interrupt=False, ghost=ghost, moment_id="m1"
            )
            self.hook_convo(ghost, self.turns_with_persisted_reaction(interp))
            req = ghost.model_history()[2]

        texts = [p.content for p in req.parts]
        assert not any("<shell_report>" in t for t in texts)
        assert any("done: 5" in t for t in texts)
        assert not any("Stop Reason" in t for t in texts)
        assert texts[-1] == "继续"
