"""Lynn Interrupted Logos Accounting 真链路测试。

所有打断场景用真 CTMLShell + PyChannel + 真 CTML + shell.clear() 构造
(与 ghost_runtime._check_abort_and_clear → stop_interpretation 同路径),
不手工构造 Interpretation 状态。mock 只出现在 lynn 自身的边界
(IoC 容器 / conversation store)。

复现 FEATURE.md 的 motivating scenario:N 个命令,执行一部分后被打断,
ghost 下一轮应能说出哪些命令没执行。
"""

import asyncio
import contextlib

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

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


# ── 场景测试: 连续两轮对话，打断轮后 shell_report 注入 ──


class TestInterruptedTurnScenario:
    """场景: 用户连续两轮对话，第一轮输出被用户打断，第二轮模型请求应包含
    精确的 shell_report，列出未执行命令。

    此测试面向用户可感知的行为，不测试内部方法。只 mock LLM agent 边界，
    其余全部用真 shell + 真 channel + 真 CTML。
    """

    @staticmethod
    def _mk_articulator(moment_id: str) -> MagicMock:
        """创建 Articulator mock，仅提供 moment 和 thinking_effort。"""
        from ghoshell_moss.core.blueprint.mindflow import Moment as M
        articulator = MagicMock()
        articulator.moment = M(id=moment_id)
        articulator.thinking_effort.return_value = ""
        return articulator

    @staticmethod
    def _mock_run_stream(ghost: LynnGhost, capture: dict):
        """Mock ghost._agent.run_stream，捕获传给模型的 user_prompt parts，
        然后产出一次文本流后正常结束。同时 mock model_history 避免
        memento 后端依赖。"""

        class _FakeStream:
            def __init__(self):
                self.response = MagicMock()

            async def stream_text(self, delta=True, debounce_by=None):
                yield "test"

        @contextlib.asynccontextmanager
        async def _fake_run_stream(*, user_prompt, **kwargs):
            capture["parts"] = list(user_prompt)
            yield _FakeStream()

        ghost._agent.run_stream = _fake_run_stream
        ghost.model_history = MagicMock(return_value=[])
        ghost.save_model_request = MagicMock()  # 避免落盘副作用
        ghost._log_round = MagicMock()

    async def test_shell_report_in_next_turn_after_interrupt(self):
        """Turn 1 输出 5 个 CTML 命令（t:a~t:e），执行到 t:c 时被用户打断。
        Turn 2 开始时，articulate 在模型请求最前面注入 <shell_report>，
        列出未执行的 t:c, t:d, t:e，并注明已执行 2 个。
        """
        harness = ChannelHarness()
        async with mk_shell(harness) as shell:
            ghost = mk_ghost(shell)

            # ── Turn 1: 打断轮 ──
            # 模拟 ghost_runtime._stream_execute:
            #   shell.interpreter(kind='append') → 送入 CTML → 打断 → clear
            interp1 = await shell.interpreter(kind="append", clear_after_exit=False)
            async with interp1:
                interp1.feed(CTML_5)
                interp1.commit()
                await interp1.wait_compiled()

                # 模拟 articulate 开头 stash（lynn.py:388-393）
                ghost._interp_stash["m1"] = interp1.interpretation()

                # 等待 c 开始执行，然后打断
                await asyncio.wait_for(harness.started.wait(), timeout=5)
                await asyncio.wait_for(shell.clear(), timeout=5)

            # async with 退出：interp1.__aexit__ → close(cancel_executing=False)
            # 但 close 检测 _closed=True（已被 clear 设置），no-op。
            harness.gate.set()

            # 模拟 articulate finally: _persist_turn（lynn.py:496）
            ghost._persist_turn(
                MagicMock(id="m1"), "partial output", failed=True
            )

            # ── Turn 2: 下一轮正常执行 ──
            # 创建新 interpreter（模拟 ghost_runtime 下一轮）
            interp2 = await shell.interpreter(kind="append", clear_after_exit=False)

            # Mock agent 并调用 articulate
            capture: dict = {}
            self._mock_run_stream(ghost, capture)

            articulator = self._mk_articulator("m2")
            async with interp2:
                # articulate 会自动在 interp2 上 stash → gen_report → inject
                gen = ghost.articulate(articulator)
                # 消费到第一个 yield（已过 report 注入逻辑）
                first_text = await anext(gen)
                # 关闭 generator，触发 finally → _persist_turn
                with contextlib.suppress(StopAsyncIteration):
                    await gen.aclose()

            # ── 验证：Turn 2 的模型请求包含 shell_report ──
            parts = capture.get("parts", [])
            report_texts = [
                p.content for p in parts
                if hasattr(p, "content") and "<shell_report>" in p.content
            ]
            assert len(report_texts) == 1, (
                f"expected exactly 1 shell_report part, got {len(report_texts)}: {parts}"
            )
            report_content = report_texts[0]
            assert "t:c" in report_content
            assert "t:d" in report_content
            assert "t:e" in report_content
            assert "已执行 2 个" in report_content
            assert "已执行：" in report_content
            assert "t:a" in report_content  # 在已执行列表中
            assert "t:b" in report_content  # 在已执行列表中
            # 确认未执行列表中不包含已成功执行的命令
            section = unexec_section(report_content)
            assert "t:a" not in section
            assert "t:b" not in section

    async def test_normal_turn_no_shell_report(self):
        """正常轮（无打断）：下一轮请求不应包含 shell_report。"""
        harness = ChannelHarness()
        async with mk_shell(harness) as shell:
            ghost = mk_ghost(shell)

            # ── Turn 1: 正常完成 ──
            interp1 = await shell.interpreter(kind="append", clear_after_exit=False)
            async with interp1:
                interp1.feed(CTML_5)
                interp1.commit()
                await interp1.wait_compiled()
                ghost._interp_stash["m1"] = interp1.interpretation()
                harness.gate.set()
                await asyncio.wait_for(interp1.wait_stopped(), timeout=5)

            ghost._persist_turn(MagicMock(id="m1"), "full output")

            # ── Turn 2 ──
            interp2 = await shell.interpreter(kind="append", clear_after_exit=False)

            capture: dict = {}
            self._mock_run_stream(ghost, capture)

            articulator = self._mk_articulator("m2")
            async with interp2:
                gen = ghost.articulate(articulator)
                await anext(gen)
                with contextlib.suppress(StopAsyncIteration):
                    await gen.aclose()

            # 验证: 无 shell_report
            parts = capture.get("parts", [])
            texts = [p.content for p in parts if hasattr(p, "content")]
            assert not any("<shell_report>" in t for t in texts), (
                f"unexpected shell_report in normal turn: {texts}"
            )

    async def test_report_not_repeated(self):
        """shell_report 只注入一次：Turn 3 不应再看到 Turn 1 的报告。"""
        harness = ChannelHarness()
        async with mk_shell(harness) as shell:
            ghost = mk_ghost(shell)

            # Turn 1: 打断
            interp1 = await shell.interpreter(kind="append", clear_after_exit=False)
            async with interp1:
                interp1.feed(CTML_5)
                interp1.commit()
                await interp1.wait_compiled()
                ghost._interp_stash["m1"] = interp1.interpretation()
                await asyncio.wait_for(harness.started.wait(), timeout=5)
                await asyncio.wait_for(shell.clear(), timeout=5)
            harness.gate.set()
            ghost._persist_turn(MagicMock(id="m1"), "partial", failed=True)

            # Turn 2: 下一轮（应注入 shell_report）
            interp2 = await shell.interpreter(kind="append", clear_after_exit=False)
            capture2: dict = {}
            self._mock_run_stream(ghost, capture2)
            art2 = self._mk_articulator("m2")
            async with interp2:
                gen = ghost.articulate(art2)
                await anext(gen)
                with contextlib.suppress(StopAsyncIteration):
                    await gen.aclose()

            # 确认 Turn 2 有 shell_report
            assert any(
                "<shell_report>" in p.content
                for p in capture2.get("parts", [])
                if hasattr(p, "content")
            )

            # Turn 3: 不应再有 shell_report（stash 已被 pop）
            interp3 = await shell.interpreter(kind="append", clear_after_exit=False)
            capture3: dict = {}
            self._mock_run_stream(ghost, capture3)
            art3 = self._mk_articulator("m3")
            async with interp3:
                gen = ghost.articulate(art3)
                await anext(gen)
                with contextlib.suppress(StopAsyncIteration):
                    await gen.aclose()

            texts3 = [
                p.content for p in capture3.get("parts", [])
                if hasattr(p, "content")
            ]
            assert not any("<shell_report>" in t for t in texts3), (
                f"shell_report leaked into Turn 3: {texts3}"
            )
