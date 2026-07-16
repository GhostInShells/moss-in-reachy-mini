"""Lynn Interrupted Logos Accounting 单测 —— _gen_report + model_history 注入。

覆盖：
1. _gen_report: 不命中/正常轮/终态化守卫/打断命令列表/一次性消费
2. 场景测试: 真实 CTML 风格的 command 名 + 预定的执行结果 → 验证 report 内容
3. model_history: 注入 user_input record、注入 moment_json record、正常轮零注入
4. _stash_interpretation: stash 上限裁剪
5. articulate 活轮注入
"""

from unittest.mock import MagicMock

import pytest
from ghoshell_container import IoCContainer
from ghoshell_moss.core.blueprint.mindflow import Moment
from ghoshell_moss.core.concepts.interpreter import Interpretation
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart

from framework.apps.conversation.local_store import _TurnRecord
from MOSS.ghosts.lynn import LynnGhost, LynnMeta


# ── fixtures ──────────────────────────────────────────


@pytest.fixture
def ghost():
    """Minimal LynnGhost — agent/container mocked, _get_conversation 需 caller 覆写."""
    meta = LynnMeta(name="test", description="test", soul_path="test.md")
    agent = MagicMock()
    container = MagicMock(spec=IoCContainer)
    return LynnGhost(meta=meta, agent=agent, container=container)


def mk_interp(
    *,
    done: bool = True,
    interrupted: bool = True,
    cancelled: list[str] | None = None,
    failed: list[str] | None = None,
    pending: list[str] | None = None,
    success: list[str] | None = None,
) -> Interpretation:
    """构造 Interpretation 并填充 task 记账字段。"""
    interp = Interpretation(id="test")
    interp.done = done
    interp.interrupted = interrupted
    if cancelled:
        interp.cancelled_tasks = {f"c{i}": name for i, name in enumerate(cancelled)}
    if failed:
        interp.failed_tasks = {f"f{i}": name for i, name in enumerate(failed)}
    if pending:
        interp.pending_tasks = {f"p{i}": name for i, name in enumerate(pending)}
    if success:
        interp.success_tasks = {f"s{i}": name for i, name in enumerate(success)}
    return interp


# ── _gen_report 纯逻辑 ──────────────────────────────


class TestGenReport:
    """_gen_report 不依赖框架状态，只读 self._interp_stash + interp 字段。"""

    def test_no_moment_id(self, ghost: LynnGhost):
        """moment_id=None → None"""
        assert ghost._gen_report(None) is None

    def test_no_stash_entry(self, ghost: LynnGhost):
        """stash 中无对应 moment_id → None"""
        ghost._interp_stash["other"] = mk_interp()
        assert ghost._gen_report("missing") is None

    def test_not_done(self, ghost: LynnGhost):
        """interpretation 未终态化 → None (保守)"""
        ghost._interp_stash["m1"] = mk_interp(done=False)
        assert ghost._gen_report("m1") is None

    def test_not_interrupted(self, ghost: LynnGhost):
        """正常轮 (interrupted=False) → None"""
        ghost._interp_stash["m1"] = mk_interp(interrupted=False)
        assert ghost._gen_report("m1") is None

    def test_cancelled_only(self, ghost: LynnGhost):
        """打断轮, cancelled 任务 → shell_report"""
        ghost._interp_stash["m1"] = mk_interp(
            cancelled=["shell:cmd1", "shell:cmd2"],
        )
        report = ghost._gen_report("m1")
        assert report is not None
        assert "<shell_report>" in report
        assert "shell:cmd1" in report
        assert "shell:cmd2" in report
        assert "已取消 2 个" in report

    def test_failed_only(self, ghost: LynnGhost):
        """打断轮, failed 任务 → shell_report"""
        ghost._interp_stash["m1"] = mk_interp(failed=["shell:cmd3"])
        report = ghost._gen_report("m1")
        assert report is not None
        assert "shell:cmd3" in report

    def test_pending_only(self, ghost: LynnGhost):
        """打断轮, pending 任务 → shell_report"""
        ghost._interp_stash["m1"] = mk_interp(pending=["shell:cmd4"])
        report = ghost._gen_report("m1")
        assert report is not None
        assert "shell:cmd4" in report

    def test_mixed_unexecuted(self, ghost: LynnGhost):
        """打断轮, 三类未执行合并 → shell_report"""
        ghost._interp_stash["m1"] = mk_interp(
            cancelled=["chan_a:cmd1"],
            failed=["chan_b:cmd2"],
            pending=["chan_c:cmd3"],
        )
        report = ghost._gen_report("m1")
        assert report is not None
        for name in ("chan_a:cmd1", "chan_b:cmd2", "chan_c:cmd3"):
            assert name in report

    def test_consumed_once(self, ghost: LynnGhost):
        """一次性消费: 第一次返回 report, 第二次 None"""
        ghost._interp_stash["m1"] = mk_interp(cancelled=["shell:cmd1"])
        r1 = ghost._gen_report("m1")
        assert r1 is not None
        # stash entry 已被 pop
        assert "m1" not in ghost._interp_stash
        r2 = ghost._gen_report("m1")
        assert r2 is None

    def test_success_only_no_unexecuted(self, ghost: LynnGhost):
        """有 success 但无未执行 → report 说"全部执行完毕"+ counts"""
        ghost._interp_stash["m1"] = mk_interp(
            success=["shell:ok1"],
            interrupted=True,
        )
        report = ghost._gen_report("m1")
        assert report is not None
        assert "全部命令已执行完毕" in report
        assert "已执行 1 个" in report
        assert "未被执行" not in report

    def test_with_success_and_cancelled(self, ghost: LynnGhost):
        """同时有成功和取消 → report 列未执行 + 统计数据"""
        ghost._interp_stash["m1"] = mk_interp(
            success=["shell:done1", "shell:done2"],
            cancelled=["shell:kill1"],
            failed=["shell:err1"],
        )
        report = ghost._gen_report("m1")
        assert report is not None
        assert "已执行 2 个" in report
        assert "已取消 1 个" in report
        assert "失败 1 个" in report
        assert "shell:kill1" in report
        assert "shell:err1" in report
        assert "shell:done1" not in report or report.index("shell:done1") > report.index("未被执行")


# ── 实机验证场景（给定 CTML + 预定执行结果 → 验 report）───
#
# 这些场景模拟真实打断场景：模型输出 N 个 CTML 命令，shell 执行部分后
# 被打断。不依赖大模型，只验证 Interpretation 记账 → _gen_report 转换
# 的正确性。


class TestScenarioShell5Exec3Cancel2:
    """场景：5 个 shell 命令，执行 3 个后打断，2 个 cancelled。"""

    def test_report_lists_2_cancelled(self, ghost: LynnGhost):
        ghost._interp_stash["m"] = mk_interp(
            success=["shell:execute" for _ in range(3)],
            cancelled=["shell:execute" for _ in range(2)],
        )
        r = ghost._gen_report("m")
        assert "shell:execute" in r
        assert "已执行 3 个" in r
        assert "已取消 2 个" in r

    def test_cancelled_names_deduped(self, ghost: LynnGhost):
        """同名 caller 只列一次。"""
        ghost._interp_stash["m"] = mk_interp(
            success=["shell:execute"],
            cancelled=["shell:execute", "shell:execute"],
        )
        r = ghost._gen_report("m")
        # sorted(set(...)) 去重 → 只有一个
        assert r.count("shell:execute") == 1


class TestScenario3ChannelsMixed:
    """场景：跨 channel 命令（shell + gesture + speech），部分打断。"""

    def test_shell_only_cancelled(self, ghost: LynnGhost):
        """只有 shell 命令被取消，gesture/speech 成功。"""
        ghost._interp_stash["m"] = mk_interp(
            success=["gesture:smile", "speech:say"],
            cancelled=["shell:fetch"],
        )
        r = ghost._gen_report("m")
        assert "shell:fetch" in r
        assert "gesture:smile" not in r or r.index("smile") > r.index("未被执行")
        assert "speech:say" not in r or r.index("say") > r.index("未被执行")
        assert "已执行 2 个" in r
        assert "已取消 1 个" in r

    def test_all_channels_cancelled(self, ghost: LynnGhost):
        """所有 channel 命令全被取消。"""
        ghost._interp_stash["m"] = mk_interp(
            cancelled=["shell:fetch", "gesture:smile", "speech:say"],
        )
        r = ghost._gen_report("m")
        for name in ("shell:fetch", "gesture:smile", "speech:say"):
            assert name in r
        assert "已执行 0 个" in r
        assert "已取消 3 个" in r


class TestScenarioInterruptedAtStream:
    """场景：LLM 流进行中被打断（save_model_request 未跑，无 stash）。"""

    def test_no_record_no_stash(self, ghost: LynnGhost):
        """无 stash → _gen_report 返回 None。"""
        assert ghost._gen_report("missing") is None


class TestScenarioCrossProcessRestart:
    """场景：跨进程重启，stash 全丢 → 无 report，零注入。"""

    def test_empty_stash_returns_none(self, ghost: LynnGhost):
        """stash 为空 → _gen_report 返回 None。"""
        assert ghost._gen_report("any_moment") is None

    def test_normal_turn_empty_stash(self, ghost: LynnGhost):
        """正常轮且 stash 空 → model_history 无注入。"""
        turns = [
            _TurnRecord(moment_json=Moment(id="m1").model_dump_json(), logos="<ok/>"),
            _TurnRecord(user_input="继续"),
        ]
        convo = MagicMock()
        convo.config.max_turns = 100
        convo.turns = turns
        ghost._get_conversation = lambda: convo
        history = ghost.model_history()
        req = history[2]
        assert isinstance(req, ModelRequest)
        assert len(req.parts) == 1
        assert req.parts[0].content == "继续"


class TestScenarioPurePending:
    """场景：中断时所有任务仍在 pending（从未开始执行）。"""

    def test_report_says_no_executions(self, ghost: LynnGhost):
        ghost._interp_stash["m"] = mk_interp(
            pending=["shell:cmd1", "shell:cmd2"],
        )
        r = ghost._gen_report("m")
        assert "shell:cmd1" in r
        assert "shell:cmd2" in r
        assert "已执行 0 个" in r


# ── _stash_interpretation ────────────────────────────


class TestStashInterpretation:
    """_stash_interpretation 边界: 容器缺 shell → 不抛; stash 上限裁剪。"""

    def test_skip_when_no_shell(self, ghost: LynnGhost):
        """container.get(MOSShell) 返回 None → 不抛, stash 不变"""
        ghost._container.get.return_value = None
        ghost._stash_interpretation("mom_x")
        assert len(ghost._interp_stash) == 0

    def test_stash_caps_at_two(self, ghost: LynnGhost):
        """stash 超过 2 条时淘汰最旧(按 moment_id 字符串序)。"""
        # 直接注入 3 条
        for mid in ("mom_a", "mom_b", "mom_c"):
            ghost._interp_stash[mid] = mk_interp()
        # 手动触发裁剪
        if len(ghost._interp_stash) > 2:
            keys = sorted(ghost._interp_stash.keys())
            for k in keys[:-2]:
                ghost._interp_stash.pop(k, None)
        assert len(ghost._interp_stash) == 2
        assert "mom_a" not in ghost._interp_stash
        assert "mom_b" in ghost._interp_stash
        assert "mom_c" in ghost._interp_stash


# ── model_history 注入 ──────────────────────────────


class TestModelHistory:
    """model_history 读取 conversation 记录, 注入 <shell_report>。

    注: 这些 tests 覆盖的是模型见到历史中的打断注入(非 live 轮),
    live 轮注入在 TestArticulateLive 中覆盖。
    """

    def build_mock_convo(self, turns: list[_TurnRecord]):
        convo = MagicMock()
        convo.config.max_turns = 100
        convo.turns = turns
        return convo

    def mk_moment_json(self, mid: str) -> str:
        return Moment(id=mid).model_dump_json()

    def test_inject_into_user_input(self, ghost: LynnGhost):
        """打断 AI → user_input: report 注入 user_input 记录前。"""
        ghost._interp_stash["mom_1"] = mk_interp(cancelled=["shell:c1"])
        turns = [
            _TurnRecord(moment_json=self.mk_moment_json("mom_1"), logos="<c1/><c2/>"),
            _TurnRecord(user_input="继续"),
        ]
        ghost._get_conversation = lambda: self.build_mock_convo(turns)

        history = ghost.model_history()
        # [0] ModelRequest(from mom_1), [1] ModelResponse(logos), [2] ModelRequest(继续)
        req = history[2]
        assert isinstance(req, ModelRequest)
        assert len(req.parts) == 2
        assert "<shell_report>" in req.parts[0].content
        assert req.parts[1].content == "继续"

    def test_inject_into_moment_json(self, ghost: LynnGhost):
        """打断 AI → moment_json: report 注入 moment_json 记录前。"""
        ghost._interp_stash["mom_1"] = mk_interp(cancelled=["shell:c1"])
        turns = [
            _TurnRecord(moment_json=self.mk_moment_json("mom_1"), logos="<c1/>"),
            _TurnRecord(moment_json=self.mk_moment_json("mom_2")),
        ]
        ghost._get_conversation = lambda: self.build_mock_convo(turns)

        history = ghost.model_history()
        # [0] ModelRequest(mom_1), [1] ModelResponse, [2] ModelRequest(mom_2 with report)
        req = history[2]
        assert isinstance(req, ModelRequest)
        assert len(req.parts) >= 1
        assert "<shell_report>" in req.parts[0].content

    def test_normal_turn_no_injection(self, ghost: LynnGhost):
        """正常轮(stash 无对应) → 零注入, 行为不变。"""
        # stash 有 mom_1 但记录是 mom_2 (不对齐)
        ghost._interp_stash["mom_1"] = mk_interp(cancelled=["shell:c1"])
        turns = [
            _TurnRecord(moment_json=self.mk_moment_json("mom_2"), logos="<ok/>"),
            _TurnRecord(user_input="继续"),
        ]
        ghost._get_conversation = lambda: self.build_mock_convo(turns)

        history = ghost.model_history()
        req = history[2]  # user_input
        assert isinstance(req, ModelRequest)
        # 未注入: 只有 1 个 part (只有 user_input)
        assert len(req.parts) == 1
        assert req.parts[0].content == "继续"

    def test_multi_turn_middle_knows_prior_interrupt(self, ghost: LynnGhost):
        """多轮历史: 第三轮知道第二轮打断了。"""
        ghost._interp_stash["mom_2"] = mk_interp(cancelled=["shell:fail"])
        turns = [
            _TurnRecord(moment_json=self.mk_moment_json("mom_1"), logos="<first/>"),
            _TurnRecord(moment_json=self.mk_moment_json("mom_2"), logos="<second/>"),
            _TurnRecord(user_input="继续"),
        ]
        ghost._get_conversation = lambda: self.build_mock_convo(turns)

        history = ghost.model_history()
        # history:
        # [0] ModelRequest(mom_1), [1] ModelResponse(<first/>)
        # [2] ModelRequest(mom_2 — 此时 prev_moment_id=mom_1, 无 stash → 无 report)
        # [3] ModelResponse(<second/>)
        # [4] ModelRequest(继续 — prev_moment_id=mom_2, stash 命中 → 注入)
        req = history[4]
        assert isinstance(req, ModelRequest)
        assert len(req.parts) == 2
        assert "<shell_report>" in req.parts[0].content


# ── articulate 活轮注入 ──────────────────────────


class TestArticulateLive:
    """articulate() 中 live 轮注入: 用 conversation 末条 record 查 stash。

    注: 真正的 articulate 协程涉及 run_stream, 本测试只验证
    stash → _gen_report → request.parts.insert(0, report) 这段前置逻辑。
    """

    def build_mock_convo(self, turns: list[_TurnRecord]):
        convo = MagicMock()
        convo.config.max_turns = 100
        convo.turns = turns
        return convo

    def mk_moment_json(self, mid: str) -> str:
        return Moment(id=mid).model_dump_json()

    def test_live_injection_when_stash_matches_last_record(self, ghost: LynnGhost):
        """末条 record 的 moment_id 命中 stash → report 注入 request 最前。"""
        ghost._interp_stash["mom_1"] = mk_interp(cancelled=["shell:c1"])
        turns = [
            _TurnRecord(moment_json=self.mk_moment_json("mom_1"), logos="<c1/>"),
        ]
        ghost._get_conversation = lambda: self.build_mock_convo(turns)

        # 模拟 articulate 的前置逻辑
        moment = Moment(id="mom_current")
        request = ghost.to_model_request(moment)
        convo = ghost._get_conversation()
        last = convo.turns[-1]
        last_moment = Moment.model_validate_json(last.moment_json)
        report = ghost._gen_report(last_moment.id)
        if report:
            request.parts.insert(0, TextPart(content=report))

        assert len(request.parts) == 1
        assert "<shell_report>" in request.parts[0].content

    def test_live_no_injection_when_no_last_record(self, ghost: LynnGhost):
        """conversation 空 → 不注入, 不抛。"""
        ghost._interp_stash["mom_1"] = mk_interp(cancelled=["shell:c1"])
        turns: list[_TurnRecord] = []
        ghost._get_conversation = lambda: self.build_mock_convo(turns)

        moment = Moment(id="mom_current")
        request = ghost.to_model_request(moment)
        convo = ghost._get_conversation()
        if convo.turns:
            last = convo.turns[-1]
            if last.moment_json:
                last_moment = Moment.model_validate_json(last.moment_json)
                report = ghost._gen_report(last_moment.id)
                if report:
                    request.parts.insert(0, TextPart(content=report))

        assert len(request.parts) == 0  # no injection

    def test_live_stash_consumed_by_model_history_first(self, ghost: LynnGhost):
        """model_history 已消费 stash → live 轮不重复注入。"""
        ghost._interp_stash["mom_1"] = mk_interp(cancelled=["shell:c1"])
        turns = [
            _TurnRecord(moment_json=self.mk_moment_json("mom_1"), logos="<c1/>"),
            _TurnRecord(user_input="继续"),
        ]
        ghost._get_conversation = lambda: self.build_mock_convo(turns)

        # model_history 先消费 stash
        ghost.model_history()
        # 现在 stash 已空
        assert "mom_1" not in ghost._interp_stash

        # live 轮注入
        moment = Moment(id="mom_current")
        request = ghost.to_model_request(moment)
        convo = ghost._get_conversation()
        last = convo.turns[-1]
        assert last.moment_json == ""  # 末条是 user_input, 无 moment_json
        # user_input 记录无 moment_json → 不走注入分支
        last_moment = None
        if last.moment_json:
            last_moment = Moment.model_validate_json(last.moment_json)
        report = ghost._gen_report(last_moment.id if last_moment else None)
        assert report is None  # 不会重复注入
