"""Lynn thinking / interleaved thinking 行为测试.

覆盖:
- 两个环境变量开关矩阵 (settings / betas / tools 的组合)
- thinking_effort → per-call settings 映射
- moss_execute_ctml 的 dry_run 门 (拒绝 Observe 类命令 / 放行表达类 / 混合整体拒绝)

纯离线: 真实 ctml shell + 窄依赖 fake (MOSShell / Matrix), 不联网.
"""

import asyncio
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / ".moss_ws" / "src"))

from ghoshell_moss.core import Observe, new_channel
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.concepts.shell import MOSShell
from ghoshell_moss.core.ctml import new_ctml_shell
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.anthropic import AnthropicProvider

from framework.apps.memory.lynn_memory import LynnMemory

from MOSS.ghosts.lynn import (
    DEFAULT_THINKING_ENV,
    FLASH_MODEL_ENV,
    INTERLEAVED_ENV,
    LynnGhost,
    LynnMeta,
)


class _FakeContainer:
    """窄容器: 只提供本文件测试用到的契约 (LynnMemory)。"""

    def __init__(self, memory: LynnMemory | None = None):
        self._memory = memory

    def get(self, contract):
        if contract is LynnMemory:
            return self._memory
        return None

    def force_fetch(self, contract):
        value = self.get(contract)
        if value is None:
            raise RuntimeError(f"contract not bound: {contract}")
        return value


class _FakeSession:
    def __init__(self):
        self.outputs: list[tuple] = []

    def output(self, *args, **kwargs):
        self.outputs.append((args, kwargs))


class _FakeMatrix:
    def __init__(self):
        self.session = _FakeSession()


class _FakeCtx:
    """只提供 tool 用到的 ctx.deps.get() — 窄依赖: MOSShell + Matrix."""

    def __init__(self, shell, matrix=None):
        self._map = {MOSShell: shell, Matrix: matrix}

    @property
    def deps(self):
        return self

    def get(self, contract):
        return self._map.get(contract)


def _meta() -> LynnMeta:
    return LynnMeta(
        name="lynn-test",
        soul_content="test soul",
        provider=AnthropicProvider(api_key="test-key"),
    )


# ── env 开关矩阵 ─────────────────────────────────────


class TestEnvSwitches:
    @pytest.fixture(autouse=True)
    def _model_env(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
        monkeypatch.delenv(DEFAULT_THINKING_ENV, raising=False)
        monkeypatch.delenv(INTERLEAVED_ENV, raising=False)

    def _build(self):
        agent = _meta().build_agent(_FakeContainer())
        model = agent.model
        assert isinstance(model, AnthropicModel)
        return agent, model.settings

    def test_default_unset_is_off(self):
        agent, settings = self._build()
        assert settings["anthropic_thinking"]["type"] == "disabled"
        assert "anthropic_betas" not in settings
        assert agent._function_toolset.tools == {}

    def test_off_explicit(self, monkeypatch):
        monkeypatch.setenv(DEFAULT_THINKING_ENV, "OFF")
        agent, settings = self._build()
        assert settings["anthropic_thinking"]["type"] == "disabled"

    @pytest.mark.parametrize("level", ["low", "medium", "high", "max"])
    def test_default_projects_to_level(self, monkeypatch, level):
        monkeypatch.setenv(DEFAULT_THINKING_ENV, level)
        agent, settings = self._build()
        assert settings["anthropic_thinking"]["type"] == "adaptive"
        assert settings["anthropic_effort"] == level
        assert settings["max_tokens"] == 32000
        assert "anthropic_betas" not in settings
        assert agent._function_toolset.tools == {}

    def test_invalid_value_treated_as_off(self, monkeypatch):
        monkeypatch.setenv(DEFAULT_THINKING_ENV, "banana")
        agent, settings = self._build()
        assert settings["anthropic_thinking"]["type"] == "disabled"
        assert _meta().default_thinking == "off"

    def test_flash_is_not_a_valid_default(self, monkeypatch):
        # flash 是供给侧路由的需求语义, 作为 '' 的默认投影与 off 重复.
        monkeypatch.setenv(DEFAULT_THINKING_ENV, "flash")
        agent, settings = self._build()
        assert settings["anthropic_thinking"]["type"] == "disabled"

    def test_interleaved_with_default_on(self, monkeypatch):
        monkeypatch.setenv(DEFAULT_THINKING_ENV, "medium")
        monkeypatch.setenv(INTERLEAVED_ENV, "yes")
        agent, settings = self._build()
        assert settings["anthropic_thinking"]["type"] == "adaptive"
        assert "interleaved-thinking-2025-05-14" in settings["anthropic_betas"]
        assert "moss_execute_ctml" in agent._function_toolset.tools

    def test_interleaved_without_default_is_ignored(self, monkeypatch):
        monkeypatch.setenv(INTERLEAVED_ENV, "1")
        agent, settings = self._build()
        assert settings["anthropic_thinking"]["type"] == "disabled"
        assert "anthropic_betas" not in settings
        assert agent._function_toolset.tools == {}

    def test_interleaved_falsy_values(self, monkeypatch):
        monkeypatch.setenv(DEFAULT_THINKING_ENV, "medium")
        monkeypatch.setenv(INTERLEAVED_ENV, "off")
        assert _meta().interleaved_enabled is False


# ── flash 模型路由 ───────────────────────────────────


class TestFlashModelRouting:
    """flash 档的供给侧路由: LYNN_FLASH_MODEL 配置快模型, 未配置退化为主模型关 thinking."""

    def test_unset_returns_none(self, monkeypatch):
        monkeypatch.delenv(FLASH_MODEL_ENV, raising=False)
        assert _meta().build_flash_model() is None

    def test_blank_returns_none(self, monkeypatch):
        monkeypatch.setenv(FLASH_MODEL_ENV, "   ")
        assert _meta().build_flash_model() is None

    def test_configured_builds_thinking_disabled_model(self, monkeypatch):
        monkeypatch.setenv(FLASH_MODEL_ENV, "deepseek-v4-flash")
        model = _meta().build_flash_model()
        assert isinstance(model, AnthropicModel)
        assert model.model_name == "deepseek-v4-flash"
        assert model.settings["anthropic_thinking"]["type"] == "disabled"


# ── inspect 观测面 ───────────────────────────────────


class TestOnArticulateExit:
    """on_articulate_exit 的 inspect 观测面 — Memento 是唯一记忆后端。"""

    def test_inspect_shows_memento_state(self, tmp_path, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
        monkeypatch.delenv(FLASH_MODEL_ENV, raising=False)
        monkeypatch.setenv("LYNN_MEMORY_REFLECTION", "0")  # 断言确定性
        memory = LynnMemory(tmp_path / "memento-v2", "lynn.anon.test")
        ghost = _meta().factory(_FakeContainer(memory))
        ghost.on_articulate_exit(None, "", None)
        state = ghost.inspect_context()
        assert state["memory"]["commit_count"] == 0
        assert state["reflection"]["enabled"] is False
        assert state["reflection"]["running"] == 0


# ── thinking_effort 映射 ─────────────────────────────


class TestThinkingSettings:
    def test_empty_effort_uses_model_default(self):
        assert LynnGhost._thinking_settings("") is None

    @pytest.mark.parametrize("effort", ["none", "flash"])
    def test_low_effort_disables_thinking(self, effort):
        settings = LynnGhost._thinking_settings(effort)
        assert settings["anthropic_thinking"]["type"] == "disabled"
        # 键级合并下必须显式中和烘焙默认里的 effort 键
        assert settings["anthropic_effort"] is None

    @pytest.mark.parametrize("effort", ["low", "medium", "high", "max"])
    def test_effort_passes_through_as_adaptive(self, effort):
        settings = LynnGhost._thinking_settings(effort)
        assert settings["anthropic_thinking"]["type"] == "adaptive"
        assert settings["anthropic_effort"] == effort
        assert settings["max_tokens"] == 32000


# ── moss_execute_ctml dry_run 门 ─────────────────────


class TestMossExecuteCtmlGate:
    """Observe 类命令的结果回流通道只存在于外循环 — thinking tool 必须拒绝它们."""

    def _shell(self):
        shell = new_ctml_shell()
        chan = new_channel("world")
        shell.main_channel.import_channels(chan)
        calls: list[str] = []
        waved = asyncio.Event()

        @chan.build.command()
        async def drive() -> Observe:
            calls.append("drive")
            return Observe.new("done")

        @chan.build.command()
        async def wave() -> None:
            calls.append("wave")
            waved.set()
            return None

        return shell, calls, waved

    @pytest.mark.asyncio
    async def test_rejects_observe_returning_command(self):
        tool = LynnMeta()._build_moss_tools()[0]
        shell, calls, _ = self._shell()
        async with shell:
            result = await tool(_FakeCtx(shell), "<world:drive />")
            assert "REJECTED" in result.return_value
            assert "world:drive" in result.return_value
            assert calls == []

    @pytest.mark.asyncio
    async def test_submits_expressive_command(self):
        tool = LynnMeta()._build_moss_tools()[0]
        shell, calls, waved = self._shell()
        matrix = _FakeMatrix()
        async with shell:
            result = await tool(_FakeCtx(shell, matrix), "<world:wave />")
            assert result.return_value == "submitted"
            # fire-and-forget: 只等 compile, 执行是异步的 — 等命令真正跑到.
            await asyncio.wait_for(waved.wait(), timeout=5.0)
            assert calls == ["wave"]
        # 提交外显到 matrix.session
        assert any(args[0] == "tool:exec" for args, _ in matrix.session.outputs)

    @pytest.mark.asyncio
    async def test_mixed_ctml_rejected_as_whole(self):
        tool = LynnMeta()._build_moss_tools()[0]
        shell, calls, _ = self._shell()
        async with shell:
            result = await tool(_FakeCtx(shell), "<world:wave /><world:drive />")
            assert "REJECTED" in result.return_value
            assert calls == []

    @pytest.mark.asyncio
    async def test_shell_missing_returns_hint(self):
        tool = LynnMeta()._build_moss_tools()[0]
        result = await tool(_FakeCtx(None), "<world:wave />")
        assert "not available" in result.return_value
