"""Lynn Memento 记忆的装配面：env 配置、IoC Provider、CTML channel 与反思器。

配置遵循 Lynn 的环境变量惯例（与 LYNN_DEFAULT_THINKING 等同族）：

- ``LYNN_MEMORY_BACKEND``    memento（默认）| legacy——回滚开关，legacy 走旧
  LocalConversationStore 主读写，Memento 完全旁路；
- ``LYNN_MEMORY_DETAIL_N``   模型上下文保留的最近完整帧数（默认 8）；
- ``LYNN_MEMORY_SUMMARY_M``  进入上下文的早期 commit 摘要数（默认 12，有界——
  不采用上游曾经的 -1 无界默认）；
- ``LYNN_MEMORY_AUTO_COMMIT_EVERY``  staged 帧达到该值时 mechanical commit（默认 3）；
- ``LYNN_MEMORY_REFLECTION`` 0 关闭后台反思（默认开；模型取 LYNN_FLASH_MODEL，
  未配置则退化主模型，thinking 与主流程同款 adaptive 配置）；
- ``LYNN_MEMORY_OWNER``      显式 owner 覆盖（默认 lynn.anon.{session_scope}）。

CTML 面挂载为 ``memento`` channel：search/show/log 对模型可见且
always_observe（"读以作答"必须回灌下一轮，否则模型检索后静默——上游实测教训）；
commit/reinterpret/reflect/inspect 为人工运维面，对模型隐藏。
不提供 fork/switch（评审文档：分叉需要显式产品动作）。
"""

import os

from ghoshell_container import INSTANCE, IoCContainer, Provider
from ghoshell_moss import new_channel
from ghoshell_moss.contracts import Workspace
from ghoshell_moss.contracts.logger import get_moss_logger
from ghoshell_moss.core import CommandUtil
from ghoshell_moss.core.blueprint.session import Session

from framework.apps.memory.lynn_thinking import default_model_settings, default_thinking

from .lynn_memory import LynnMemory, sanitize_owner

__all__ = [
    "LynnMemoryProvider",
    "LynnReflector",
    "lynn_memento_chan",
    "memory_backend",
    "memory_reflection_enabled",
]

BACKEND_ENV = "LYNN_MEMORY_BACKEND"
DETAIL_N_ENV = "LYNN_MEMORY_DETAIL_N"
SUMMARY_M_ENV = "LYNN_MEMORY_SUMMARY_M"
AUTO_COMMIT_ENV = "LYNN_MEMORY_AUTO_COMMIT_EVERY"
REFLECTION_ENV = "LYNN_MEMORY_REFLECTION"
OWNER_ENV = "LYNN_MEMORY_OWNER"

_REFLECTION_MAX_SUMMARY_CHARS = 300
_REFLECTION_MAX_SOURCE_CHARS = 9000
_REFLECTION_STARTUP_LIMIT = 8


def memory_backend() -> str:
    """memento（默认）或 legacy。非法值按 memento 处理并告警。"""
    value = os.environ.get(BACKEND_ENV, "").strip().lower()
    if value in ("", "memento"):
        return "memento"
    if value == "legacy":
        return "legacy"
    get_moss_logger().warning(
        "[lynn memory] %s=%r is not memento/legacy — treated as memento", BACKEND_ENV, value
    )
    return "memento"


def memory_reflection_enabled() -> bool:
    return os.environ.get(REFLECTION_ENV, "").strip().lower() not in ("0", "false", "off", "no")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        get_moss_logger().warning(
            "[lynn memory] %s=%r is not an integer — using %d", name, raw, default
        )
        return default


class LynnMemoryProvider(Provider[LynnMemory]):
    """单例：root = .moss_ws/runtime/memento/，owner = lynn.anon.{session_scope}。

    同一 (root, owner) 只允许一个写者；channel 命令与 LynnGhost 共享本单例，
    进程内并发由 LynnMemory 的 RLock 串行化。
    """

    def singleton(self) -> bool:
        return True

    def factory(self, con: IoCContainer) -> INSTANCE:
        ws = con.force_fetch(Workspace)
        session = con.force_fetch(Session)
        root = ws.runtime().sub_storage("memento").abspath()
        owner = os.environ.get(OWNER_ENV, "").strip() or sanitize_owner(
            "lynn", "anon", session.session_scope
        )
        return LynnMemory(
            root,
            owner,
            detail_n=max(1, _env_int(DETAIL_N_ENV, 8)),
            summary_m=max(-1, _env_int(SUMMARY_M_ENV, 12)),
            auto_commit_every=max(0, _env_int(AUTO_COMMIT_ENV, 3)),
        )


# ── CTML 控制面 ────────────────────────────────────────────

lynn_memento_chan = new_channel(
    name="memento",
    description=(
        "Lynn 的长期记忆轨迹。过去发生的一切都可用 search 逐字检索、show 展开原文核对。"
        "回答具体事实前若上下文不明确可见，先查证再作答。"
    ),
)


@lynn_memento_chan.build.command(always_observe=True)
def search(keyword: str, limit: int = 20) -> list[dict]:
    """在记忆轨迹里逐字检索关键词，返回命中的稳定地址（commit/moment）与片段。"""
    memory = CommandUtil.get_contract(LynnMemory)
    return [hit.model_dump(mode="json") for hit in memory.search(keyword, limit=limit)]


@lynn_memento_chan.build.command(always_observe=True)
def show(commit: str) -> str:
    """按 commit 序号或唯一 id 前缀展开冻结的原始回合，逐字取回证据。"""
    memory = CommandUtil.get_contract(LynnMemory)
    return memory.describe_commit(commit)


@lynn_memento_chan.build.command(always_observe=True)
def log() -> str:
    """列出记忆时间线的 commit 锚点和当前释义，像 git log。"""
    memory = CommandUtil.get_contract(LynnMemory)
    return memory.commit_log()


@lynn_memento_chan.build.command(visible=False)
def inspect() -> dict:
    """查看当前分支、暂存区、commit 与反思追赶状态（人工运维面）。"""
    memory = CommandUtil.get_contract(LynnMemory)
    return memory.inspect()


@lynn_memento_chan.build.command(visible=False)
def commit(summary: str) -> str:
    """把当前 staging 显式冻结为 semantic commit；summary 不能为空（人工运维面）。"""
    memory = CommandUtil.get_contract(LynnMemory)
    view = memory.semantic_commit(summary)
    return f"semantic commit seq={view.seq} id={view.id}"


@lynn_memento_chan.build.command(visible=False)
def reinterpret(commit_token: str, summary: str) -> str:
    """人工追加某 commit 的新释义；原始回合和旧 note 保留（人工运维面）。"""
    memory = CommandUtil.get_contract(LynnMemory)
    view = memory.reinterpret(commit_token, summary)
    return f"reinterpreted seq={view.seq} id={view.id}"


# ── 反思器 ────────────────────────────────────────────────

_REFLECTION_INSTRUCTION = """You curate a companion robot's durable memory after completed conversation.
Read only the supplied observable transcript. Return one concise Chinese memory note describing:
the user's goal or stable preference, corrections, unresolved threads, and what matters next.
Do not invent facts. Do not describe hidden reasoning. If evidence is weak, say so briefly.
Return only the note itself, without headings, quotes, or markdown."""


class LynnReflector:
    """commit 后的异步释义旁路——追加 note，不改冻结回合，失败不影响对话。

    模型选择：LYNN_FLASH_MODEL 优先（低成本低延迟），未配置退化主模型；
    thinking 与主流程同款（adaptive + 默认档位投影，不用 disabled）。
    调度由 LynnGhost 负责（loop 编组 + 启动追赶），本类只做单次 reflect。
    """

    startup_limit = _REFLECTION_STARTUP_LIMIT

    def __init__(self) -> None:
        self._agent = None

    def _build_agent(self):
        if self._agent is not None:
            return self._agent
        from pydantic_ai import Agent
        from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
        from pydantic_ai.providers.anthropic import AnthropicProvider

        model_name = (
            os.environ.get("LYNN_FLASH_MODEL", "").strip()
            or os.environ.get("ANTHROPIC_MODEL", "").strip()
        )
        if not model_name:
            raise RuntimeError("neither LYNN_FLASH_MODEL nor ANTHROPIC_MODEL is set")
        # 与主流程共用 thinking settings builder；反思旁路不发送 disabled。
        settings: AnthropicModelSettings = default_model_settings(
            default_thinking(),
            disable_when_off=False,
        )
        model = AnthropicModel(
            model_name=model_name,
            provider=AnthropicProvider(),
            settings=settings,
        )
        self._agent = Agent(
            name="lynn-memory-reflector",
            instructions=_REFLECTION_INSTRUCTION,
            model=model,
        )
        return self._agent

    async def reflect(self, memory: LynnMemory, view) -> object | None:
        transcript = memory.commit_transcript(view.id, max_chars=_REFLECTION_MAX_SOURCE_CHARS)
        if not transcript:
            return None
        agent = self._build_agent()
        result = await agent.run(f"Commit: {view.id}\n\nObservable transcript:\n{transcript}")
        summary = " ".join(str(result.output).split())[:_REFLECTION_MAX_SUMMARY_CHARS]
        if not summary:
            return None
        return memory.apply_reflection(view.id, summary)
