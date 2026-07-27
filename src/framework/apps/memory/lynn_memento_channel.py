"""Lynn's unified Memory channel: Memento evidence plus Ground context.

配置遵循 Lynn 的环境变量惯例（与 LYNN_DEFAULT_THINKING 等同族）：

- ``LYNN_MEMORY_BACKEND``    cognitive（默认）| memento | legacy；
- ``LYNN_MEMORY_DETAIL_N``   模型上下文保留的最近完整帧数（默认 8）；
- ``LYNN_MEMORY_SUMMARY_M``  进入上下文的早期 commit 摘要数（默认 12，有界——
  不采用上游曾经的 -1 无界默认）；
- ``LYNN_MEMORY_AUTO_COMMIT_EVERY``  staged 帧达到该值时 mechanical commit（默认 3）；
- ``LYNN_MEMORY_REFLECTION`` 0 关闭后台反思（默认开；模型取 LYNN_FLASH_MODEL，
  未配置则退化主模型，thinking 与主流程同款 adaptive 配置）；
- ``LYNN_MEMORY_OWNER``      显式 owner 覆盖（默认 lynn.anon.{session_scope}）。

CTML 面只挂载一个 ``memory`` channel：Ground recall 和 Memento evidence
共享一个语义入口。旧 Storage Memory 不再是模型写入口。
不提供 fork/switch（评审文档：分叉需要显式产品动作）。

TODO(moss-main-rejoin): Reachy 升级到 MOSShell 主线后，应使用 ghost_home Ground
与 Memento 的正式装配替换这些临时 Provider 和 channel 生命周期钩子。
"""

import os

from ghoshell_container import INSTANCE, IoCContainer, Provider
from ghoshell_moss import Message, Text, new_channel
from ghoshell_moss.contracts import Workspace
from ghoshell_moss.contracts.logger import get_moss_logger
from ghoshell_moss.core import CommandUtil
from ghoshell_moss.core.blueprint.session import Session

from framework.apps.memory.lynn_thinking import default_model_settings, default_thinking

from .cognitive_ground import LynnGround
from .lynn_memory import LynnMemory, sanitize_owner

__all__ = [
    "LynnGroundProvider",
    "LynnMemoryProvider",
    "LynnReflector",
    "lynn_memento_chan",
    "memory_backend",
    "memory_chan",
    "memory_ground_enabled",
    "memory_reflection_enabled",
]

BACKEND_ENV = "LYNN_MEMORY_BACKEND"
DETAIL_N_ENV = "LYNN_MEMORY_DETAIL_N"
SUMMARY_M_ENV = "LYNN_MEMORY_SUMMARY_M"
AUTO_COMMIT_ENV = "LYNN_MEMORY_AUTO_COMMIT_EVERY"
REFLECTION_ENV = "LYNN_MEMORY_REFLECTION"
OWNER_ENV = "LYNN_MEMORY_OWNER"
GROUND_ENV = "LYNN_MEMORY_GROUND"

_REFLECTION_MAX_SUMMARY_CHARS = 300
_REFLECTION_MAX_SOURCE_CHARS = 9000
_REFLECTION_STARTUP_LIMIT = 8


def memory_backend() -> str:
    """Select the cognitive default or an explicit rollback mode."""
    value = os.environ.get(BACKEND_ENV, "").strip().lower()
    if value in ("", "cognitive"):
        return "cognitive"
    if value in ("memento", "legacy"):
        return value
    get_moss_logger().warning(
        "[lynn memory] %s=%r is not cognitive/memento/legacy — treated as cognitive",
        BACKEND_ENV,
        value,
    )
    return "cognitive"


def memory_reflection_enabled() -> bool:
    return os.environ.get(REFLECTION_ENV, "").strip().lower() not in ("0", "false", "off", "no")


def memory_ground_enabled() -> bool:
    return (
        memory_backend() == "cognitive"
        and os.environ.get(GROUND_ENV, "").strip().lower()
        not in ("0", "false", "off", "no")
    )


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


def _owner(con: IoCContainer) -> str:
    session = con.force_fetch(Session)
    return os.environ.get(OWNER_ENV, "").strip() or sanitize_owner(
        "lynn", "anon", session.session_scope
    )


class LynnGroundProvider(Provider[LynnGround]):
    """Per-owner Ground singleton under runtime/grounds/lynn."""

    def singleton(self) -> bool:
        return True

    def factory(self, con: IoCContainer) -> INSTANCE:
        ws = con.force_fetch(Workspace)
        owner = _owner(con)
        root = (
            ws.runtime()
            .sub_storage("grounds")
            .sub_storage("lynn")
            .sub_storage(owner)
            .abspath()
        )
        return LynnGround(root, owner)


class LynnMemoryProvider(Provider[LynnMemory]):
    """Memento v2 singleton under runtime/memento-v2.

    同一 (root, owner) 只允许一个写者；channel 命令与 LynnGhost 共享本单例，
    进程内并发由 LynnMemory 的 RLock 串行化。
    """

    def singleton(self) -> bool:
        return True

    def factory(self, con: IoCContainer) -> INSTANCE:
        ws = con.force_fetch(Workspace)
        root = ws.runtime().sub_storage("memento-v2").abspath()
        owner = _owner(con)
        ground = (
            con.force_fetch(LynnGround)
            if memory_ground_enabled()
            else None
        )
        return LynnMemory(
            root,
            owner,
            detail_n=max(1, _env_int(DETAIL_N_ENV, 8)),
            summary_m=max(-1, _env_int(SUMMARY_M_ENV, 12)),
            auto_commit_every=max(0, _env_int(AUTO_COMMIT_ENV, 3)),
            ground=ground,
        )


# ── CTML 控制面 ────────────────────────────────────────────

memory_chan = new_channel(
    name="memory",
    description=(
        "Lynn 的统一记忆：Ground 保持当前重点，Memento 保存原始经历。"
        "回答个人事实、偏好、名字、日期或约定前，依据不足时先 recall，"
        "必要时 evidence 展开原文。"
    ),
)
# 为尚未改用统一入口的模块保留兼容导入名；它与 memory_chan 是同一个对象，
# 并不是第二套记忆模型。
lynn_memento_chan = memory_chan


@memory_chan.build.command(always_observe=True)
def recall(query: str, limit: int = 12) -> dict:
    """先查当前认知场，再查原始轨迹；返回的 commit/moment 是稳定证据地址。"""
    memory = CommandUtil.get_contract(LynnMemory)
    ground_hits = []
    if memory_ground_enabled():
        ground = CommandUtil.get_contract(LynnGround)
        ground_hits = [
            hit.model_dump(mode="json") for hit in ground.search(query, limit=limit)
        ]
    return {
        "ground": ground_hits,
        "memento": [
            hit.model_dump(mode="json") for hit in memory.search(query, limit=limit)
        ],
    }


@memory_chan.build.command(always_observe=True)
def search(keyword: str, limit: int = 20) -> list[dict]:
    """兼容入口：在 Memento 原始轨迹中逐字检索。新调用优先使用 recall。"""
    memory = CommandUtil.get_contract(LynnMemory)
    return [hit.model_dump(mode="json") for hit in memory.search(keyword, limit=limit)]


@memory_chan.build.command(always_observe=True)
def evidence(commit: str) -> str:
    """展开冻结的原始回合，核对 Ground 结论对应的证据。"""
    memory = CommandUtil.get_contract(LynnMemory)
    return memory.describe_commit(commit)


@memory_chan.build.command(always_observe=True)
def show(commit: str) -> str:
    """兼容入口：等价于 evidence。"""
    memory = CommandUtil.get_contract(LynnMemory)
    return memory.describe_commit(commit)


@memory_chan.build.command(always_observe=True)
def log() -> str:
    """列出记忆时间线的 commit 锚点和当前释义，像 git log。"""
    memory = CommandUtil.get_contract(LynnMemory)
    return memory.commit_log()


@memory_chan.build.command(visible=False)
def inspect() -> dict:
    """查看当前分支、暂存区、commit 与反思追赶状态（人工运维面）。"""
    memory = CommandUtil.get_contract(LynnMemory)
    return memory.inspect()


@memory_chan.build.command(visible=False)
def commit(summary: str) -> str:
    """把当前 staging 显式冻结为 semantic commit；summary 不能为空（人工运维面）。"""
    memory = CommandUtil.get_contract(LynnMemory)
    view = memory.semantic_commit(summary)
    return f"semantic commit seq={view.seq} id={view.id}"


@memory_chan.build.command(visible=False)
def reinterpret(commit_token: str, summary: str) -> str:
    """人工追加某 commit 的新释义；原始回合和旧 note 保留（人工运维面）。"""
    memory = CommandUtil.get_contract(LynnMemory)
    view = memory.reinterpret(commit_token, summary)
    return f"reinterpreted seq={view.seq} id={view.id}"


@memory_chan.build.context_messages
async def cognitive_ground_context() -> list[Message]:
    """把有界的 ghost_home Ground 注入为当前认知表面。"""
    # TODO(bitter-lesson): 当前适配器在每一轮都渲染 Lynn 的全部固定分类 pin，
    # 以保证行为可预测。长期应由通用检索机制按任务装配 Ground 帧，同时继续以
    # Memento 作为证据源，并保持 Ground 投影可重建。
    if not memory_ground_enabled():
        return []
    ground = CommandUtil.get_contract(LynnGround)
    chain = await ground.chain_text()
    frame = await ground.frame()
    content = "\n\n".join(part for part in (chain, frame) if part.strip())
    if not content:
        return []
    return [Message.new("lynn_cognitive_ground").with_content(Text(text=content))]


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
