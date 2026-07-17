import asyncio
import contextlib
import os
import re
from typing import AsyncIterator

from anthropic.types.beta import (
    BetaThinkingConfigAdaptiveParam,
    BetaThinkingConfigDisabledParam,
)
from ghoshell_container import IoCContainer
from ghoshell_moss.core.blueprint.ghost import GhostWorkspace
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.mindflow import Articulator, Moment, ThinkingEffort
from ghoshell_moss.core.concepts.errors import InterpretError
from ghoshell_moss.core.concepts.interpreter import Interpretation
from ghoshell_moss.core.concepts.shell import MOSShell
from ghoshell_moss.contracts.logger import LoggerItf, get_moss_logger
from ghoshell_moss.ghosts.atom import Atom, AtomMeta
from ghoshell_moss.ghosts.atom._adapter import messages_to_parts
from ghoshell_moss.message import Message
from pydantic_ai import Agent, RunContext, TextContent, ToolReturn
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    TextPart,
    ThinkingPart,
    ThinkingPartDelta,
    ToolCallPart,
)
from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
from pydantic_ai.providers.anthropic import AnthropicProvider

from framework.apps.conversation import LocalConversationStore

__all__ = ["LynnMeta", "LynnGhost", "ghost"]

# ── thinking 配置（环境变量） ────────────────────────
#
# LYNN_DEFAULT_THINKING: nucleus 无意见（thinking_effort=''）时的默认思考档位。
#   off = '' 不思考（现状零变化）；low~max = '' 投影到对应 effort 档。
#   不是总闸：nucleus 显式声明的 low~max 永远生效。
# LYNN_ENABLE_INTERLEAVED_THINKING: 是否启用 interleaved thinking beta +
#   注册 moss_execute_ctml tool（thinking 期伴随表达）。仅在默认档位非 off 时生效。
# LYNN_FLASH_MODEL: flash 档的供给侧路由——快模型名（与主模型共用
#   ANTHROPIC_BASE_URL/API_KEY）。未配置时 flash 退化为主模型关 thinking。

DEFAULT_THINKING_ENV = "LYNN_DEFAULT_THINKING"
INTERLEAVED_ENV = "LYNN_ENABLE_INTERLEAVED_THINKING"
FLASH_MODEL_ENV = "LYNN_FLASH_MODEL"

_TRUTHY = {"1", "true", "yes", "on"}
_THINKING_OFF = "off"

# 档位直传 anthropic_effort（wire 上是 output_config.effort）。不用 budget_tokens:
# 2026-07-11 实测（FEATURE"模型/端点验证"节）DeepSeek 端点忽略 budget，
# pydantic-ai 对 claude-fable-5/opus-4-7+ 客户端禁用 enabled+budget；effort 是
# 两条链路都真实生效的深度旋钮。DeepSeek 服务端折叠 low/medium→high —
# 序关系单调不减，可接受。
_THINKING_EFFORTS = ("low", "medium", "high", "max")
# max_tokens 是 thinking+正文的总上限: max 档实测思考吃到 27k, 给不足会
# "想满 max_tokens 后正文零字".
_THINKING_MAX_TOKENS = 32000


def _env_enabled(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUTHY


def _default_thinking() -> str:
    value = os.environ.get(DEFAULT_THINKING_ENV, "").strip().lower()
    if not value or value == _THINKING_OFF:
        return _THINKING_OFF
    if value in _THINKING_EFFORTS:
        return value
    get_moss_logger().warning(
        "[lynn] %s=%r is not one of off/low/medium/high/max — treated as off",
        DEFAULT_THINKING_ENV, value,
    )
    return _THINKING_OFF


class _ToolExpressionLog:
    """思考期 tool 伴随表达的单轮记账。

    moss_execute_ctml 绕过 mindflow 主输出流直达 shell, 不会进 executed_logos,
    不记账则这些用户真实感知到的表达永久缺席历史。提交成功的 CTML 按序累积,
    落盘时 drain, 拼在该轮 logos 之前(思考期表达先于正文)。
    """

    def __init__(self) -> None:
        self._items: list[str] = []

    def add(self, ctml: str) -> None:
        self._items.append(ctml)

    def drain(self) -> list[str]:
        items, self._items = self._items, []
        return items


class LynnGhost(Atom):
    """Lynn Ghost — 在 Atom 基础上接入 ConversationStore，提供持久化和轮次管理。

    thinking / interleaved thinking 逻辑迁移自上游 MOSShell atom 原型
    （安装版 0.1.0b0 的 atom 是旧版），上游发新版后可退役这些覆写。
    """

    def __init__(
        self,
        meta: "LynnMeta",
        agent: Agent[IoCContainer],
        container: IoCContainer,
    ):
        super().__init__(meta=meta, agent=agent, container=container)
        self._lynn_meta = meta
        self._flash_model = meta.build_flash_model()
        self._store: LocalConversationStore | None = None
        self._conversation = None
        # 打断执行记账 stash: moment_id → Interpretation
        self._interp_stash: dict[str, Interpretation] = {}

    def _get_conversation(self):
        if self._conversation is not None:
            return self._conversation
        if self._store is None:
            self._store = LocalConversationStore()
            self._store.bootstrap(self._container)
        self._conversation = self._store.get_current()
        return self._conversation

    # ── 打断执行报告 ──────────────────────────────────
    #
    # 两层注记, 都在读时注入(存储零改动):
    #
    # 1. 精确层 <shell_report>(_gen_report): stash 本进程内
    #    shell.interpreting().interpretation() 的引用(task 粒度记账,
    #    能点名哪些命令没执行), 由紧邻的下一活轮 articulate 注入一次后 pop。
    #    见 FEATURE.md "2026-07-15 Interpretation 接入通道调查"。
    # 2. 持久层(previous_reaction_messages, 由 to_history_turns 渲染): 框架
    #    每轮把 interpretation.as_messages()(状态计数 + 命令结果消息;打断轮含
    #    "Stop Reason: interrupted")经 Reaction.messages 随下一轮 moment_json
    #    落盘(ghost_runtime L399 action.outcome)。每次重建历史都重新渲染 →
    #    注记跨 turn、跨进程存活。

    def _stash_interpretation(self, moment_id: str) -> None:
        """LLM 流结束时 stash 当前 turn 的 Interpretation 引用。

        引用在 shell.clear() 时被 task done-callbacks 原位 mutate 终态化
        (synced by _set_result → _task_done_callback → on_done_task)。
        下一轮读时始终一致,无需额外同步。
        """
        shell = self._container.get(MOSShell)
        if shell is None:
            return
        interp = shell.interpreting()
        if interp is None or interp.is_closed():
            return
        self._interp_stash[moment_id] = interp.interpretation()
        # 只保留最近 2 条,防止泄露
        if len(self._interp_stash) > 2:
            keys = sorted(self._interp_stash.keys())
            for k in keys[:-2]:
                self._interp_stash.pop(k, None)

    def _gen_report(self, moment_id: str | None) -> str | None:
        """读取 stash,生成 <shell_report> 注记。

        Returns:
          str  — 打断报告,注入下一轮 ModelRequest 最前面
          None — 正常轮 / stash 缺失 / moment_id 失配 / 未终态化,零注入
        """
        if moment_id is None:
            return None
        interp = self._interp_stash.get(moment_id)
        if interp is None:
            return None
        if not interp.done:
            # 未终态化(罕见竞态):保留 stash 不消费,下一次读仍有机会。
            return None
        self._interp_stash.pop(moment_id, None)
        if not interp.interrupted:
            return None  # 正常轮

        # 打断类错误码(INTERRUPTED/CLEARED 等 200-299)全部归入 cancelled_tasks
        # (CommandErrorCode.is_cancelled);failed_tasks 是真正运行过并报错的
        # 命令,不能说"未被执行"——否则模型可能重跑有副作用的命令。
        unexecuted = sorted(
            set(interp.cancelled_tasks.values()) | set(interp.pending_tasks.values())
        )
        failed = sorted(set(interp.failed_tasks.values()))

        notes = (
            f"（已执行 {len(interp.success_tasks)} 个，已取消 {len(interp.cancelled_tasks)} 个，"
            f"失败 {len(interp.failed_tasks)} 个）"
        )
        if unexecuted:
            lines = ["上轮输出被打断，以下命令未被执行："]
            lines.append("  " + ", ".join(unexecuted))
        else:
            lines = ["上轮输出被打断，全部命令已执行完毕。"]
        if failed:
            lines.append("以下命令已实际运行但执行失败（勿盲目重跑）：")
            lines.append("  " + ", ".join(failed))
        lines.append(notes)
        return (
            "<shell_report>\n" + "\n".join(lines) + "\n</shell_report>"
        )

    def model_history(self) -> list[ModelMessage]:
        """用框架 memento 通道重建历史 (Moment.to_history_turns).

        回合以 logos 为分割线: 无 logos 的 moment (纯感知/被打断且无输出) 被
        buffer 进下一回合, 不会产生孤立 user 消息; previous_reaction_messages
        与 executed_logos 缝合由框架完成, 历史渲染与 live 轮同源。
        """
        convo = self._get_conversation()
        moments = convo.moments()
        max_turns = convo.config.max_turns
        skipped = len(moments) - max_turns if max_turns > 0 else 0
        if skipped > 0:
            moments = moments[-max_turns:]

        history: list[ModelMessage] = []
        first_request = True
        for messages, logos in Moment.to_history_turns(moments):
            parts = messages_to_parts(messages)
            if first_request and skipped > 0:
                parts.insert(0, TextContent(content=(
                    f"<history_truncated>{skipped} earlier turns omitted"
                    "</history_truncated>"
                )))
            first_request = False
            if parts:
                history.append(ModelRequest(parts=parts))
            if logos:
                history.append(ModelResponse(parts=[TextPart(content=logos)]))
        return history

    def save_model_request(self, moment: Moment, response: ModelResponse) -> None:
        # 只取 TextPart: thinking 开启时 response.parts 里可能混有 ThinkingPart
        # (也有 content 属性), 不能泄漏进持久化的 logos.
        text = "".join(
            part.content
            for part in response.parts
            if isinstance(part, TextPart)
        )
        self._persist_turn(moment, text)

    def _persist_turn(self, moment: Moment, text: str) -> None:
        """落盘一轮: tool 伴随表达(思考期先于正文)拼在 logos 前。

        正常轮与打断轮共用 — 打断轮 text 是已流出的部分文本, 哪些命令
        未执行由持久层 Reaction.messages 与精确层 <shell_report> 注记。
        """
        convo = self._get_conversation()
        pieces = self._lynn_meta.tool_expression_log.drain()
        if text:
            pieces.append(text)
        convo.append_with_logos(moment, "\n".join(pieces))
        convo.save()
        self._stash_interpretation(moment.id)

    def on_articulate_exit(self, articulator, logos, error) -> None:
        # Atom 版统计内存 _history — Lynn 的历史在 ConversationStore,
        # _history 永远为空, 继承会让 inspect 恒报 history_turns=0.
        self._last_context = {
            "system": self.system_prompt(),
            "history_turns": len(self._get_conversation().turns),
        }

    # ── thinking effort → per-call settings ─────────

    @staticmethod
    def _thinking_settings(effort: ThinkingEffort) -> AnthropicModelSettings | None:
        """thinking_effort → per-call model settings. anthropic_ 前缀字段
        对非 anthropic model 自动忽略, 映射是 model-agnostic 安全的."""
        if effort == "":
            return None
        # flash 的模型路由在 articulate 里做 (配置 LYNN_FLASH_MODEL 则整轮换
        # 快模型), settings 一律关 thinking — 未配置时即退化为主模型关 thinking;
        # per-call 与烘焙默认是键级合并, anthropic_effort=None 显式中和默认
        # 档位残留的 effort 键.
        if effort in ("none", "flash"):
            return AnthropicModelSettings(
                anthropic_thinking=BetaThinkingConfigDisabledParam(type="disabled"),
                anthropic_effort=None,
            )
        # low 起进入思考阶梯, 保证 low~max 的序关系有行为区分 (服务端可能折叠,
        # 但不逆转).
        return AnthropicModelSettings(
            max_tokens=_THINKING_MAX_TOKENS,
            anthropic_thinking=BetaThinkingConfigAdaptiveParam(type="adaptive"),
            anthropic_effort=effort,
        )

    # ── 覆写：打断安全的流式 articulate ──────────────
    #
    # 背景：外层 mindflow 打断走 BaseTaskGroup.close() → task.cancel()，且不 await
    # 取消完成。若直接在被取消的 task 里跑 `async with run_stream(...): async for
    # ... stream_text()`，取消会命中正在读 httpx SSE 的去抖后台 task，产生两个问题：
    #   1) httpx map_httpcore_exceptions 把中途断流映射成非 CancelledError 异常，
    #      从 group_by_temporal 清理路径冒泡到顶层 loop → "Unhandled exception"。
    #   2) task 被 cancel 但未 await，async gen 仍 running 时被 GC aclose →
    #      "aclose(): asynchronous generator is already running"。
    #
    # 修法：把 run_stream 隔离到内部 producer task，delta 经 queue 传给外层；
    # 关掉去抖（debounce_by=None）避免额外后台 task。外层被取消时，finally 里
    # 显式 cancel + await producer，让 run_stream 在自己的作用域内优雅关闭。
    async def articulate(self, articulator: Articulator) -> AsyncIterator[str]:
        moment = articulator.moment
        request = self.to_model_request(moment)
        history = self.model_history()

        # 活轮注入: 上轮打断的精确报告(与 model_history 共用 _gen_report,
        # pop 一次性消费, model_history 已消耗时不会重复注入)。持久层注记
        # 由 to_model_request(moment) 的 previous_reaction_messages 渲染。
        convo = self._get_conversation()
        if convo.turns:
            last = convo.turns[-1]
            if last.moment_json:
                last_moment = Moment.model_validate_json(last.moment_json)
                report = self._gen_report(last_moment.id)
                if report:
                    request.parts.insert(0, TextPart(content=report))

        # 不设总闸: '' 走烘焙默认 (LYNN_DEFAULT_THINKING 档位),
        # 显式 effort 无论默认档位是什么都按声明生效.
        # flash 是唯一带模型路由的档位: 配置了 LYNN_FLASH_MODEL 则整轮换快模型.
        effort = articulator.thinking_effort()
        settings = self._thinking_settings(effort)
        model = self._flash_model if effort == "flash" else None
        if settings is not None or self._lynn_meta.default_thinking != _THINKING_OFF:
            self._logger.info(
                "[lynn:%s] articulate start: moment=%s effort=%r thinking=%s model=%s history=%d msgs",
                self._meta.name(), moment.id, effort,
                settings.get("anthropic_thinking") if settings else "<default>",
                model.model_name if model else "<main>",
                len(history),
            )

        queue: asyncio.Queue = asyncio.Queue()
        _DONE = object()
        spoken: list[str] = []
        saved = False

        async def _produce() -> None:
            nonlocal saved
            error: BaseException | None = None
            try:
                async with self._agent.run_stream(
                    user_prompt=request.parts,
                    message_history=history,
                    deps=self._container,
                    model=model,
                    model_settings=settings,
                    event_stream_handler=self._stream_thinking_to_session,
                ) as stream:
                    async for text in stream.stream_text(delta=True, debounce_by=None):
                        await queue.put(text)
                    self.save_model_request(moment, stream.response)
                    saved = True
                    self._log_round(moment.id, stream.new_messages(), stream.usage)
            except asyncio.CancelledError:
                raise
            except BaseException as e:  # noqa: BLE001 - 传回外层统一处理
                error = e
            finally:
                await queue.put(error if error is not None else _DONE)

        producer = asyncio.ensure_future(_produce())
        try:
            while True:
                item = await queue.get()
                if item is _DONE:
                    break
                if isinstance(item, BaseException):
                    raise item
                spoken.append(item)
                yield item
        finally:
            if not producer.done():
                producer.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await producer
            if not saved:
                # 打断/异常轮也落盘: 该轮的 percepts(用户输入)与已流出的部分
                # 输出必须入史, 否则下一轮模型看不到刚发生的对话。
                self._persist_turn(moment, "".join(spoken))

    # ── thinking 外显 ────────────────────────────────

    async def _stream_thinking_to_session(self, ctx, events) -> None:
        """把 thinking 事件实时输出到 session, TUI 可见 (与 tool:exec 同一路径).

        run_stream 的 event_stream_handler 在 final result 出现后不再收到事件,
        末尾 thinking part 可能收不到 PartEndEvent, 因此 finally 中 flush 残余缓冲.
        """
        pending: dict[int, str] = {}
        try:
            async for event in events:
                if isinstance(event, PartStartEvent) and isinstance(event.part, ThinkingPart):
                    pending[event.index] = event.part.content or ""
                elif isinstance(event, PartDeltaEvent) and isinstance(event.delta, ThinkingPartDelta):
                    if event.index in pending and event.delta.content_delta:
                        pending[event.index] += event.delta.content_delta
                elif isinstance(event, PartEndEvent) and isinstance(event.part, ThinkingPart):
                    pending.pop(event.index, None)
                    self._output_thinking(event.part.content)
        finally:
            for content in pending.values():
                self._output_thinking(content)

    def _output_thinking(self, content: str) -> None:
        content = (content or "").strip()
        if not content:
            return
        self._logger.info("[lynn:%s] thinking: %.200s", self._meta.name(), content)
        # matrix.session 就是 TUI 订阅的 session.
        matrix = self._container.get(Matrix)
        if matrix is not None:
            matrix.session.output(
                "thinking",
                Message.new().with_content(content),
                log="model thinking",
            )

    def _log_round(self, moment_id: str, new_messages: list[ModelMessage], usage) -> None:
        tool_calls: list[str] = []
        thinking_parts = 0
        for m in new_messages:
            if not isinstance(m, ModelResponse):
                continue
            for part in m.parts:
                if isinstance(part, ToolCallPart):
                    tool_calls.append(part.tool_name)
                elif isinstance(part, ThinkingPart):
                    thinking_parts += 1
        self._logger.info(
            "[lynn:%s] articulate done: moment=%s new_messages=%d "
            "tool_calls=%s thinking_parts=%d usage=%s turns=%d",
            self._meta.name(), moment_id, len(new_messages),
            tool_calls or "[]", thinking_parts, usage,
            len(self._get_conversation().turns),
        )

    # ── 生命周期 ────────────────────────────────────

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self._conversation is not None:
            self._conversation.flush()
        await super().__aexit__(exc_type, exc_val, exc_tb)


class LynnMeta(AtomMeta):
    """Lynn Ghost 元数据 — 使用 LynnGhost 运行时（替代 Atom），接入 ConversationStore。

    覆写 build_agent: 安装版 AtomMeta.build_agent 写死 thinking disabled 且无
    tools, 无法参数化. 按环境变量决定 thinking / interleaved thinking / tool.
    """

    @property
    def default_thinking(self) -> str:
        return _default_thinking()

    @property
    def interleaved_enabled(self) -> bool:
        return self.default_thinking != _THINKING_OFF and _env_enabled(INTERLEAVED_ENV)

    @property
    def tool_expression_log(self) -> _ToolExpressionLog:
        """lazy 初始化: AtomMeta.__init__ 不可扩参, tool 闭包与 ghost 共享同一实例。"""
        log = getattr(self, "_tool_expression_log", None)
        if log is None:
            log = _ToolExpressionLog()
            self._tool_expression_log = log
        return log

    def build_flash_model(self) -> AnthropicModel | None:
        """flash 档的供给侧路由: 快模型承接"快比好重要"的回合.

        effort → (model, settings) 路由表的第一格. 未配置时返回 None,
        flash 退化为主模型关 thinking (per-call settings 已保证).
        """
        model_name = os.environ.get(FLASH_MODEL_ENV, "").strip()
        if not model_name:
            return None
        return AnthropicModel(
            model_name=model_name,
            provider=self._provider or AnthropicProvider(),
            settings=AnthropicModelSettings(
                anthropic_thinking=BetaThinkingConfigDisabledParam(type="disabled"),
            ),
        )

    def build_agent(self, container: IoCContainer) -> Agent[IoCContainer]:
        ghost_workspace = container.get(GhostWorkspace)
        if ghost_workspace is not None:
            self._load_soul(ghost_workspace)

        default = self.default_thinking
        interleaved = self.interleaved_enabled
        if default == _THINKING_OFF and _env_enabled(INTERLEAVED_ENV):
            get_moss_logger().warning(
                "[lynn:%s] %s is set but %s is off — interleaved thinking ignored",
                self._name, INTERLEAVED_ENV, DEFAULT_THINKING_ENV,
            )

        model = self._model
        if model is None:
            model_name = os.environ.get("ANTHROPIC_MODEL")
            if not model_name:
                raise RuntimeError(
                    "ANTHROPIC_MODEL env var not set. "
                    "Set it or pass model= explicitly."
                )
            if default != _THINKING_OFF:
                # 烘焙默认 = 默认档位的 effort, 承接 effort='' 的回合;
                # 显式 effort 由 LynnGhost.articulate() 做 per-call 覆盖.
                settings = AnthropicModelSettings(
                    max_tokens=_THINKING_MAX_TOKENS,
                    anthropic_thinking=BetaThinkingConfigAdaptiveParam(type="adaptive"),
                    anthropic_effort=default,
                )
                if interleaved:
                    # 官方端点在 tool 循环间保留思考; anthropic 兼容端点
                    # (如 DeepSeek) 会忽略陌生 beta header, 无害.
                    settings["anthropic_betas"] = ["interleaved-thinking-2025-05-14"]
            else:
                settings = AnthropicModelSettings(
                    anthropic_thinking=BetaThinkingConfigDisabledParam(type="disabled"),
                )
            model = AnthropicModel(
                model_name=model_name,
                provider=self._provider or AnthropicProvider(),
                settings=settings,
            )

        agent = Agent[IoCContainer](
            name=self._name,
            description=self._description,
            instructions=self.build_instruction,
            model=model,
            # tool 的全部意义是 thinking 期伴随表达, 没有 interleaved 时注册
            # 它只会诱导旧式 tool-loop, 因此与 interleaved 绑定同一开关.
            tools=self._build_moss_tools() if interleaved else [],
        )
        if self._on_agent_build is not None:
            self._on_agent_build(agent)
        return agent

    def _build_moss_tools(self) -> list:
        """思考期的伴随表达工具. 正式动作走正文流式 CTML (跨 channel 并行与时序语义);
        tool 只承载 thinking 过程中即发即忘的轻量表达, 不提供等待/观察语义 —
        执行结果与失败通过 Mindflow 在后续 Moment 回流.

        硬约束 (dry_run 门): 返回 Observe 的命令, 其结果回流通道只存在于外循环
        (Mindflow Moment 间), thinking 内循环没有接收观察的通道 — 在 tool 中提交
        它们, 返回通道悬空, 模型只能幻觉或轮询. 因此先 dry_run 编译, 按命令自身的
        CommandMeta 声明 (always_observe / interface 返回 Observe) 拒绝提交.
        声明在命令上, 政策在 Ghost 原型层 — 无中心化注册, 与 channel 可插拔兼容."""
        tool_log = self.tool_expression_log

        def _returns_observe(interface: str) -> bool:
            matched = re.search(r"\)\s*->\s*([^\n:]+)", interface)
            return bool(matched and "Observe" in matched.group(1))

        async def moss_execute_ctml(
            ctx: RunContext[IoCContainer], ctml: str,
        ) -> ToolReturn:
            """Express yourself while thinking (fire-and-forget).

            Submit CTML as lightweight accompanying expressions during your
            thinking — a spoken filler, a glance, a gesture. Commands are
            appended after currently running ones and execute asynchronously.
            There is NO result to wait for; do not poll. Failures will
            surface later as new perceptions.

            Commands whose results flow back as Observations (world-driving
            or context-changing commands) are REJECTED here: their results
            can never reach you inside thinking. Write them as CTML in your
            final response text — results arrive as perceptions next turn.
            """
            logger = ctx.deps.get(LoggerItf) or get_moss_logger()
            # 窄依赖: MOSShell 做解析/提交, Matrix.session 做 TUI 外显.
            shell = ctx.deps.get(MOSShell)
            if shell is None:
                logger.warning("[lynn tool] moss_execute_ctml: MOSShell not in container")
                return ToolReturn(
                    return_value="MOSS shell is not available in this environment.",
                )
            logger.info("[lynn tool] moss_execute_ctml called: %.200s", ctml)

            # dry_run 门: 纯解析零副作用 (callback=None), 检查每个 task 的
            # CommandMeta 自声明. 解析失败不在此处报错 — 真实提交路径统一反馈.
            try:
                dry = await shell.interpreter(
                    kind='dry_run', clear_after_exit=False,
                )
                async with dry:
                    dry.feed(ctml)
                    await dry.wait_compiled(timeout=5.0, throw=False)
                    compiled = dry.compiled_tasks()
            except Exception as e:
                logger.warning("[lynn tool] dry_run gate failed, deferring to submit: %s", e)
                compiled = {}
            violating = sorted({
                f"{task.chan}:{task.meta.name}" if task.chan else task.meta.name
                for task in compiled.values()
                if task.meta.always_observe or _returns_observe(task.meta.interface)
            })
            if violating:
                names = ", ".join(violating)
                logger.info("[lynn tool] moss_execute_ctml rejected: %s", names)
                return ToolReturn(return_value=(
                    f"REJECTED: [{names}] return results as Observations, which flow back "
                    "only between turns — inside thinking you can never receive them. "
                    "Write these commands as CTML in your final response text; "
                    "their results will arrive as new perceptions next turn."
                ))

            matrix = ctx.deps.get(Matrix)
            if matrix is not None:
                matrix.session.output(
                    'tool:exec',
                    Message.new().with_content(ctml),
                    log="moss_execute_ctml submitted",
                )
            # append + 只等 compile 不等运行结束 (fire-and-forget),
            # 语法错误以 InterpretError 反馈给模型.
            try:
                interpreter = await shell.interpreter(
                    kind='append', clear_after_exit=False,
                )
                async with interpreter:
                    interpreter.feed(ctml)
                    await interpreter.wait_compiled()
            except InterpretError as e:
                logger.info("[lynn tool] moss_execute_ctml compile error: %s", e)
                return ToolReturn(return_value=f"compile error: {e}")
            # fire-and-forget: 只确认提交, 不回传 ongoing 状态 — 未完成感是
            # 等待/轮询的诱饵.
            logger.info("[lynn tool] moss_execute_ctml submitted")
            tool_log.add(ctml)
            return ToolReturn(return_value="submitted")

        return [moss_execute_ctml]

    def factory(self, container: IoCContainer) -> "LynnGhost":
        agent = self.build_agent(container)
        return LynnGhost(meta=self, agent=agent, container=container)


# ── 模块级 ghost 实例，由 MOSS manifest 自动发现 ──

ghost = LynnMeta(
    name="lynn",
    description="Lynn 小灵 — 长期在线、温暖灵动的持续意识。有判断，有重心，不抢控制权。",
    soul_path="soul.md",
)
