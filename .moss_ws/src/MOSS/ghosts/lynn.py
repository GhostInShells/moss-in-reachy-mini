import asyncio
import contextlib
import os
import re
from typing import AsyncIterator, Literal

from anthropic.types.beta import (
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
from ghoshell_moss.contracts.workspace import Storage, Workspace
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

from framework.apps.memory.lynn_thinking import (
    DEFAULT_THINKING_ENV,
    FLASH_MODEL_ENV,
    INTERLEAVED_ENV,
    THINKING_OFF as _THINKING_OFF,
    default_model_settings,
    default_thinking as _default_thinking,
    effort_model_settings,
    env_enabled as _env_enabled,
)
from framework.apps.memory.lynn_memory import LynnMemory
from framework.apps.memory.lynn_memento_channel import (
    LynnReflector,
    memory_reflection_enabled,
)
from framework.apps.memory.debug.snapshot import (
    SnapshotStore,
    TurnSnapshot,
    snapshots_enabled,
)
from framework.topics.thinking import ThinkingTopic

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

# 档位直传 anthropic_effort（wire 上是 output_config.effort）。不用 budget_tokens:
# 2026-07-11 实测（FEATURE"模型/端点验证"节）DeepSeek 端点忽略 budget，
# pydantic-ai 对 claude-fable-5/opus-4-7+ 客户端禁用 enabled+budget；effort 是
# 两条链路都真实生效的深度旋钮。DeepSeek 服务端折叠 low/medium→high —
# 序关系单调不减，可接受。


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

    def peek(self) -> list[str]:
        return list(self._items)

    def drain(self) -> list[str]:
        items, self._items = self._items, []
        return items


class LynnGhost(Atom):
    """Lynn Ghost — 在 Atom 基础上接入 Memento 记忆，提供持久化和轮次管理。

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
        # 打断执行记账 stash: moment_id → Interpretation
        self._interp_stash: dict[str, Interpretation] = {}
        # ── Cognitive/Memento 记忆：唯一记忆后端 ──
        self._reflector = LynnReflector() if memory_reflection_enabled() else None
        self._last_persisted_moment_id: str | None = None
        self._reflection_tasks: set[asyncio.Task] = set()
        self._reflection_inflight: set[str] = set()
        self._reflection_errors: list[str] = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._snapshot_store: SnapshotStore | None = None
        if snapshots_enabled():
            meta_name = meta.name()
            container_ref = container

            def _storage_factory() -> "Storage":
                ws = container_ref.force_fetch(Workspace)
                return ws.runtime().sub_storage("debug_snapshots").sub_storage(meta_name)

            self._snapshot_store = SnapshotStore(storage_factory=_storage_factory)

    def _get_memory(self) -> LynnMemory:
        return self._container.force_fetch(LynnMemory)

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

        articulate() 开头已抢先 stash 了正确的 interpretation 引用(此时
        shell.interpreting() 还是本轮 interpreter)。打断轮 _persist_turn
        跑到这里时 shell.interpreting() 可能已指向下一轮的新 interpreter,
        因此只在 key 不存在时才写入, 避免覆盖正确引用。
        """
        if moment_id in self._interp_stash:
            return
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

        # 打断类错误码(INTERRUPTED/CLEARED 等 200-299)全部归入 cancelled_tasks
        # (CommandErrorCode.is_cancelled);failed_tasks 是真正运行过并报错的
        # 命令,不能说"未被执行"——否则模型可能重跑有副作用的命令。
        unexecuted = sorted(
            set(interp.cancelled_tasks.values()) | set(interp.pending_tasks.values())
        )
        failed = sorted(set(interp.failed_tasks.values()))
        # 用实际任务数据判断是否被打断, 而非 interp.interrupted 标志:
        # append 模式下 close(cancel_executing=False) 不会置位 interrupted,
        # 但 cancelled_tasks / pending_tasks 数据本身是正确的。
        if not unexecuted and not failed:
            return None  # 无未完成任务, 正常轮

        notes = (
            f"（已执行 {len(interp.success_tasks)} 个，已取消 {len(interp.cancelled_tasks)} 个，"
            f"失败 {len(interp.failed_tasks)} 个）"
        )
        success = sorted(interp.success_tasks.values())
        if success:
            lines = ["上轮输出被打断。"]
            lines.append("已执行：")
            lines.append("  " + ", ".join(success))
        else:
            lines = ["上轮输出被打断，无命令执行成功。"]
        if unexecuted:
            lines.append("未被执行：")
            lines.append("  " + ", ".join(unexecuted))
        if failed:
            lines.append("执行失败（勿盲目重跑）：")
            lines.append("  " + ", ".join(failed))
        lines.append(notes)
        return (
            "<shell_report>\n" + "\n".join(lines) + "\n</shell_report>"
        )

    def model_history(self) -> list[ModelMessage]:
        """重建历史：最近 commit 折叠为带 note_seq 打戳的 <memento> 摘要
        （附着首条真实用户回合，不伪造模型轮次），其余已提交帧与 staging 帧
        全量渲染明细。

        以 logos 为回合分割线: 无 logos 的 moment 被 buffer 进下一回合;
        previous_reaction_messages 与 executed_logos 缝合由框架完成。
        """
        memory = self._get_memory()
        preamble, turns = memory.history_turns()
        history: list[ModelMessage] = []
        pending_preamble = preamble
        for messages, logos in turns:
            parts = messages_to_parts(messages)
            if pending_preamble:
                parts.insert(0, TextContent(content=pending_preamble))
                pending_preamble = ""
            if parts:
                history.append(ModelRequest(parts=parts))
            if logos:
                history.append(ModelResponse(parts=[TextPart(content=logos)]))
        if pending_preamble:
            # 只有折叠摘要、没有明细回合——作为孤立首条 request 合法。
            history.append(
                ModelRequest(parts=[TextContent(content=pending_preamble)])
            )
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

    def _persist_turn(self, moment: Moment, text: str, *, failed: bool = False) -> None:
        """落盘一轮: tool 伴随表达(思考期先于正文)拼在 logos 前。

        正常轮与打断轮共用 — 打断/异常轮打 `failed` thread tag
        (如实 witness 但可与完成回合区分); 哪些命令未执行由持久层
        Reaction.messages 与精确层 <shell_report> 注记。
        """
        pieces = self._lynn_meta.tool_expression_log.drain()
        if text:
            pieces.append(text)
        logos = "\n".join(pieces)
        memory = self._get_memory()
        stored = moment if moment.logos == logos else moment.model_copy(
            update={"logos": logos}
        )
        commit = memory.remember(stored, threads=("failed",) if failed else ())
        if commit is not None:
            self._schedule_reflection([commit])
        self._last_persisted_moment_id = moment.id
        self._stash_interpretation(moment.id)

    def on_articulate_exit(self, articulator, logos, error) -> None:
        # Atom 版统计内存 _history — Lynn 的历史在 Memento, _history 永远为空,
        # 继承会让 inspect 恒报 history_turns=0.
        state: dict = {"system": self.system_prompt()}
        state["memory"] = self._get_memory().inspect()
        state["reflection"] = {
            "enabled": self._reflector is not None,
            "running": len(self._reflection_tasks),
            "errors": list(self._reflection_errors[-3:]),
        }
        self._last_context = state

    # ── thinking effort → per-call settings ─────────

    @staticmethod
    def _thinking_settings(effort: ThinkingEffort) -> AnthropicModelSettings | None:
        """thinking_effort → per-call model settings. anthropic_ 前缀字段
        对非 anthropic model 自动忽略, 映射是 model-agnostic 安全的."""
        return effort_model_settings(effort)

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
        # T5: 预算触发压缩先于 model_history 渲染——冻结后历史反映收缩后的
        # staging；commit 对渲染透明（未反射机械块仍原文明细，K2/K3）。
        self._maybe_compact_history()
        request = self.to_model_request(moment)
        history = self.model_history()

        # 活轮注入: 上轮打断的精确报告(与 model_history 共用 _gen_report,
        # pop 一次性消费, model_history 已消耗时不会重复注入)。持久层注记
        # 由 to_model_request(moment) 的 previous_reaction_messages 渲染。
        # last moment id 由 _persist_turn 进程内追踪, 与后端解耦——stash 本就
        # 只在本进程存活, 不需要回读存储。
        #
        # 本轮 interpretation 引用在此刻捕获, 后续无论本轮正常完成还是被打断,
        # 框架都会原地 mutate 该对象(done/interrupted/tasks)。_persist_turn 中
        # 的 _stash_interpretation 会检查 key 已存在则跳过, 避免抓到已被替换的
        # 新 interpreter。
        if self._interp_stash.get(moment.id) is None:
            shell = self._container.get(MOSShell)
            if shell is not None:
                cur = shell.interpreting()
                if cur is not None:
                    self._interp_stash[moment.id] = cur.interpretation()
        report: str | None = None
        if self._last_persisted_moment_id is not None:
            report = self._gen_report(self._last_persisted_moment_id)
            if report:
                request.parts.insert(0, TextContent(content=report))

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

        # ── debug snapshot: pre-stream ──
        _snapshot_store = self._snapshot_store
        _snapshot: TurnSnapshot | None = None
        if _snapshot_store is not None:
            _model_name = model.model_name if model else getattr(
                self._agent.model, 'model_name', ''
            )
            _snapshot = TurnSnapshot.from_context(
                moment=moment,
                history=history,
                request=request,
                system_prompt=self.system_prompt(),
                ghost_name=self._meta.name(),
                turn_index=_snapshot_store._next_index(),
                effort=effort,
                model_name=_model_name,
                shell_report=report,
            )

        queue: asyncio.Queue = asyncio.Queue()
        _DONE = object()
        spoken: list[str] = []
        saved = False
        _stream_error: BaseException | None = None

        async def _produce() -> None:
            nonlocal saved, _stream_error
            _stream_error = None
            try:
                # event_stream_handler 签名为 (ctx, events), 用闭包把本次思考档位
                # 带给思考事件处理 (ThinkingTopic 发布的 effort 域事实).
                async def _thinking_handler(ctx, events):
                    await self._stream_thinking_to_session(ctx, events, effort=effort)

                async with self._agent.run_stream(
                    user_prompt=request.parts,
                    message_history=history,
                    deps=self._container,
                    model=model,
                    model_settings=settings,
                    event_stream_handler=_thinking_handler,
                ) as stream:
                    async for text in stream.stream_text(delta=True, debounce_by=None):
                        await queue.put(text)
                    # debug snapshot: peek tool calls before drain
                    _tool_calls = (
                        self._lynn_meta.tool_expression_log.peek()
                        if _snapshot is not None else None
                    )
                    self.save_model_request(moment, stream.response)
                    saved = True
                    self._log_round(moment.id, stream.new_messages(), stream.usage)
                    if _snapshot is not None:
                        _snapshot.finalize(
                            response=stream.response,
                            tool_calls=_tool_calls,
                            usage=stream.usage,
                        )
            except asyncio.CancelledError:
                raise
            except BaseException as e:  # noqa: BLE001 - 传回外层统一处理
                _stream_error = e
            finally:
                await queue.put(
                    _stream_error if _stream_error is not None else _DONE
                )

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
                # 输出必须入史, 否则下一轮模型看不到刚发生的对话。memento 后端
                # 打 failed tag, 与完成回合可区分(轨迹如实, 不伪装完成)。
                self._persist_turn(moment, "".join(spoken), failed=True)
            # ── debug snapshot: save ──
            if _snapshot is not None and _snapshot_store is not None:
                if not saved:
                    _snapshot.finalize(
                        error=str(_stream_error) if _stream_error else "interrupted",
                        interrupted=True,
                        response_text="".join(spoken) if spoken else None,
                    )
                _snapshot_store.save(_snapshot)

    # ── thinking 外显 ────────────────────────────────

    async def _stream_thinking_to_session(
        self, ctx, events, effort: ThinkingEffort = "",
    ) -> None:
        """把 thinking 事件实时输出到 session, TUI 可见 (与 tool:exec 同一路径),
        并按 ThinkingPart 生命周期发布 ThinkingTopic (thinking-lifecycle T5).

        run_stream 的 event_stream_handler 在 final result 出现后不再收到事件,
        末尾 thinking part 可能收不到 PartEndEvent, 因此 finally 中 flush 残余缓冲.

        生命周期事件: 首段思考开始 (pending 0→非空) 发 started; 段结束 (pending
        非空→0) 发 ended; 残余 flush 后必补发 ended (打断/异常不悬挂). interleaved
        多段思考 = 多对 started/ended; off 档无 ThinkingPart 则零发布 (自洽).
        """
        pending: dict[int, str] = {}
        digest: list[str] = []
        try:
            async for event in events:
                if isinstance(event, PartStartEvent) and isinstance(event.part, ThinkingPart):
                    pending[event.index] = event.part.content or ""
                    if len(pending) == 1:
                        self._publish_thinking("started", effort)
                elif isinstance(event, PartDeltaEvent) and isinstance(event.delta, ThinkingPartDelta):
                    if event.index in pending and event.delta.content_delta:
                        pending[event.index] += event.delta.content_delta
                elif isinstance(event, PartEndEvent) and isinstance(event.part, ThinkingPart):
                    pending.pop(event.index, None)
                    digest.append(event.part.content or "")
                    self._output_thinking(event.part.content)
                    if not pending:
                        self._publish_thinking(
                            "ended", effort, summary=self._thinking_digest(digest)
                        )
        finally:
            for content in pending.values():
                digest.append(content)
                self._output_thinking(content)
            if pending:
                # run_stream 截断/打断: 残余 thinking part 收不到 PartEndEvent,
                # flush 后补发 ended — started 已发则 ended 必达, 不悬挂.
                self._publish_thinking(
                    "ended", effort, summary=self._thinking_digest(digest)
                )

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

    def _publish_thinking(
        self, kind: Literal["started", "ended"], effort: ThinkingEffort, summary: str = "",
    ) -> None:
        """发布思考生命周期事件. 观察性旁路: 失败只记观测, 不阻断 articulate."""
        matrix = self._container.get(Matrix)
        if matrix is None:
            return
        try:
            matrix.session.topics.pub(ThinkingTopic(
                kind=kind,
                ghost=self._meta.name(),
                thinking_effort=effort,
                summary=summary,
            ))
        except Exception as error:  # noqa: BLE001 - 观察性旁路, 不阻断主流程
            self._logger.warning(
                "[lynn:%s] thinking topic publish %s failed: %s",
                self._meta.name(), kind, error,
            )

    @staticmethod
    def _thinking_digest(parts: list[str]) -> str:
        """把本次思考内容压成简短摘要 (ended 事件携带, 观察用).

        截断防 high/max 档的大段思考全文上总线; 完整思考仍走 session.output.
        """
        text = "\n".join(p.strip() for p in parts if p and p.strip())
        return text[:200]

    @staticmethod
    def _usage_report(usage) -> str:
        """每轮 usage + 缓存命中率摘要 (log 与 TUI 共用).

        命中率 = cache_read / input_tokens (pydantic-ai 已把 cache_read 计入
        input_tokens, 跨 provider 可比); usage 缺失时给 'n/a'.
        """
        if usage is None:
            return "usage=n/a"
        return (
            f"in={usage.input_tokens} out={usage.output_tokens} "
            f"cache_read={usage.cache_read_tokens} "
            f"cache_write={usage.cache_write_tokens} "
            f"hit={usage.cache_hit_ratio * 100:.1f}%"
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
        snap = self._get_memory().inspect()
        turns_note = (
            f"staging={snap['staging_count']} commits={snap['commit_count']}"
        )
        report = self._usage_report(usage)
        self._logger.info(
            "[lynn:%s] articulate done: moment=%s new_messages=%d "
            "tool_calls=%s thinking_parts=%d %s %s",
            self._meta.name(), moment_id, len(new_messages),
            tool_calls or "[]", thinking_parts, report,
            turns_note,
        )
        # 每轮 usage 面板外显到 TUI (与 thinking/tool:exec 同一条 session.output 链路).
        matrix = self._container.get(Matrix)
        if matrix is not None:
            matrix.session.output(
                "usage",
                Message.new().with_content(report),
                log=f"moment={moment_id}",
            )

    def _output_to_tui(self, content: str, *, log: str = "") -> None:
        """向 TUI 外显 lifecycle 状态行 (与 thinking/usage 同一条 session.output 链路).

        仅当容器里有 Matrix 时生效——单测容器无 Matrix 即 no-op。exit 收尾时
        Matrix 仍可用 (MossRuntime 在 ghost 之后才 close, ghost_runtime LIFO)。
        """
        matrix = self._container.get(Matrix)
        if matrix is None:
            return
        matrix.session.output(
            "lifecycle",
            Message.new().with_content(content),
            log=log,
        )

    # ── 反思旁路调度 ─────────────────────────────────
    #
    # commit 后异步追加释义 note, 不阻塞 articulate 热路径; 失败只记观测,
    # 下次启动在 startup_limit 内追赶。CTML 命令跑在 to_thread 工作线程,
    # 无运行中事件循环 — 统一经 _spawn 编组回 ghost loop (上游实测教训:
    # 直接 create_task 会抛 RuntimeError)。

    def _spawn(self, coro) -> None:
        loop = self._loop
        if loop is None:
            coro.close()
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            self._track(loop.create_task(coro))
        else:
            loop.call_soon_threadsafe(lambda: self._track(loop.create_task(coro)))

    def _track(self, task: asyncio.Task) -> None:
        self._reflection_tasks.add(task)
        task.add_done_callback(self._reflection_tasks.discard)

    def _maybe_compact_history(self) -> None:
        """articulate 开头的 token 预算检查：staging 超阈 → 机械冻结近 3 轮之前。

        非致命旁路：失败只记观测，不阻塞 articulate。冻结 commit 送反思队列
        异步 LLM 释义——摘要落地后该块才在 history 中折叠为 <memento>
        （K2/K3 对渲染透明，未落地前保持原文明细）。
        """
        memory = self._get_memory()
        try:
            commit = memory.compact_if_over_budget()
        except Exception as error:  # noqa: BLE001 - 压缩是非致命旁路
            self._logger.warning(
                "[lynn:%s] memory budget compaction failed: %s",
                self._meta.name(), error,
            )
            return
        if commit is not None:
            self._logger.info(
                "[lynn:%s] memory budget compaction: froze seq=%s id=%s "
                "(staging over max_history_tokens)",
                self._meta.name(), commit.seq, commit.id,
            )
            self._schedule_reflection([commit])

    def _schedule_reflection(self, commits=None) -> None:
        if self._reflector is None:
            return
        memory = self._get_memory()
        selected = list(commits) if commits is not None else memory.reflection_candidates()
        selected = [v for v in selected if v.id not in self._reflection_inflight]
        if not selected:
            return
        self._reflection_inflight.update(v.id for v in selected)
        self._spawn(self._reflect_all(selected))

    async def _reflect_all(self, commits) -> None:
        memory = self._get_memory()
        for view in commits:
            try:
                if view.id not in {c.id for c in memory.reflection_candidates()}:
                    continue
                reflected = await self._reflector.reflect(memory, view)
                if reflected is not None:
                    self._logger.info(
                        "[lynn:%s] memory reflection note appended: %s",
                        self._meta.name(), view.id,
                    )
            except asyncio.CancelledError:
                raise
            except Exception as error:  # 反思是非致命旁路
                message = f"{type(error).__name__}: {error}"
                self._reflection_errors.append(message)
                del self._reflection_errors[:-8]
                self._logger.warning(
                    "[lynn:%s] memory reflection failed for %s: %s",
                    self._meta.name(), view.id, message,
                )
            finally:
                self._reflection_inflight.discard(view.id)

    # ── 生命周期 ────────────────────────────────────

    async def __aenter__(self):
        self._loop = asyncio.get_running_loop()
        result = await super().__aenter__()
        # T7：启动追赶压缩——上次进程遗留的 staging 全量机械冻结（崩溃兜底，
        # 与 __aexit__ 收尾成对）。冻结 commit 交反思循环异步 LLM 释义；
        # frozen-id-in-staging 已由存储层 _recover 在加载时剔除，不会重复冻结。
        # 非致命旁路：失败只记观测，不阻塞启动。
        try:
            commit = self._get_memory().compact()
        except Exception as error:  # noqa: BLE001 - 追赶压缩是非致命旁路
            commit = None
            self._logger.warning(
                "[lynn:%s] memory startup catch-up compaction failed: %s",
                self._meta.name(), error,
            )
        if commit is not None:
            self._schedule_reflection([commit])
            self._logger.info(
                "[lynn:%s] memory startup catch-up: froze seq=%s id=%s",
                self._meta.name(), commit.seq, commit.id,
            )
        if self._reflector is not None:
            try:
                pending = self._get_memory().reflection_candidates()
                self._schedule_reflection(pending[: self._reflector.startup_limit])
            except Exception as error:  # 追赶失败不阻塞启动
                self._logger.warning(
                    "[lynn:%s] reflection startup catch-up skipped: %s",
                    self._meta.name(), error,
                )
        return result

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        tasks = list(self._reflection_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        # T6: 退出前收尾——剩余 staging 全量机械冻结（best-effort，失败不阻塞
        # 退出）。冻结 commit 交反思循环异步 LLM 释义，退出前 await 落地，让
        # 末 commit 带完整摘要 note；kill -9/断电兜底由启动追赶压缩承接（K5）。
        # 收尾含一次 await LLM 释义，先向 TUI 外显状态，避免用户空等退出。
        self._output_to_tui("正在整理记忆，准备退出…", log="exit compaction")
        try:
            commit = self._get_memory().compact()
        except Exception as error:  # noqa: BLE001 - 收尾压缩是非致命旁路
            self._logger.warning(
                "[lynn:%s] memory exit compaction failed: %s",
                self._meta.name(), error,
            )
            commit = None
        if commit is not None:
            self._schedule_reflection([commit])
            final = list(self._reflection_tasks)
            if final:
                await asyncio.gather(*final, return_exceptions=True)
        self._output_to_tui(
            "记忆已保存，正在退出",
            log=f"commit={commit.id if commit else None}",
        )
        await super().__aexit__(exc_type, exc_val, exc_tb)


class LynnMeta(AtomMeta):
    """Lynn Ghost 元数据 — 使用 LynnGhost 运行时（替代 Atom），接入 Memento 记忆。

    覆写 build_agent: 安装版 AtomMeta.build_agent 写死 thinking disabled 且无
    tools, 无法参数化. 按环境变量决定 thinking / interleaved thinking / tool.
    """

    @property
    def default_thinking(self) -> str:
        return _default_thinking()

    def build_instruction_from_ioc(self, container: IoCContainer) -> str:
        """Append evidence discipline for the Memento backend.

        纪律替代任何输出后校验: 判断权在模型, 系统只保证证据可检索。
        """
        base = super().build_instruction_from_ioc(container)
        discipline = (
            "记忆纪律：Ground 是当前应持续关注的认知表面，Memento 是不可变的"
            "经历证据。回答名字、偏好、日期、约定等具体事实时，若当前上下文"
            "没有明确依据，先用 <memory:recall query=\"...\" /> 检索；必要时用 "
            "<memory:evidence commit=\"...\" /> 展开原文核对。"
            "查不到就如实说记不起来了，不要编造。日常闲聊不需要检索。"
            "用户明确说“记住、以后、下次、不要再、这是重点”时，系统会在该轮"
            "完成后自动形成语义锚并提升到 Ground，不要调用旧 memory.refresh。"
        )
        return f"{base}\n{discipline}" if base else discipline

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
                settings = default_model_settings(default, interleaved=interleaved)
            else:
                settings = default_model_settings(default)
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
