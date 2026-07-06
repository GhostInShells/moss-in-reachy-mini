import asyncio
import contextlib
from typing import AsyncIterator

from ghoshell_container import IoCContainer
from ghoshell_moss.core.blueprint.mindflow import Articulator, Moment
from ghoshell_moss.ghosts.atom import Atom, AtomMeta
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart

from framework.apps.conversation import LocalConversationStore

__all__ = ["LynnMeta", "LynnGhost", "ghost"]


class LynnGhost(Atom):
    """Lynn Ghost — 在 Atom 基础上接入 ConversationStore，提供持久化和轮次管理。"""

    def __init__(
        self,
        meta: "AtomMeta",
        agent: Agent[IoCContainer],
        container: IoCContainer,
    ):
        super().__init__(meta=meta, agent=agent, container=container)
        self._store: LocalConversationStore | None = None
        self._conversation = None

    def _get_conversation(self):
        if self._conversation is not None:
            return self._conversation
        if self._store is None:
            self._store = LocalConversationStore()
            self._store.bootstrap(self._container)
        self._conversation = self._store.get_current()
        return self._conversation

    # ── 覆写：从 Conversation 加载历史 ──────────────

    def model_history(self) -> list[ModelMessage]:
        convo = self._get_conversation()
        max_turns = convo.config.max_turns
        turns = convo.turns
        effective = turns[-max_turns:] if max_turns > 0 and turns else turns

        history: list[ModelMessage] = []
        for record in effective:
            if record.user_input:
                history.append(
                    ModelRequest(parts=[TextPart(content=record.user_input)])
                )
            elif record.moment_json:
                moment = Moment.model_validate_json(record.moment_json)
                history.append(self.to_model_request(moment))
            if record.logos:
                history.append(ModelResponse(parts=[TextPart(content=record.logos)]))
        return history

    def save_model_request(self, moment: Moment, response: ModelResponse) -> None:
        convo = self._get_conversation()
        logos = "".join(
            part.content
            for part in response.parts
            if hasattr(part, "content")
        )
        convo.append_with_logos(moment, logos)
        convo.save()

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

        queue: asyncio.Queue = asyncio.Queue()
        _DONE = object()

        async def _produce() -> None:
            error: BaseException | None = None
            try:
                async with self._agent.run_stream(
                    user_prompt=request.parts,
                    message_history=history,
                    deps=self._container,
                ) as stream:
                    async for text in stream.stream_text(delta=True, debounce_by=None):
                        await queue.put(text)
                    self.save_model_request(moment, stream.response)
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
                yield item
        finally:
            if not producer.done():
                producer.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await producer

    # ── 生命周期 ────────────────────────────────────

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self._conversation is not None:
            self._conversation.flush()
        await super().__aexit__(exc_type, exc_val, exc_tb)


class LynnMeta(AtomMeta):
    """Lynn Ghost 元数据 — 使用 LynnGhost 运行时（替代 Atom），接入 ConversationStore。"""

    def factory(self, container: IoCContainer) -> "LynnGhost":
        agent = self.build_agent(container)
        return LynnGhost(meta=self, agent=agent, container=container)


# ── 模块级 ghost 实例，由 MOSS manifest 自动发现 ──

ghost = LynnMeta(
    name="lynn",
    description="Lynn 小灵 — 长期在线、温暖灵动的持续意识。有判断，有重心，不抢控制权。",
    soul_path="soul.md",
)
