from ghoshell_container import IoCContainer
from ghoshell_moss.core.blueprint.mindflow import Moment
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
