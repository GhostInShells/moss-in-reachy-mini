"""思考生命周期观测——"一次思考正在发生什么"。

为什么新建而非复用 wheel 的 GhostStateTopic(ghost/state):
GhostStateTopic 的 state 是 ``articulating/waiting/idle`` 三态,描述 ghost
输出过程状态;thinking 是 articulate 内的认知子阶段,与 speaking 在同一流
交织,塞进该轴会无法区分思考与说话,且无生命周期事件语义。

设计裁决:

1. kind 只有 started/ended 两态:思考与输出交织(interleaved)用多次
   started/ended 表达,不引入中间态;打断/异常也必发 ended(不悬挂)。
2. thinking_effort 带域事实(该档思考跑在哪个强度档),默认空串 = 未指定。
3. summary 仅 ended 可选带,消费方可选读。
"""
from __future__ import annotations

from typing import Literal

from ghoshell_moss.core.blueprint.mindflow import ThinkingEffort
from ghoshell_moss.core.concepts.topic import TopicModel

__all__ = [
    "ThinkingTopic",
]


class ThinkingTopic(TopicModel):
    """一次思考的生命周期观测。

    事件流不变式:``started → ended``,恰好一个终态,ended 必达。
    """

    kind: Literal["started", "ended"]
    ghost: str = ""                      # 哪个 ghost 在思考("lynn"...)
    thinking_effort: ThinkingEffort = ""  # "" 不指定 | low/medium/high/max
    summary: str = ""                    # ended 时的思考摘要(可选)

    @classmethod
    def topic_type(cls) -> str:
        return "thinking"

    @classmethod
    def default_topic_name(cls) -> str:
        return "thinking"
