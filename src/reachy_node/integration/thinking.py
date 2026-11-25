"""Thinking lifecycle observation — "what is happening during one thinking turn".

Why create a new topic instead of reusing the wheel's GhostStateTopic (ghost/state):
GhostStateTopic's state is the ``articulating/waiting/idle`` triad, which describes
the ghost's output process; thinking is a cognitive sub-phase inside articulate and
is interleaved with speaking in the same stream. Squeezing it into that axis would
make thinking and speaking indistinguishable and would carry no lifecycle-event
semantics.

Design decisions:

1. kind has only started/ended: thinking interleaved with output is expressed with
   multiple started/ended pairs, with no intermediate state; interruption/errors
   always emit ended as well (never left hanging).
2. thinking_effort carries the domain fact (which effort tier this thinking runs
   at); empty string = unspecified.
3. summary is optional and only present on ended; consumers may read it
   optionally.
"""
from __future__ import annotations

from typing import Literal

from ghoshell_moss.core.blueprint.mindflow import ThinkingEffort
from ghoshell_moss.core.concepts.topic import TopicModel

__all__ = [
    "ThinkingTopic",
]


class ThinkingTopic(TopicModel):
    """Lifecycle observation of a single thinking turn.

    Event-stream invariant: ``started → ended``, exactly one terminal state, and
    ended is always delivered.
    """

    kind: Literal["started", "ended"]
    ghost: str = ""                      # which ghost is thinking ("lynn"...)
    thinking_effort: ThinkingEffort = ""  # "" unspecified | low/medium/high/max
    summary: str = ""                    # thinking summary at ended (optional)

    @classmethod
    def topic_type(cls) -> str:
        return "thinking"

    @classmethod
    def default_topic_name(cls) -> str:
        return "thinking"
