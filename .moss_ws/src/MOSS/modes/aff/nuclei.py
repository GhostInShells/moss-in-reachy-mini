from MOSS.manifests.nuclei import *

# 移除全局 SafetyStopNucleusMeta，用 DebateInputNucleusMeta 覆盖同名 input_signal_nucleus
del safety_stop_nucleus_factory

from ghoshell_container import IoCContainer
from ghoshell_moss.core.blueprint.mindflow import (
    Nucleus,
    NucleusMeta,
    Signal,
    SignalMeta,
    InputSignal,
)
from moss_in_reachy_mini.mindflow.chatroom_nucleus import ChatroomAggregationNucleusMeta


class DebateInputNucleus(SafetyStopNucleus):
    """Extends SafetyStopNucleus — filters chatroom signals to avoid duplicates.

    Chatroom body messages arrive as BOTH InputSignal (backward compat path)
    AND ChatroomSignal (aggregation path). The ChatroomAggregationNucleus
    handles the aggregation path; this nucleus suppresses the InputSignal
    path for chatroom messages so the ghost sees only the merged impulse.
    """

    def _process_signal(self, signal: Signal) -> None:
        if signal.description and signal.description.startswith("chatroom:"):
            return
        super()._process_signal(signal)


class DebateInputNucleusMeta(NucleusMeta):
    """Overrides global input_signal_nucleus for debate modes."""

    def name(self) -> str:
        return "input_signal_nucleus"

    def description(self) -> str:
        return "Debate input nucleus: filters chatroom signals, delegates to SafetyStopNucleus"

    def signals(self) -> list[type[SignalMeta]]:
        return [InputSignal]

    def factory(self, container: IoCContainer) -> Nucleus:
        return DebateInputNucleus()


chatroom_nucleus_factory = ChatroomAggregationNucleusMeta()
debate_input_factory = DebateInputNucleusMeta()
