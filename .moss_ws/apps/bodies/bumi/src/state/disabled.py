"""失能态 — Bumi 默认初始态(workmode 30)。

本状态不使能电机,是安全的基础调试态。根 channel 的遥测命令
(health/mode/joints/imu/battery)在任意状态下都可用;动作命令后续在使能态提供。
"""

from __future__ import annotations

from abc import ABC

from ghoshell_moss.core.blueprint.states_channel import ChannelState
from ghoshell_moss.core.concepts.command import Command


class DisabledState(ChannelState, ABC):
    """失能态: 电机不使能,安全的基础调试态(默认初始态)。"""

    NAME = "disabled"
    DESCRIPTION = (
        "失能态(workmode 30):电机不使能,安全的基础调试态(默认初始态)。"
        "需要动作时切换使能态/动作命令(按需开发,后续提供)。"
    )

    def name(self) -> str:
        return self.NAME

    def description(self) -> str:
        return self.DESCRIPTION

    def is_available(self) -> bool:
        return True

    def is_dynamic(self) -> bool:
        return True

    def own_commands(self) -> dict[str, Command]:
        return {}

    def get_own_command(self, name: str) -> Command | None:
        return self.own_commands().get(name)

    def get_children(self) -> dict[str, "Channel"]:  # noqa: F821
        return {}

    def get_virtual_children(self) -> dict[str, "Channel"]:  # noqa: F821
        return {}
