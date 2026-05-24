import asyncio
import logging
import time
from collections.abc import Callable
from typing import List, Optional

from ghoshell_common.contracts import LoggerItf
from ghoshell_moss import Message, PyChannel, Text
from reachy_mini import ReachyMini

from framework.abcd.agent_hook import AgentHook
from moss_in_reachy_mini.components.antennas import Antennas
from moss_in_reachy_mini.components.body import Body
from moss_in_reachy_mini.components.head import Head
from moss_in_reachy_mini.state.abcd import BaseAgentHook, InitialState
from moss_in_reachy_mini.state.asleep import AsleepState
from moss_in_reachy_mini.state.boring import BoringState
from moss_in_reachy_mini.state.waken import WakenState


class StateLog:
    def __init__(self, from_state: BaseAgentHook, to_state: BaseAgentHook):
        self.from_state = from_state
        self.to_state = to_state
        self.now = int(time.time())


class MossInReachyMini:
    """Reachy Mini 躯体控制器 — 直接构造，无 IoC/EventBus 依赖。"""

    def __init__(
        self,
        mini: ReachyMini,
        body: Body,
        head: Head,
        antennas: Antennas,
        *states: BaseAgentHook,
        default_state: str = AsleepState.NAME,
        logger: LoggerItf = None,
    ):
        self.mini = mini
        self.logger = logger or logging.getLogger(__name__)

        self.body = body
        self.head = head
        self.antennas = antennas

        self._state_map: dict[str, BaseAgentHook] = {}
        self._state: BaseAgentHook = InitialState()
        self._state_log: list[StateLog] = []
        self._default_state = default_state

        self._bootstrapped = asyncio.Event()

        for state in states:
            self._state_map[state.NAME] = state

    def register_states(self, *states: BaseAgentHook) -> None:
        """延迟注册状态（用于解决循环依赖：states 需要 moss.switch_state 作为回调）。"""
        for state in states:
            self._state_map[state.NAME] = state

    # -- async context manager ------------------------------------------------

    async def __aenter__(self) -> "MossInReachyMini":
        await self.bootstrap()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.aclose()

    # -- state machine --------------------------------------------------------

    async def switch_state(self, state_name: str, force: bool = False):
        state_name = state_name.lower()
        if state_name not in self._state_map:
            raise ValueError(f"Invalid state name: {state_name}")

        if state_name == self._state.NAME:
            return

        if not self._state.out_switchable and not force:
            raise ValueError(f"Current state {self._state.NAME} is not out switchable")

        target = self._state_map[state_name]
        if not target.in_switchable and not force:
            raise ValueError(f"Current state {state_name} is not in switchable")

        await self._state.on_self_exit()
        self.logger.info("Switching state from %s to %s", self._state.NAME, state_name)
        self._state_log.append(StateLog(self._state, target))
        self._state = target
        await self._state.on_self_enter()

    def get_hook(self) -> AgentHook:
        return self._state

    # -- context messages -----------------------------------------------------

    async def context_messages(self):
        messages = []

        state_message = Message.new(name="__reachy_mini_state__").with_content(
            Text(text=f"You are under {self._state.NAME} state"),
        )
        now = int(time.time())
        for state in self._state_log:
            ago = now - state.now
            if not state.from_state:
                text = f"Start state to {state.to_state.NAME} occurred {ago} seconds ago"
            else:
                text = f"Switch state from {state.from_state.NAME} to {state.to_state.NAME} occurred {ago} seconds ago"
            state_message.with_content(Text(text=text))
        self._state_log.clear()
        messages.append(state_message)

        head_messages = await self.head.context_messages()
        messages.extend(head_messages)

        return messages

    def is_available_fn(self, *available_states) -> Callable[[], bool]:
        return lambda: self._state.NAME in available_states

    # -- channel assembly -----------------------------------------------------

    def as_channel(self) -> PyChannel:
        self.logger.info("MossInReachyMini.as_channel()")

        reachy_mini = PyChannel(
            name="reachy_mini",
            description="reachy mini root channel",
            blocking=True,
        )

        # context
        reachy_mini.build.context_messages(self.context_messages)

        # state switch
        reachy_mini.build.command(
            doc=f"""
        切换到指定状态，当前状态为{self._state.NAME}，可选状态有{", ".join([s.NAME for s in self._state_map.values()])}

        :param state_name: 目标状态名称
        :param force: 务必使用默认值False，任何情况都不能设置为True
        """
        )(self.switch_state)

        # body commands
        reachy_mini.build.command(
            name="dance",
            doc=self.body.dance_docstring,
            available=self.is_available_fn(WakenState.NAME),
        )(self.body.dance)

        reachy_mini.build.command(
            name="emotion",
            doc=self.body.emotion_docstring,
            available=self.is_available_fn(WakenState.NAME),
        )(self.body.emotion)

        # head commands
        reachy_mini.build.command(
            name="head_move",
            available=self.is_available_fn(WakenState.NAME),
        )(self.head.move)

        reachy_mini.build.command(
            name="head_reset",
            available=self.is_available_fn(WakenState.NAME),
        )(self.head.reset)

        reachy_mini.build.command(
            available=self.is_available_fn(WakenState.NAME),
        )(self.head.start_tracking_face)

        reachy_mini.build.command(
            available=self.is_available_fn(WakenState.NAME),
        )(self.head.stop_tracking_face)

        # antennas commands
        reachy_mini.build.command(
            name="antennas_move",
            available=self.is_available_fn(WakenState.NAME),
        )(self.antennas.move)

        reachy_mini.build.command(
            name="antennas_reset",
            available=self.is_available_fn(WakenState.NAME),
        )(self.antennas.reset)

        # idle
        reachy_mini.build.idle(self.head.on_idle)

        # lifecycle
        reachy_mini.build.startup(self.bootstrap)
        reachy_mini.build.close(self.aclose)

        return reachy_mini

    # -- lifecycle ------------------------------------------------------------

    async def bootstrap(self):
        self.mini.__enter__()
        await self.switch_state(self._default_state)
        self._bootstrapped.set()

    async def aclose(self):
        self.mini.__exit__(None, None, None)
        await self.switch_state(AsleepState.NAME)
