"""GreetingNucleus — 启动问候 + 火山 TTS 冷启动预热。

会话第一句回答的 ~9s 延迟来自火山 TTS 冷启动(WSS 建连 + 服务端模型冷启),
之后连接复用(disconnect_on_idle=300s)只剩 1~2.5s 地板。TTS 连接是懒创建的
(第一个 batch 到来才连),config 没有"启动即连"开关,又不改 wheel —— 所以在
启动阶段主动说一句短问候,把这次性的冷启动烧在没人等的时刻,用户开口时
连接已温。

发声直发 shell(``parse_text_to_tasks`` + ``push_task``,先例
framework.macro.commands),不产 impulse、不进 mindflow 仲裁、不触发云端 LLM。
延迟几秒再说:等 shell/TTS 管线接线完成;就算扬声器尚未就绪,合成本身
已发生,预热目标照样达成(问候顶多听不见,不影响暖连接)。

问候语硬约束:不得含停止热词子串(停下/别说了/闭嘴…) —— TTS 回声漏回
麦克风会自触发打断(与 backchannel 词池同一约束)。默认每次开机从
GREETING_POOL 随机抽一条并随机套柔和语气;STARTUP_GREETING 非空则固定用它。
"""
import asyncio
import os
import random
from typing import Callable, List, Optional

from typing_extensions import Self

from ghoshell_container import IoCContainer
from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.contracts.logger import get_moss_logger
from ghoshell_moss.core import MOSShell
from ghoshell_moss.core.blueprint.mindflow import (
    Impulse,
    Nucleus,
    NucleusMeta,
    Signal,
    SignalMeta,
    SignalName,
)

__all__ = ["GreetingNucleus", "GreetingNucleusMeta", "GREETING_POOL", "GREETING_EMOTIONS"]

# 问候语池:超短、暖场。硬约束同 backchannel 词池——不得含停止热词子串
# (停下/别说了/闭嘴/等等…);test_greeting_nucleus 有守卫单测。
GREETING_POOL: List[str] = [
    "嗯，我在。",
    "我在呢。",
    "嗨，我醒啦。",
    "我来啦。",
    "准备好了。",
    "嗯哼，开工。",
]

# 问候语气:柔和偏亮的软档,逐 batch 生效不改默认音色(同 backchannel)。
GREETING_EMOTIONS: List[str] = ["neutral", "happy", "tender"]

# STARTUP_GREETING 未设置(None) = 每次开机从池中随机抽;
# 设为非空 = 固定用该句;显式置空(STARTUP_GREETING=) = 关闭(不问候也不预热)。
_GREETING = os.environ.get("STARTUP_GREETING")
# 启动后延迟几秒再说,给 shell/TTS 管线留接线时间。
_GREETING_DELAY = float(os.environ.get("STARTUP_GREETING_DELAY", "2.0"))


class GreetingNucleus(Nucleus):
    """不消费任何信号的一次性核:启动时直发 shell 说一句问候,顺带预热 TTS。"""

    NAME = "greeting_nucleus"

    def __init__(
        self,
        shell: MOSShell,
        *,
        name: str = NAME,
        greeting: str | None = _GREETING,
        delay: float = _GREETING_DELAY,
        logger: LoggerItf | None = None,
    ):
        self._shell = shell
        self._name = name
        # None = 随机抽池;"" = 关闭;非空 = 固定该句。
        self._greeting = greeting.strip() if greeting is not None else None
        self._delay = delay
        self._logger = logger or get_moss_logger()
        self._is_running = False
        self._task: Optional[asyncio.Task] = None

    def name(self) -> str:
        return self._name

    def description(self) -> str:
        return "startup greeting — speaks once at bringup to warm the TTS connection"

    def status(self) -> str:
        return ""

    def signals(self) -> list[SignalName]:
        return []

    def clear(self) -> None:
        return None

    def add_signal(self, signal: Signal) -> None:
        return None

    async def _greet_later(self) -> None:
        await asyncio.sleep(self._delay)
        if not self._is_running:
            return
        greeting = self._greeting or random.choice(GREETING_POOL)
        emotion = random.choice(GREETING_EMOTIONS)
        text = f"<say voice:dict=\"{{'emotion': '{emotion}'}}\">{greeting}</say>"
        try:
            tasks = [
                task
                async for task in self._shell.parse_text_to_tasks(
                    text, ignore_wrong_command=True
                )
            ]
            self._shell.push_task(*tasks)
            self._logger.info(
                "Startup greeting spoken: %r emotion=%s (TTS warmup)", greeting, emotion
            )
        except Exception as e:
            self._logger.warning("Startup greeting failed (skip warmup): %s", e)

    def with_bus(
        self,
        signal_broadcast: Callable[[Signal], None],
        impulse_notify: Callable[[Impulse], None],
    ) -> None:
        return None

    def suppress(self, suppress_by: Impulse) -> None:
        return None

    def pop_impulse(self, impulse: Impulse) -> None:
        return None

    def peek(self, no_stale: bool = True) -> Impulse | None:
        return None

    def is_running(self) -> bool:
        return self._is_running

    async def __aenter__(self) -> Self:
        self._is_running = True
        # "" = 显式关闭;None(未设置) = 随机池,照常问候。
        if self._greeting != "":
            self._task = asyncio.get_running_loop().create_task(self._greet_later())
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        self._is_running = False
        if self._task is not None and not self._task.done():
            self._task.cancel()
        return None


class GreetingNucleusMeta(NucleusMeta):
    """生产 GreetingNucleus 的工厂;shell 取自 matrix.container(启动时已注册)。"""

    def name(self) -> str:
        return GreetingNucleus.NAME

    def description(self) -> str:
        return "greeting nucleus — one-shot startup greeting, warms TTS via shell"

    def signals(self) -> List[type[SignalMeta]]:
        return []

    def factory(self, container: IoCContainer) -> Nucleus:
        return GreetingNucleus(
            shell=container.force_fetch(MOSShell),
            logger=container.force_fetch(LoggerItf),
        )
