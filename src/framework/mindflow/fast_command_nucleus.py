"""FastCommandNucleus — 基3 快速响应：热词硬停的"核出反应"半边。

listener 在 ASR partial 命中停止词时发 fast_command 信号（name="audio"、
``metadata["fast_command"]`` 标记、Priority.CRITICAL、complete、短 stale）。
本 nucleus 把它映射成 ``ImpulsePrimitive.interrupt`` impulse（FATAL + notify +
effort='none' + interrupt=True）——ghost_runtime 见 interrupt=True 即
``shell.clear()``：停 TTS（连播放器缓冲）+ 取消在途命令。

结构照 wheel 的 ``InterruptNucleus``（cache + 胜利侧冷静期），差别只有两点：
- 监听 "audio" 信号但只认带 ``fast_command`` 标记的，其余静默忽略
  （正常 SPEECH_STARTED/FINAL 由 audio_nucleus 处理；FillerAudioNucleus
  侧有对偶挡板，防 fast_command 信号混进语音 buffer）。
- 反应从映射表 ``FAST_COMMANDS`` 查出：logos 走 filler 已验证的
  logos→articulator t0 通路（_run_articulator 在 effort 早退前先发
  moment.command_logos），后续"看这里"→头部 CTML 只需加一行表项。

命中句的 SPEECH_FINAL 照常放行——interrupt attention 一帧即自毁，
final 随后新建 attention，慢脑自然回一句简短确认。
"""
import random
import time
from typing import Callable, Iterable

from typing_extensions import Self

from ghoshell_container import IoCContainer
from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.contracts.logger import get_moss_logger
from ghoshell_moss.core.blueprint.mindflow import (
    Impulse,
    ImpulsePrimitive,
    Nucleus,
    NucleusMeta,
    Signal,
    SignalMeta,
    SignalName,
)
from ghoshell_moss.core.mindflow.audio_signal import AudioSignal

__all__ = ["FastCommandNucleus", "FastCommandNucleusMeta", "FAST_COMMANDS"]

# fast_command 值 → 反应。logos 为 CTML，在 t0 直接发给 shell（先于任何思考）；
# 列表则每次随机挑一条。打磨期加 "look_here": {"logos": '<reachy_mini:...头部
# 命令.../>'} 之类即可。
#
# stop 的 logos 必须非空——不是为了确认音效，而是解 wheel 的一个卡死：
# effort='none' 的 articulator 一个 delta 都不发就关流，logos 队列首项是 None EOF；
# BaseAction.wait_ready 会把这个 None 当"首个 delta"预取走，而 _logos() 只在预取值
# 非 None 时才消费（内部的 None 检查是死代码），feed 从此永等 → attention 卡在
# 第 1 帧永不结束（看门狗只救 0 帧的）→ FATAL 压制一切后续语音，整机变聋。
# 非空 logos 让队列首项是真 delta（filler 同款 t0 通路），feed 正常收尾。
#
# 确认语禁止含停止热词子串（如「停下了」含「停下」）——TTS 回声会漏进麦，
# 机器人自己的确认音再次命中热词就是无限自触发回环。
FAST_COMMANDS: dict[str, dict] = {
    "stop": {
        "logos": ["好。", "好的。", "OK。", "收到。", "嗯，停了。"],
        "hint": "用户喊停",
    },
}


class FastCommandNucleus(Nucleus):
    """fast_command 通道 — last-wins cache + 胜利侧冷静期（防 shell churn）。"""

    NAME = "fast_command_nucleus"

    def __init__(
        self,
        *,
        name: str = NAME,
        suppress_seconds: float = 0.5,
        logger: LoggerItf | None = None,
    ):
        self._name = name
        self._suppress_seconds = suppress_seconds
        self._impulse_notify: Callable[[Impulse], None] | None = None
        self._is_running = False
        self._logger = logger or get_moss_logger()
        self._suppress_until: float = 0.0
        self._impulse: Impulse | None = None

    def name(self) -> str:
        return self._name

    def description(self) -> str:
        return "fast command channel — hotword hard-stop, interrupt impulse from ASR partials"

    def status(self) -> str:
        return ""

    def signals(self) -> list[SignalName]:
        return [AudioSignal.signal_name()]

    def clear(self) -> None:
        self._suppress_until = 0.0
        self._impulse = None

    def add_signal(self, signal: Signal) -> None:
        if not self._is_running:
            return
        # 胜利侧冷静期内静默丢 — 多个等价的停止令没有累积语义。
        if time.monotonic() < self._suppress_until:
            return
        impulse = self.build_impulse(signal)
        if impulse is None:
            return
        self._impulse = impulse
        self._logger.info(
            "FastCommand: %s → interrupt impulse (signal=%s)",
            (signal.metadata or {}).get("fast_command"),
            signal.id,
        )
        if self._impulse_notify:
            self._impulse_notify(impulse)

    def build_impulse(self, signal: Signal) -> Impulse | None:
        entry = FAST_COMMANDS.get((signal.metadata or {}).get("fast_command", ""))
        if entry is None:
            return None
        impulse = ImpulsePrimitive.interrupt(
            Impulse.from_signal(signal, source=self.name())
        )
        logos = entry.get("logos")
        if logos:
            impulse.logos = random.choice(logos) if isinstance(logos, list) else logos
        if entry.get("hint"):
            impulse.hint = entry["hint"]
        return impulse

    def with_bus(
        self,
        signal_broadcast: Callable[[Signal], None],
        impulse_notify: Callable[[Impulse], None],
    ) -> None:
        self._impulse_notify = impulse_notify

    def suppress(self, suppress_by: Impulse) -> None:
        # 失败侧不冷静（同 InterruptNucleus：FATAL 只会 absorb/stale 失败），只清 cache。
        self._impulse = None

    def pop_impulse(self, impulse: Impulse) -> None:
        if not self._is_running:
            return
        if self._impulse is impulse:
            self._impulse = None
        self._suppress_until = time.monotonic() + self._suppress_seconds

    def peek(self, no_stale: bool = True) -> Impulse | None:
        if self._impulse is None:
            return None
        if no_stale and self._impulse.is_stale():
            self._impulse = None
            return None
        return self._impulse

    def is_running(self) -> bool:
        return self._is_running

    async def __aenter__(self) -> Self:
        self._is_running = True
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self._is_running = False
        self._impulse = None


class FastCommandNucleusMeta(NucleusMeta):
    """Factory meta — 独立注册（不覆盖 audio_nucleus，与其并存收同名信号）。"""

    def __init__(self, *, suppress_seconds: float = 0.5):
        self._suppress_seconds = suppress_seconds

    def name(self) -> str:
        return FastCommandNucleus.NAME

    def description(self) -> str:
        return "hotword hard-stop: fast_command audio signals → FATAL interrupt impulse"

    def signals(self) -> Iterable[type[SignalMeta]]:
        yield AudioSignal

    def factory(self, container: IoCContainer) -> Nucleus:
        return FastCommandNucleus(
            suppress_seconds=self._suppress_seconds,
            logger=container.get(LoggerItf),
        )
