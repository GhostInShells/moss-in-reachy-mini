"""BackchannelNucleus — 句中应和：用户开麦长说话时轻声「嗯/对/是的」。

listener 在 primary 开麦、本句有声超过阈值(3~5s 随机)后发 backchannel 信号
(name="audio"、``metadata["backchannel"]`` 标记、短 stale)，之后每 6~10s(随机)
重触发——节奏由 listener 侧 pacer 决定，本 nucleus 只管出声。

**不产 impulse、绕过 mindflow 仲裁**：logos 只有拿到 attention 才会出声，而用户
正在说话时 SPEECH_STARTED 的 attention 挂着——任何走 impulse 的方案要么 logos
被 notify-buffer 丢弃，要么高优抢占在 SPEECH_FINAL 竞态窗口把 AudioNucleus 的
buffer 清掉(整句丢失)。所以这里直接拿 MOSShell(matrix.container 已注册)
``parse_text_to_tasks`` + ``push_task`` 发声(先例 framework.macro.commands)：
用户说话中 shell 空闲(SPEECH_STARTED 已 interrupt→clear)，零仲裁副作用。
add_signal 在 mindflow 事件循环上被调，与 shell 同 loop，create_task 安全。

应和词池禁止含停止热词子串(如「停下」)——TTS 回声会漏回麦克风，机器人自己的
应和命中热词就是自触发打断。对偶挡板：FillerAudioNucleus 丢弃 backchannel
标记的信号，防止混进语音 buffer。
"""
import asyncio
import random
from typing import Callable, List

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
from ghoshell_moss.core.mindflow.audio_signal import AudioSignal

__all__ = ["BackchannelNucleus", "BackchannelNucleusMeta", "BACKCHANNEL_WORDS", "BACKCHANNEL_EMOTIONS"]

# 应和词池：超短、中性、随机抽（防连抽见 _pick_no_repeat）。硬约束——任何一条
# 都不得含停止热词子串 (立刻停下/停下/别说了/不要说了/先停/闭嘴/等下/等等/等一下…)，
# 见模块 docstring 的回声自触发说明；test_backchannel_nucleus 有守卫单测。
BACKCHANNEL_WORDS: List[str] = [
    "嗯。", "嗯嗯。", "对。", "是的。", "嗯哼。",
    "哦。", "这样啊。", "然后呢？", "嗯，你说。", "我在听。",
    "有意思。", "真的呀？", "哈哈。", "原来如此。",
]

# 应和语气：随机套一档柔和情感让「嗯/对」不呆板。只取专注倾听者的软档
# (neutral/comfort/tender)，避开 excited/angry 等过火情绪；情感经火山 voice
# schema 逐 batch 生效 (as_default 缺省 False → 不改默认音色状态)。
BACKCHANNEL_EMOTIONS: List[str] = ["neutral", "comfort", "tender"]


class BackchannelNucleus(Nucleus):
    """backchannel 通道 — 只消费带标记的信号并直发 shell，从不参与 impulse 仲裁。"""

    NAME = "backchannel_nucleus"

    def __init__(
        self,
        shell: MOSShell,
        *,
        name: str = NAME,
        words: List[str] | None = None,
        emotions: List[str] | None = None,
        logger: LoggerItf | None = None,
    ):
        self._shell = shell
        self._name = name
        self._words = words if words is not None else BACKCHANNEL_WORDS
        self._emotions = emotions if emotions is not None else BACKCHANNEL_EMOTIONS
        self._last_word: str | None = None
        self._logger = logger or get_moss_logger()
        self._is_running = False

    def name(self) -> str:
        return self._name

    def description(self) -> str:
        return "backchannel channel — short vocal acknowledgements while user is speaking"

    def status(self) -> str:
        return ""

    def signals(self) -> list[SignalName]:
        return [AudioSignal.signal_name()]

    def clear(self) -> None:
        return None

    def add_signal(self, signal: Signal) -> None:
        if not self._is_running:
            return
        if not (signal.metadata or {}).get("backchannel"):
            return
        if signal.is_stale():
            return
        word = self._pick_no_repeat()
        emotion = random.choice(self._emotions)
        text = self._render(word, emotion)
        self._logger.info(
            "Backchannel: speaking %r emotion=%s (signal=%s)", word, emotion, signal.id
        )
        asyncio.get_running_loop().create_task(self._speak(text))

    def _pick_no_repeat(self) -> str:
        # 单池防连抽：排掉上一条再抽，池长 1 时退化为固定值。
        pool = self._words
        if len(pool) <= 1:
            return pool[0]
        word = random.choice([w for w in pool if w != self._last_word])
        self._last_word = word
        return word

    @staticmethod
    def _render(word: str, emotion: str) -> str:
        # 逐 batch 套软情感；__main__ channel 下 <say> 可省前缀，voice:dict 需 JSON 串。
        return f"<say voice:dict=\"{{'emotion': '{emotion}'}}\">{word}</say>"

    async def _speak(self, word: str) -> None:
        try:
            tasks = [
                task
                async for task in self._shell.parse_text_to_tasks(
                    word, ignore_wrong_command=True
                )
            ]
            self._shell.push_task(*tasks)
        except Exception as e:
            self._logger.warning("Backchannel speak failed: %s", e)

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
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        self._is_running = False
        return None


class BackchannelNucleusMeta(NucleusMeta):
    """生产 BackchannelNucleus 的工厂；shell 取自 matrix.container(启动时已注册)。"""

    def name(self) -> str:
        return BackchannelNucleus.NAME

    def description(self) -> str:
        return "backchannel nucleus — vocal acknowledgement, speaks via shell directly"

    def signals(self) -> List[type[SignalMeta]]:
        return [AudioSignal]

    def factory(self, container: IoCContainer) -> Nucleus:
        return BackchannelNucleus(
            shell=container.force_fetch(MOSShell),
            logger=container.force_fetch(LoggerItf),
        )
