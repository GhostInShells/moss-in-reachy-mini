import random
from typing import List, Optional

from ghoshell_common.contracts import LoggerItf
from ghoshell_container import IoCContainer
from ghoshell_moss.core.blueprint.mindflow import (
    Impulse,
    Nucleus,
    NucleusMeta,
    Priority,
    SignalMeta,
)
from ghoshell_moss.core.mindflow.audio_nucleus import AudioNucleus
from ghoshell_moss.core.mindflow.audio_signal import AudioSignal

__all__ = ["FillerAudioNucleus", "FillerAudioNucleusMeta", "DEFAULT_FILLERS"]


# Filler 候选 — 纯口头禅/语气词,内容中性、可被大模型续接而不矛盾。
# 它们是 CTML prose,被 shell 当作"说"的内容直接发声;大模型 logos 紧随其后 append。
# 约束:绝不能含具体结论或承诺动作,否则大模型 3~5s 后改口会自相矛盾。
DEFAULT_FILLERS: List[str] = [
    "嗯……",
    "让我想想，",
    "我看看啊，",
    "好的，",
    "稍等，",
]


class FillerAudioNucleus(AudioNucleus):
    """AudioNucleus + 填充语:用本地填充延迟盖住云端 LLM 延迟。

    在 SPEECH_FINAL 产出的 complete impulse 上填 ``impulse.logos`` —— 一句中性
    口头禅。``ghost_runtime._run_articulator`` 会在调用大模型思考前,先把
    ``moment.command_logos``(来自 ``impulse.logos``)发给 shell(t0),大模型的
    logos 随后 append 到同一条解释流(t1)。于是用户在 t0 就听到第一声反馈,而非
    等满整个 LLM 往返,产生"秒回"的体感。

    设计约束:
    - filler 必须是非承诺、可被覆盖的内容(语气词/思考态),绝不含具体结论。
    - 只挂在 complete impulse 上;首包(incomplete,仅抢注意力)不出声,避免在
      ASR 内容到齐前乱说。

    版本:
    - v1(本实现):模板/随机 filler。同步、零 IO,在 ``BufferNucleus`` 的 asyncio
      锁内调用是安全的。
    - v2(后续):用本地 Qwen(Ollama)按上下文做槽位选择。注意 ``_rebuild_impulse``
      跑在感知事件循环、且持有 ``self._lock``,Qwen 的 HTTP 调用必须放到锁外 /
      ``run_in_executor``,否则会阻塞整个感知循环。
    """

    def __init__(self, *, fillers: Optional[List[str]] = None, **kwargs):
        super().__init__(**kwargs)
        self._fillers = fillers if fillers is not None else DEFAULT_FILLERS

    def _pick_filler(self, impulse: Impulse) -> str:
        if not self._fillers:
            return ""
        return random.choice(self._fillers)

    def _rebuild_impulse(self) -> Optional[Impulse]:
        impulse = super()._rebuild_impulse()
        if impulse is not None and impulse.complete and not impulse.logos:
            impulse.logos = self._pick_filler(impulse)
        return impulse


class FillerAudioNucleusMeta(NucleusMeta):
    """生产 FillerAudioNucleus 的工厂。

    name() 返回 "audio_nucleus",与系统默认 ``AudioNucleusMeta`` 同名 —— 利用
    mode manifests 的 dict.update 叠加(同 key 覆盖),替换掉默认音频核。
    factory 参数与默认 ``AudioNucleusMeta`` 对齐,仅多挂填充语。
    """

    def name(self) -> str:
        return "audio_nucleus"

    def description(self) -> str:
        return "audio nucleus with filler logos to mask LLM latency"

    def signals(self) -> List[type[SignalMeta]]:
        return [AudioSignal]

    def factory(self, container: IoCContainer) -> Nucleus:
        return FillerAudioNucleus(
            name="audio_nucleus",
            description="audio nucleus with filler logos",
            target_signal="audio",
            default_prompt="User spoke via voice input. Process the speech.",
            suppress_seconds=0.5,
            buffer_size=5,
            min_priority=Priority.WARNING,
            pulse_beat_interval=3.0,
            logger=container.force_fetch(LoggerItf),
        )
