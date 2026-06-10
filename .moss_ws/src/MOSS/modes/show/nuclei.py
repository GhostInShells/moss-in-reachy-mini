# 感知核声明 — Mindflow 输入信号源的声明。
# 在此文件中定义 NucleusMeta 实例，Matrix 启动时自动发现。
#
# 显式继承全局 nuclei，然后追加 mode 专属的：
from MOSS.manifests.nuclei import _detect_stop_semantic  # noqa: F401
from MOSS.manifests.nuclei import *  # noqa: F403
from ghoshell_common.contracts import LoggerItf
from ghoshell_container import IoCContainer
from ghoshell_moss.core.blueprint.mindflow import (
    NucleusMeta,
    Nucleus,
    SignalMeta,
    Priority,
    Signal,
)
from ghoshell_moss.core.mindflow.audio_nucleus import AudioNucleus
from ghoshell_moss.core.mindflow.audio_signal import AudioSignal, AudioAction


class SafetyStopAudioNucleus(AudioNucleus):
    """
    自定义音频感知核 — 继承 AudioNucleus，增加"停止"语义检测。

    当检测到停止语义时，将信号提升为 CRITICAL 优先级，产生高优打断冲动。
    通过 NucleusMeta.name() 返回 "audio_nucleus" 覆盖系统默认的 AudioNucleus，
    确保只有一个核处理 audio 信号，避免同一个信号被两个核重复消费产生两个 Impulse。
    """

    def add_signal(self, signal: Signal) -> None:
        audio_meta = AudioSignal.from_signal(signal)
        if audio_meta and audio_meta.action == AudioAction.SPEECH_STARTED:
            # 保留预占钩子 — 参见 AudioNucleus 类文档字符串。
            self._logger.debug("Dropping SPEECH_STARTED — preemption hook reserved for future")
            return

        if _detect_stop_semantic(signal):
            self._logger.warning(
                f"[SafetyStopAudioNucleus] Detected STOP semantic in signal {signal.id}, "
                f"upgrading priority from {signal.priority.name} to CRITICAL"
            )
            signal.priority = Priority.CRITICAL
            signal.description = (
                f"[SAFETY_STOP] {signal.description}" if signal.description else "[SAFETY_STOP]"
            )

        super().add_signal(signal)


class SafetyStopAudioNucleusMeta(NucleusMeta):
    """
    生产 SafetyStopAudioNucleus 的工厂。

    name 返回 "audio_nucleus"，与系统默认 AudioNucleusMeta 同名，
    利用 MergedManifests 的 dict.update 叠加机制（mode 覆盖全局），
    以及 _wire_mindflow 中 with_nucleus(override=True)，替换掉默认核。
    """

    def name(self) -> str:
        return "audio_nucleus"

    def description(self) -> str:
        return "Custom audio nucleus that detects stop/halt semantics and emits CRITICAL impulse"

    def signals(self) -> list[type[SignalMeta]]:
        return [AudioSignal]

    def factory(self, container: IoCContainer) -> Nucleus:
        return SafetyStopAudioNucleus(
            name="audio_nucleus",
            description="audio perception signal nucleus with safety stop detection",
            target_signal="audio",
            default_prompt="User spoke via voice input. Process the speech.",
            suppress_seconds=0.5,
            buffer_size=5,
            min_priority=Priority.WARNING,
            pulse_beat_interval=3.0,
            logger=container.force_fetch(LoggerItf),
        )


audio_nucleus_factory = SafetyStopAudioNucleusMeta()