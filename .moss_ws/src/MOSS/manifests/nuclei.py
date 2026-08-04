# MOSS Nucleus manifest.
#
# 感知核工厂声明 — NucleusMeta 是生产 Nucleus 的工厂，不是被动协议声明。
# 通过 factory(container) → Nucleus 在运行时生产感知核实例。
#
# Matrix 扫描时通过 isinstance(obj, NucleusMeta) 发现，以 NucleusMeta.name() 为键聚合。
# mode 的 nuclei 叠加在全局之上（dict.update），同键覆盖。
#
# 发现路径：MOSS.manifests.nuclei
# 深入：moss codex get-interface ghoshell_moss.core.blueprint.mindflow

import re

from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.core.blueprint.mindflow import (
    NucleusMeta,
    Nucleus,
    SignalName,
    SignalMeta,
    InputSignal,
    Signal,
    Priority,
)
from ghoshell_moss.core.mindflow.input_signal_nucleus import InputSignalNucleus
from ghoshell_container import IoCContainer

from framework.mindflow.vision_nucleus import VisionSignalNucleus
from framework.mindflow.hold_nucleus import HoldNucleusMeta
from framework.mindflow.reminder_nucleus import ReminderNucleusMeta
from framework.mindflow.email_nucleus import EmailNucleusMeta
from framework.mindflow.task_nucleus import TaskNucleusMeta


# ── 自定义 Nucleus: 检测"停止"语义的感知核 ──────────────────────────

# 匹配"停"语义的关键词/模式
_STOP_PATTERNS = [
    re.compile(r"停[下止]?"),
    re.compile(r"停.*来"),
    re.compile(r"站住"),
    re.compile(r"别动"),
    re.compile(r"stop|halt|freeze", re.IGNORECASE),
    re.compile(r"紧急.*停"),
]


def _detect_stop_semantic(signal: Signal) -> bool:
    """检查 signal 中是否包含"停止"语义。"""
    for msg in signal.messages:
        content = msg.content if hasattr(msg, 'content') else str(msg)
        if isinstance(content, str):
            for pat in _STOP_PATTERNS:
                if pat.search(content):
                    return True
    if signal.description:
        for pat in _STOP_PATTERNS:
            if pat.search(signal.description):
                return True
    return False


class SafetyStopNucleus(InputSignalNucleus):
    """
    自定义感知核 — 继承 InputSignalNucleus，增加"停止"语义检测。

    当检测到停止语义时，将信号提升为 CRITICAL 优先级，产生高优打断冲动。
    通过 NucleusMeta.name() 返回 "input_signal_nucleus" 覆盖系统默认的 InputSignalNucleus，
    确保只有一个核处理 input 信号，避免同一个信号被两个核重复消费产生两个 Impulse。
    """

    def _process_signal(self, signal: Signal) -> None:
        if _detect_stop_semantic(signal):
            self._logger.warning(
                f"[SafetyStopNucleus] Detected STOP semantic in signal {signal.id}, "
                f"upgrading priority from {signal.priority.name} to CRITICAL"
            )
            signal.priority = Priority.CRITICAL
            signal.description = (
                f"[SAFETY_STOP] {signal.description}" if signal.description else "[SAFETY_STOP]"
            )
        super()._process_signal(signal)


# ── NucleusMeta 工厂 ────────────────────────────────────────────────


class SafetyStopNucleusMeta(NucleusMeta):
    """
    生产 SafetyStopNucleus 的工厂。

    name 返回 "input_signal_nucleus"，与系统默认 InputSignalNucleus 同名，
    利用 MergedManifests 的 dict.update 叠加机制（mode 覆盖全局），
    以及 _wire_mindflow 中 with_nucleus(override=True)，替换掉默认核。
    """

    def name(self) -> str:
        return "input_signal_nucleus"

    def description(self) -> str:
        return "Custom nucleus that detects stop/halt semantics and emits CRITICAL impulse"

    def signals(self) -> list[type[SignalMeta]]:
        return [InputSignal]

    def factory(self, container: IoCContainer) -> Nucleus:
        return SafetyStopNucleus()


class ExampleNucleusMeta(NucleusMeta):
    """感知核工厂的最小示例 — 生产一个接收 InputSignal 的感知核。"""

    def name(self) -> str:
        return "example_nucleus"

    def description(self) -> str:
        return "An example nucleus factory for manifest discovery testing"

    def signals(self) -> list[type[SignalMeta]]:
        return [InputSignal]

    def factory(self, container: IoCContainer) -> Nucleus:
        raise NotImplementedError("Example stub — not intended for runtime use")


class VisionSignalNucleusMeta(NucleusMeta):
    """
    视觉感知核工厂 — 生产替换式低优先级的 VisionSignalNucleus。
    监听 vision 信号，不做聚合，新 signal 直接覆盖旧 impulse。
    """

    def name(self) -> str:
        return "vision_nucleus"

    def description(self) -> str:
        return "Visual perception nucleus — replace-on-arrival, low priority"

    def signals(self) -> list[type[SignalMeta]]:
        return [InputSignal]

    def factory(self, container: IoCContainer) -> Nucleus:
        return VisionSignalNucleus(
            name="vision_nucleus",
            description="visual perception nucleus — replace-on-arrival, low priority",
            target_signal="vision",
            suppress_seconds=1.0,
            min_priority=Priority.INFO,
            logger=container.force_fetch(LoggerItf),
        )


# 模块级工厂实例 — Matrix 扫描时通过 isinstance(obj, NucleusMeta) 发现
safety_stop_nucleus_factory = SafetyStopNucleusMeta()
example_nucleus_factory = ExampleNucleusMeta()
vision_nucleus_factory = VisionSignalNucleusMeta()

# 通用注意力占位核 — 让 app 临时占住 attention 挡住 ASR(如声纹录入),
# 定义在 framework.mindflow.hold_nucleus,这里只做发现登记。
hold_nucleus_factory = HoldNucleusMeta()

# 提醒感知核 — 消费 utility/reminder App 发出的 reminder 信号。
# 没有它 ReminderSignal 在 Mindflow 层无核消费会被静默丢弃。
# 定义在 framework.mindflow.reminder_nucleus,这里只做发现登记。
reminder_nucleus_factory = ReminderNucleusMeta()

# 邮件感知核 — 消费 utility/email App 发出的 email 信号(新邮件,低优 INFO)。
# 没有它 EmailSignal 在 Mindflow 层无核消费会被静默丢弃。
# 定义在 framework.mindflow.email_nucleus,这里只做发现登记。
email_nucleus_factory = EmailNucleusMeta()

# 任务感知核 — 消费任意 App 发出的 task 信号(gomoku 等把任务交给 Ghost)。
# 没有它 TaskSignal 在 Mindflow 层无核消费会被静默丢弃。
# 定义在 framework.mindflow.task_nucleus,这里只做发现登记。
task_nucleus_factory = TaskNucleusMeta()
